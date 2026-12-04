"""L2b через MedGemma 2: модель пропонує факт із цитатою, код його перевіряє.

Що тут нового порівняно з рештою LLM-шляхів. У LoRA- і NuExtract-витягу факт
приходить без `source_span`: модель сказала «креатинін 135», і перевірити, звідки
це, неможливо. У двоетапному шляху span вказує в Stage-1 summary — тобто в текст,
який написала сама модель; при галюцинації Stage 1 «доказом» була б галюцинація.

Тут модель (через tool calling, нову можливість Gemma 4) мусить віддати для
кожного факту **дослівну цитату з оригіналу**. Далі все робить код:

1. цитата шукається в оригінальному тексті (з тим самим згортанням кириличних
   омоглифів, що й у словника) → `source_span`; не знайдено → факт відкинуто;
2. число з факту мусить бути в цитаті → інакше відкинуто (модель не може
   приписати показнику число з іншого рядка);
3. одиниця береться, лише якщо вона є в цитаті — як і в детермінованому шляху,
   одиниця зі словника чи з «пам'яті» моделі дала б хибний `range_breach`;
4. LOINC / RxNorm / SNOMED — словник і міст keyword→LOINC, не модель;
5. добова доза — детермінований розбір кратності по цитаті, не арифметика моделі.

Межа детермінізму не зсувається: модель лише локалізує й пропонує, сигналів не
породжує і кодів не призначає. Відкинуті твердження не губляться — вони йдуть у
`ExtractionResult.rejected_claims`, а їхня частка знижує впевненість документа:
документ, де модель «бачила» те, чого в тексті нема, — це документ для людини.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Optional

from .. import llm_client
from ..config import MEDGEMMA2_MODEL, MEDGEMMA2_URL
from ..dto import Document
from ..fhir import (
    CodeableConcept,
    Coding,
    Condition,
    MedicationRequest,
    Observation,
    Provenance,
    Quantity,
    Reference,
    Sys,
)
from ..reference import load_vocab
from ..versioning import fingerprint

KINDS = ("lab", "vital", "medication", "condition")

# Причини відкидання, що свідчать проти МОДЕЛІ (вона стверджувала те, чого в
# тексті немає). Лише вони знижують впевненість документа. `uncoded_*` — це
# межа словника, а не помилка читання: «гіпертензія» без «артеріальна» чесно
# процитована, просто не має SNOMED у нашому словнику, і карати за це модель
# означало б змішати два різні дефекти в одне число.
VERIFICATION_FAILURES = frozenset({
    "malformed", "evidence_not_in_source", "name_not_in_evidence",
    "value_not_in_evidence", "discontinued", "negated",
})

SYSTEM_PROMPT = """You extract facts from ONE medical document for a longitudinal
patient record. The document is often in Ukrainian; keep its language.

Call the tool `record_facts` exactly once with every fact you find.

For EVERY fact, `evidence` MUST be an exact, contiguous quote copied character
for character from the document, containing both the name and the value.
Do not translate, paraphrase, reorder, abbreviate or fix typos in the quote.

Rules:
- kind "lab": a laboratory result of THIS patient (name, value, unit).
- kind "vital": blood pressure, pulse, weight, temperature, SpO2.
- kind "medication": EVERY drug the patient takes, continues or is prescribed —
  also when no dose is written ("continue lisinopril" → value ""). `value` is
  the SINGLE dose number as written (e.g. "850"), `unit` its unit ("мг", "mg").
- kind "condition": a diagnosis stated as present. value and unit empty.
- `value` is the number exactly as written ("5,2" stays "5,2").
- `unit` only if written next to the value in the document; otherwise "".
- `date` only if a date for this fact is written in the document; otherwise "".
- SKIP: reference ranges ("норма 44-106"), phone numbers, ward/room numbers,
  ages, document numbers, and anything negated or not measured
  ("не визначався", "was not measured").
- Do not infer, compute or convert anything.
If there are no facts, call the tool with an empty list."""

TOOL = {
    "type": "function",
    "function": {
        "name": "record_facts",
        "description": "Record all facts found in the document, each with a verbatim quote.",
        "parameters": {
            "type": "object",
            "properties": {
                "facts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string", "enum": list(KINDS)},
                            "name": {"type": "string"},
                            "value": {"type": "string"},
                            "unit": {"type": "string"},
                            "date": {"type": "string"},
                            "evidence": {"type": "string"},
                        },
                        "required": ["kind", "name", "value", "evidence"],
                    },
                }
            },
            "required": ["facts"],
        },
    },
}


def prompt_id() -> str:
    """Відбиток усього, що визначає витяг цього шляху: промпт, схема інструмента
    і **код перевірки** (весь цей модуль).

    Код перевірки входить свідомо. Тут модель лише пропонує, а приймає код; зміна
    правила (напр. «кінець діапазону — не значення») змінює recall і precision
    так само, як зміна промпту. Без цього калібрування, зняте до правки, мовчки
    застосовувалось би після неї.
    """
    from pathlib import Path

    return fingerprint(
        SYSTEM_PROMPT
        + json.dumps(TOOL, sort_keys=True, ensure_ascii=False)
        + Path(__file__).read_text(encoding="utf-8")
    )


# ── виклик моделі ─────────────────────────────────────────────────────────────
def _claims_from_content(content: str) -> list[dict]:
    """Запасний шлях: модель відповіла JSON-текстом, а не викликом інструмента."""
    s = content.strip()
    if "```" in s:
        parts = s.split("```")
        s = parts[1] if len(parts) > 1 else s
        s = s[4:] if s.lower().startswith("json") else s
    for opener, closer in (("{", "}"), ("[", "]")):
        a, b = s.find(opener), s.rfind(closer)
        if a == -1 or b <= a:
            continue
        try:
            data = json.loads(s[a:b + 1])
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            data = data.get("facts", [])
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
    return []


def propose_facts(
    text: str, *, url: str | None = None, model: str | None = None
) -> list[dict]:
    """Запит до MedGemma 2 → сирі твердження `{kind,name,value,unit,date,evidence}`."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]
    content, calls = llm_client.chat_with_tools(
        messages, [TOOL],
        model=model or MEDGEMMA2_MODEL, base_url=url or MEDGEMMA2_URL,
        temperature=0.0, max_tokens=4096, timeout=240.0,
        service_name="MedGemma 2",
    )
    claims: list[dict] = []
    for call in calls:
        if call.get("name") != "record_facts":
            continue
        facts = call["arguments"].get("facts")
        if isinstance(facts, list):
            claims.extend(f for f in facts if isinstance(f, dict))
    if not calls:
        claims = _claims_from_content(content)
    return claims


# ── перевірка цитат ───────────────────────────────────────────────────────────
# Те саме згортання, що й у словника (`l2b_extractor._fold`): OCR русифікує
# українську, а модель цитує «як прочитала». Кожна заміна 1:1, тож мапа
# позицій лишається точною.
_HOMOGLYPHS = str.maketrans({"и": "і", "й": "і", "ы": "і", "ё": "е", "э": "е"})
# Типографські варіанти, які модель часто «виправляє» при цитуванні.
_TYPO = str.maketrans({"’": "'", "ʼ": "'", "‘": "'", "“": '"', "”": '"', "«": '"', "»": '"',
                       "–": "-", "—": "-", " ": " ", "μ": "µ"})


def _normalize(text: str) -> tuple[str, list[int]]:
    """Нормалізований текст і мапа «позиція в нормалізованому → в оригіналі».

    Нижній регістр, згортання омоглифів і типографіки, стискання пробілів.
    """
    out: list[str] = []
    index: list[int] = []
    prev_space = True
    for i, ch in enumerate(text):
        # `lower()` може дати більше одного символу («İ» → «i̇»): кожен вихідний
        # символ мапиться на свою позицію в оригіналі, інакше span «з'їжджає».
        for c in ch.lower():
            c = c.translate(_HOMOGLYPHS).translate(_TYPO)
            if c.isspace():
                if prev_space:
                    continue
                c = " "
                prev_space = True
            else:
                prev_space = False
            out.append(c)
            index.append(i)
    while out and out[-1] == " ":
        out.pop()
        index.pop()
    return "".join(out), index


def locate(evidence: str, text: str, *, min_len: int = 2) -> Optional[tuple[int, int]]:
    """Span цитати в оригіналі або None, якщо такого фрагмента в тексті немає.

    `min_len` відсікає «цитати» з одного символу, які знайдуться будь-де; для
    пошуку одиниці всередині вже знайденої цитати («%») він 1.
    """
    needle, _ = _normalize(evidence.strip().strip('"').strip())
    if len(needle) < min_len:
        return None
    hay, index = _normalize(text)
    pos = hay.find(needle)
    if pos == -1:
        return None
    return index[pos], index[pos + len(needle) - 1] + 1


# ── числа в тексті ────────────────────────────────────────────────────────────
# Число — окремий токен: не частина слова («HbA1c», «SpO2», «B12») і не шматок
# десяткового («5» у «5.6»). Мінус — лише як знак («BE -3.2»), не як тире
# діапазону: діапазони й дати відсікаються окремо.
_NUM_RE = re.compile(r"(?<![\w.,])(-?)(\d+(?:[.,]\d+)?)(?![\w]|[.,]\d)")
# Дата («2024-01-28», «15.03.2024р.», «03/02/2024») — без `\b`, бо після неї
# часто стоїть літера («р.», «T10:00»).
_DATE_IN_TEXT_RE = re.compile(r"(?<!\d)\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}(?!\d)")
# Діапазон «44-106», «3.5 – 5.1». Ліве число не може бути частиною слова
# («B12 - 320», «Т4 — 15.2») — там тире відокремлює назву від значення.
_RANGE_RE = re.compile(
    r"(?<![\w.,])(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)(?![\w]|[.,]\d)")


def _to_float(s: str) -> Optional[float]:
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


class _Num:
    """Число в координатах ОРИГІНАЛУ: значення, позиція, рядок як написано."""

    __slots__ = ("value", "start", "end", "raw")

    def __init__(self, value: float, start: int, end: int, raw: str) -> None:
        self.value, self.start, self.end, self.raw = value, start, end, raw


def numbers_in(text: str) -> list[_Num]:
    """Виміряні числа тексту: без дат і без кінців діапазонів.

    Рахується по ВСЬОМУ тексту, а не по цитаті: урізана цитата («Калій 5» з
    «Калій 5.6», «креатиніну 44» з «44-106») інакше ховала б від перевірки саме
    те, що робить число не тим.
    """
    blocked: list[tuple[int, int]] = [m.span() for m in _DATE_IN_TEXT_RE.finditer(text)]
    for m in _RANGE_RE.finditer(text):
        if any(a <= m.start() < b for a, b in blocked):
            continue  # «2024-03-01 — 135»: ліве число належить даті, це не діапазон
        blocked.append(m.span())
    out: list[_Num] = []
    for m in _NUM_RE.finditer(text):
        if any(a <= m.start(2) < b for a, b in blocked):
            continue
        sign = -1.0 if m.group(1) else 1.0
        start = m.start(1) if m.group(1) else m.start(2)
        out.append(_Num(sign * float(m.group(2).replace(",", ".")), start, m.end(), m.group(0)))
    return out


def value_in(value: str, evidence: str) -> Optional[_Num]:
    """Число зі значення, що є в `evidence` як виміряне число (див. `numbers_in`)."""
    m = re.search(r"-?\d+(?:[.,]\d+)?", value or "")
    if m is None:
        return None
    want = _to_float(m.group(0))
    for n in numbers_in(evidence):
        if n.value == want:
            return n
    return None


# Одиниця — токен ОДРАЗУ після числа (через пробіли, «|» таблиці чи двокрапку),
# з межею після неї: «g/L» не знайдеться всередині «mg/L», «g» — у «Hemoglobin».
_UNIT_GAP_RE = re.compile(r"[\s|:]*")


def unit_after(text: str, pos: int, unit: str) -> Optional[str]:
    """Одиниця моделі, якщо саме вона написана відразу після числа (як у тексті)."""
    u = (unit or "").strip()
    if not u:
        return None
    gap = _UNIT_GAP_RE.match(text, pos)
    at = gap.end() if gap else pos
    window = text[at:at + len(u) + 12]
    span = locate(u, window, min_len=1)
    if span is None or span[0] != 0:
        return None
    end = at + span[1]
    if end < len(text) and (text[end].isalnum() or text[end] == "/"):
        return None
    return text[at:end]


def unit_in(unit: str, evidence: str) -> Optional[str]:
    """Сумісність: одиниця, написана відразу після першого числа цитати."""
    nums = numbers_in(evidence)
    return unit_after(evidence, nums[0].end, unit) if nums else None


# ── кодування (детерміноване) ─────────────────────────────────────────────────
def _vocab_hits(text: str, terms: dict):
    from .l2b_extractor import _find_vocab_terms  # спільне ядро пошуку

    return _find_vocab_terms(text, terms)


def _vocab_hit(name: str, terms: dict):
    """Найдовший словниковий термін у назві, або None."""
    found = _vocab_hits(name, terms)
    if not found:
        return None
    term, info, _ = max(found, key=lambda t: len(t[0]))
    return term, info


def _term_in_span(text: str, span: tuple[int, int], terms: dict, code_attr: str, code: str):
    """Входження терміна з ТИМ САМИМ кодом усередині цитати (у координатах тексту).

    Назва, яку дала модель, не є доказом: доказ — термін у цитаті. Інакше цитата
    «Глюкоза 5.6» з назвою «Калій» записала б калій 5.6 (і хибний сигнал).
    """
    from .l2b_extractor import _fold

    hay = _fold(text[span[0]:span[1]])
    for term, info in sorted(terms.items(), key=lambda kv: -len(kv[0])):
        if getattr(info, code_attr) != code:
            continue
        # До трьох літер закінчення: «креатиніну», «гемоглобіну». Основу не
        # скорочуємо — «кал» знайшовся б у «калорії».
        m = re.search(rf"\b{re.escape(_fold(term))}\w{{0,3}}\b", hay, re.IGNORECASE)
        if m:
            return term, span[0] + m.start(), span[0] + m.end()
    return None


# Відміна / заборона препарату — в межах тієї самої клаузи, що й назва.
_STOP_RE = re.compile(
    r"відмін|скасов|припин|не приймати|не призначати|stopp|discontinu|withdraw|"
    r"cancel|ceased|held\b|do not take",
    re.IGNORECASE,
)
# Межа клаузи: «;», рядок, кома з пробілом, крапка перед великою літерою чи
# кінцем. НЕ десяткова крапка/кома («5.6», «2,5») і НЕ крапки-заповнювачі
# («Креатинін .......... 96») — інакше значення відрізалось би від свого терміна.
_CLAUSE_SPLIT_RE = re.compile(r"[;\n]|,(?=\s)|\.(?=\s*(?:[A-ZА-ЯІЇЄҐ]|$))")
# Показник, якого не вимірювали: числа в нього немає, і чуже число з тієї самої
# лінії («Potassium not measured. Glucose 4.4») йому не належить.
_NEGATED_RE = re.compile(
    r"не\s+(?:визнач|досліджув|проводил|вимірюв|бра|здава)|"
    r"not\s+(?:measured|available|done|performed|determined|tested|obtained)|"
    r"\bn/a\b|\bнема[єе]\b",
    re.IGNORECASE,
)


def _clause(text: str, pos: int) -> tuple[int, int]:
    """Межі клаузи навколо позиції (див. `_CLAUSE_SPLIT_RE`)."""
    start = 0
    for m in _CLAUSE_SPLIT_RE.finditer(text, 0, pos):
        start = m.end()
    m = _CLAUSE_SPLIT_RE.search(text, pos)
    return start, (m.start() if m else len(text))


_DATE_FORMATS = ("%Y-%m-%d", "%d.%m.%Y", "%d.%m.%y", "%m/%d/%Y", "%d/%m/%Y")


def _parse_date(raw: str) -> Optional[datetime]:
    s = (raw or "").strip()
    for sep in (" - ", " – ", " — ", " to ", " по "):
        if sep in s:
            s = s.split(sep)[-1].strip()  # період → його кінець
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def to_resources(
    claims: list[dict], doc: Document, patient_id: str, *,
    extracted_by: str, prompt_id: Optional[str],
) -> tuple[list[Observation], list[MedicationRequest], list[Condition], list[dict]]:
    """Перевірити твердження по оригіналу й перетворити прийняті на FHIR-ресурси.

    Для кожного твердження в координатах оригіналу:
    цитата є в тексті → термін із тим самим кодом є в цитаті → значення — ПЕРШЕ
    виміряне число після терміна (не з сусіднього показника) → одиниця одразу
    після числа → для ліків: клауза не каже «відмінено».

    Повертає (observations, medications, conditions, rejected); кожне відкинуте
    твердження несе причину.
    """
    from .l2b_extractor import _stable_id, frequency_at  # одна граматика кратності

    vocab = load_vocab()
    subject = Reference(reference=f"Patient/{patient_id}")
    text = doc.text
    all_numbers = numbers_in(text)
    observations: list[Observation] = []
    medications: list[MedicationRequest] = []
    conditions: list[Condition] = []
    rejected: list[dict] = []
    seen: set[str] = set()

    def reject(claim: dict, reason: str) -> None:
        rejected.append({**{k: claim.get(k) for k in ("kind", "name", "value", "evidence")},
                         "reason": reason})

    def first_number_after(pos: int, limit: int) -> Optional[_Num]:
        for n in all_numbers:
            if n.start >= pos:
                return n if n.start < limit else None
        return None

    for claim in claims:
        kind = str(claim.get("kind") or "").strip().lower()
        name = str(claim.get("name") or "").strip()
        evidence = str(claim.get("evidence") or "")
        if kind not in KINDS or not name:
            reject(claim, "malformed")
            continue
        span = locate(evidence, text)
        if span is None:
            reject(claim, "evidence_not_in_source")
            continue
        # Значення може стояти одразу за урізаною цитатою; шукаємо до кінця рядка.
        line_end = text.find("\n", span[1])
        limit = len(text) if line_end == -1 else line_end

        def provenance(date_stated: bool = False, sp: tuple[int, int] = span) -> Provenance:
            return Provenance(
                source_doc_id=doc.id, extracted_by=extracted_by, prompt_id=prompt_id,
                confidence=None, source_span=sp, date_stated=date_stated,
            )

        if kind == "condition":
            hit = _vocab_hit(name, vocab.conditions)
            if hit is None:
                reject(claim, "uncoded_condition")
                continue
            term, info = hit
            if _term_in_span(text, span, vocab.conditions, "snomed", info.snomed) is None:
                reject(claim, "name_not_in_evidence")
                continue
            cid = _stable_id("cond", doc.id, info.snomed)
            if cid in seen:
                continue
            seen.add(cid)
            conditions.append(Condition(
                id=cid, subject=subject, clinicalStatus="active",
                code=CodeableConcept(
                    coding=[Coding(system=Sys.SNOMED, code=info.snomed, display=info.display)],
                    text=term,
                ),
                onsetDateTime=doc.received_at, provenance=provenance(),
            ))
            continue

        if kind == "medication":
            hit = _vocab_hit(name, vocab.medications)
            if hit is None:
                # Без RxNorm шар L1 ліки не бачить; вигадувати код не будемо.
                reject(claim, "uncoded_medication")
                continue
            _, info = hit
            found = _term_in_span(text, span, vocab.medications, "rxnorm", info.rxnorm)
            if found is None:
                reject(claim, "name_not_in_evidence")
                continue
            term, t_start, t_end = found
            c_start, c_end = _clause(text, t_start)
            if _STOP_RE.search(text, c_start, c_end):
                reject(claim, "discontinued")
                continue
            dose: Optional[float] = None
            raw_value = str(claim.get("value") or "").strip()
            if raw_value:
                # Доза — перше число З ОДИНИЦЕЮ мг у клаузі препарату, а не перше
                # число взагалі: «по 1 таблетці 1000 мг» — доза 1000, не 1.
                want = value_in(raw_value, raw_value)
                in_clause = [n for n in all_numbers if t_end <= n.start < min(c_end, limit)]
                dosed = [n for n in in_clause
                         if unit_after(text, n.end, "мг") or unit_after(text, n.end, "mg")]
                num = (dosed or in_clause or [None])[0]
                if num is None or want is None or num.value != want.value:
                    reject(claim, "value_not_in_evidence")
                    continue
                unit = (unit_after(text, num.end, str(claim.get("unit") or "")) or "").lower()
                if unit in ("мг", "mg"):
                    # Кратність — по ТЕКСТУ після одиниці, а не лише в межах цитати:
                    # модель цілком законно цитує «Метформін 850 мг» без «тричі».
                    unit_end = text.lower().find(unit, num.end) + len(unit)
                    dose = num.value * frequency_at(text, unit_end)
            mid = _stable_id("med", doc.id, info.rxnorm, dose)
            if mid in seen:
                continue
            seen.add(mid)
            medications.append(MedicationRequest(
                id=mid, status="active", intent="order", subject=subject,
                medicationCodeableConcept=CodeableConcept(
                    coding=[Coding(system=Sys.RXNORM, code=info.rxnorm, display=info.display)],
                    text=term.capitalize(),
                ),
                dose_mg_per_day=dose, provenance=provenance(),
            ))
            continue

        # lab / vital
        hit = _vocab_hit(name, vocab.labs)
        if hit is not None:
            _, info = hit
            found = _term_in_span(text, span, vocab.labs, "loinc", info.loinc)
            if found is None:
                reject(claim, "name_not_in_evidence")
                continue
            _, t_start, t_end = found
            loinc, display = info.loinc, info.display
        else:
            from .l2b_stage2_lora import _resolve_loinc

            name_span = locate(name, text[span[0]:span[1]])
            if name_span is None:
                reject(claim, "name_not_in_evidence")
                continue
            t_start, t_end = span[0] + name_span[0], span[0] + name_span[1]
            bridge = _resolve_loinc(name)
            loinc, display = bridge if bridge else (None, None)
        # Значення шукаємо лише в клаузі терміна: за її межею починається інший
        # показник, і його число цьому не належить.
        c_start, c_end = _clause(text, t_start)
        if _NEGATED_RE.search(text, c_start, c_end):
            reject(claim, "negated")
            continue
        num = first_number_after(t_end, min(limit, c_end))
        want = value_in(str(claim.get("value") or ""), str(claim.get("value") or ""))
        if num is None or want is None or num.value != want.value:
            reject(claim, "value_not_in_evidence")
            continue
        unit = unit_after(text, num.end, str(claim.get("unit") or ""))
        eff = None
        date_stated = False
        raw_date = str(claim.get("date") or "").strip()
        if raw_date and locate(raw_date, text) is not None:
            parsed = _parse_date(raw_date)
            if parsed is not None and doc.received_at is not None:
                eff = parsed.replace(tzinfo=doc.received_at.tzinfo)
                date_stated = True
            elif parsed is not None:
                eff, date_stated = parsed, True
        if eff is None:
            eff = doc.received_at
        coding = [Coding(system=Sys.LOINC, code=loinc, display=display)] if loinc else []
        oid = _stable_id("obs", doc.id, loinc or name.lower(), num.raw.lstrip("-"), eff)
        if oid in seen:
            continue
        seen.add(oid)
        # span факту — від терміна до кінця числа/одиниці: саме це підсвітить UI.
        fact_end = num.end + (len(unit) if unit else 0)
        observations.append(Observation(
            id=oid, status="final", subject=subject, effectiveDateTime=eff,
            code=CodeableConcept(coding=coding, text=name),
            valueQuantity=Quantity(value=num.value, unit=unit),
            provenance=provenance(date_stated, (min(t_start, span[0]), max(fact_end, span[1]))),
        ))
    return observations, medications, conditions, rejected
