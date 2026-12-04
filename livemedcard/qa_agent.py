"""Агентний Q&A (пілот, opt-in): модель відповідає, викликаючи лише інструменти.

Детермінований `qa.QA` лишається дефолтом: згенерована відповідь про пацієнта
потребує перевірки на галюцинації, яка коштує більше за саму відповідь
(`docs/cpr.md` §3). Цей модуль — контрольований експеримент проти цього тези:
локальна LLM (MedGemma 2) не пише відповідь «з голови», а

1. викликає **лише read-only інструменти** над карткою — кожен елемент, що вони
   повертають, несе стабільне посилання (`fact:<id>`, `med:<id>`, `signal:<key>`,
   `doc:<doc>:<start>-<end>`, `range:<loinc>`);
2. завершує викликом `answer(claims=[{text, refs}])`;
3. кожне твердження **перевіряється кодом**, а не моделлю.

Правила перевірки (твердження показується, лише якщо виконано ВСІ три):

* (а) є ≥1 посилання;
* (б) кожне посилання справді повернув інструмент У ЦІЙ сесії — і до ходу, у якому
  модель викликала `answer` (вгадати `fact:obs-…` нікому не вдасться, а
  `signal:…` вгадується легко — тож «бачила» означає «отримала у відповіді»);
* (в) кожне число в тексті твердження є серед чисел payload-у принаймні одного з
  його посилань (кома → крапка: «5,2» = 5.2). Числа, що входять до самих
  посилань, не рахуються. Обчислення («зросло на 47») навмисно не проходять: числа
  не було в даних, а арифметику модель може зробити хибно.

Немає жодного твердження, що вижило, модель не викликала `answer` за ліміт
раундів або сервер недоступний → відповідь дає детермінований `QA.ask`, і це
явно зазначено в результаті (`fallback`, `fallback_reason`).

**Межа детермінізму** (як у `temporal.py`): модуль НЕ породжує сигналів безпеки —
не імпортує `Signal` і не викликає детектори L1/L2a. Він лише ЧИТАЄ
`card.current_signals()`; закріплено AST-тестом.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from . import config, llm_client
from .lang import Lang, detect_lang
from .qa import _KEYWORD_TO_LOINC, QA
from .reference import range_for
from .retrieval import chunk, rank
from .versioning import agent as agent_id
from .versioning import fingerprint

MAX_ROUNDS = 5
_MAX_ITEMS = 30  # стеля елементів на один виклик інструмента: картка мала, але не безмежна

_LANG_NAME: dict[Lang, str] = {"uk": "Ukrainian", "en": "English"}

_SYSTEM_TEMPLATE = (
    "You answer questions about ONE patient's medical record using ONLY the provided "
    "tools. The tools are read-only and return items, each with a `ref` string.\n"
    "Rules:\n"
    "1. Never use outside knowledge about the patient. Facts come only from tool results.\n"
    "2. Finish by calling the `answer` tool with a list of claims. Each claim is "
    "{{\"text\": ..., \"refs\": [...]}} and cites the `ref` strings of the items that "
    "support it, copied exactly.\n"
    "3. Quote numbers exactly as the tool returned them. Do not compute, round or "
    "convert numbers; a claim with a number that is absent from its cited items is "
    "discarded.\n"
    "4. One short claim per fact. Do not give medical advice or diagnoses; report what "
    "the record says. Signals (`list_signals`) are computed by the system — report "
    "them, never invent your own.\n"
    "5. A claim without refs is discarded. If the record does not contain the answer, "
    "call `answer` with an empty claims list.\n"
    "6. Write the claim text in {language}."
)

_STR = {"type": "string"}


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required},
    }}


TOOLS: list[dict] = [
    _fn("search_facts",
        "Find lab/vital measurements by analyte name (any language) or LOINC code, "
        "e.g. 'creatinine', 'креатинін', '2160-0'.",
        {"query": _STR}, ["query"]),
    _fn("get_timeline",
        "Full time series of one analyte by LOINC code, plus its reference range.",
        {"loinc": _STR}, ["loinc"]),
    _fn("list_medications", "All prescribed medications with daily dose.", {}, []),
    _fn("list_signals",
        "Safety and trend signals the system computed deterministically "
        "(interactions, dose limits, range breaches, trends).", {}, []),
    _fn("search_documents",
        "Ranked passages from the original document texts, with document id and "
        "character offsets.",
        {"query": _STR}, ["query"]),
    _fn("answer",
        "Finish: submit the final answer as claims, each citing the refs that support it.",
        {"claims": {"type": "array", "items": {
            "type": "object",
            "properties": {"text": _STR, "refs": {"type": "array", "items": _STR}},
            "required": ["text", "refs"],
        }}}, ["claims"]),
]

_READ_ONLY = {"search_facts", "get_timeline", "list_medications", "list_signals",
              "search_documents"}


def prompt_id() -> str:
    """Відбиток системного промпту + схем інструментів (ст. 12: чим саме відповіло)."""
    return fingerprint(_SYSTEM_TEMPLATE + json.dumps(TOOLS, sort_keys=True))


def enabled() -> bool:
    """Пілот вимкнено за замовчуванням; вмикається `LMC_QA_AGENT`."""
    return config.QA_AGENT


# ── результат ─────────────────────────────────────────────────────────────────
class Claim(BaseModel):
    text: str
    refs: list[str] = Field(default_factory=list)


class DroppedClaim(Claim):
    reason: str


class AgentAnswer(BaseModel):
    """Сумісний з `qa.Answer` (text + sources) плюс повний слід перевірки."""

    text: str
    sources: list[str] = Field(default_factory=list)  # id документів за збереженими ref-ами
    claims: list[Claim] = Field(default_factory=list)  # показані (пройшли перевірку)
    dropped_claims: list[DroppedClaim] = Field(default_factory=list)
    generated: bool = False  # текст написала модель
    fallback: bool = False  # відповідь дав детермінований QA
    fallback_reason: str = ""
    agent: str = ""
    prompt_id: str = ""
    rounds: int = 0
    tool_calls: int = 0


# ── реєстр посилань сесії ─────────────────────────────────────────────────────
class _Entry(BaseModel):
    payload: str  # текст, у якому шукаються числа твердження
    docs: list[str] = Field(default_factory=list)
    # Числа й дати, якими елемент МОЖЕ підтвердити твердження. Коди (LOINC,
    # RxNorm) і дати сюди як числа не входять: інакше «креатинін 2160» підтвердив
    # би LOINC 2160-0, а «15» — день дати 2024-10-15.
    numbers: list[float] = Field(default_factory=list)
    dates: list[str] = Field(default_factory=list)  # ISO YYYY-MM-DD


class _Session:
    """Інструменти над карткою + реєстр усього, що модель отримала в цій сесії."""

    def __init__(self, card: Any, lang: Lang) -> None:
        self.card = card
        self.lang = lang
        self.registry: dict[str, _Entry] = {}

    # Елемент → (видимий моделі dict, запис реєстру). `ref` у payload не входить:
    # цифри з id (хеші) не повинні «підтверджувати» числа в тексті.
    def _emit(self, ref: str, shown: dict, payload: dict, docs: list[str]) -> dict:
        numbers: set[float] = set()
        dates: set[str] = set()
        for key, value in payload.items():
            if key in _CODE_KEYS or value is None or isinstance(value, bool):
                continue
            if key == "date" and isinstance(value, str):
                dates |= _dates(value)
                continue
            text = str(value)
            dates |= _dates(text)
            numbers |= _numbers(_DATE_ANY_RE.sub(" ", text))
        self.registry[ref] = _Entry(
            payload=json.dumps(payload, ensure_ascii=False), docs=[d for d in docs if d],
            numbers=sorted(numbers), dates=sorted(dates),
        )
        return {"ref": ref, **shown}

    def _fact(self, f) -> dict:
        body = {
            "analyte": f.keyword, "loinc": f.loinc, "value": f.value, "unit": f.unit,
            "date": f.ts.date().isoformat(),
            "date_from_document": f.date_stated,
        }
        return self._emit(f"fact:{f.obs_id}", {**body, "source_doc": f.source_doc_id},
                          body, [f.source_doc_id or ""])

    def search_facts(self, query: str = "") -> dict:
        q = (query or "").lower()
        loincs = self._match_loincs(q)
        facts = []
        for lo in loincs:
            facts.extend(self.card.factstore.series(lo))
        if not loincs:  # назва з картки (у т.ч. нестандартна, без LOINC-мапи)
            facts = [f for f in self.card.factstore.all_facts()
                     if q and (q in f.keyword.lower() or f.keyword.lower() in q)]
        facts.sort(key=lambda f: (f.keyword, f.ts))
        # Стеля — з кінця ряду: найсвіжіші виміри важливіші за найстаріші.
        out: dict[str, Any] = {"items": [self._fact(f) for f in facts[-_MAX_ITEMS:]]}
        if not facts:
            out["note"] = "no matching facts"
            out["available_loincs"] = self.card.factstore.loincs()
        return out

    @staticmethod
    def _match_loincs(q: str) -> list[str]:
        """LOINC з тексту запиту: код напряму або ключові слова qa.py.

        Найдовший збіг виграє: «glycated hemoglobin» не має тягти за собою й
        звичайний «hemoglobin».
        """
        found: dict[str, None] = {}
        for token in re.findall(r"\d{3,5}-\d", q):
            found.setdefault(token, None)
        hits = [kw for kw in _KEYWORD_TO_LOINC if kw in q]
        hits = [k for k in hits if not any(k != o and k in o for o in hits)]
        for kw in hits:
            found.setdefault(_KEYWORD_TO_LOINC[kw], None)
        return list(found)

    def get_timeline(self, loinc: str = "") -> dict:
        loinc = (loinc or "").strip()
        series = self.card.factstore.series(loinc)
        out: dict[str, Any] = {"items": [self._fact(f) for f in series[-_MAX_ITEMS:]]}
        rng = range_for(loinc, self.card.patient.gender)
        if rng is not None:
            body = {"analyte": rng.keyword_en or rng.keyword, "loinc": loinc,
                    "reference_low": rng.low, "reference_high": rng.high,
                    "unit": rng.unit}
            out["items"].append(self._emit(f"range:{loinc}", body, body, []))
        if not series:
            out["note"] = "no measurements for this LOINC"
            out["available_loincs"] = self.card.factstore.loincs()
        return out

    def list_medications(self) -> dict:
        from .fhir import rxnorm_of

        items = []
        for m in self.card.medications[:_MAX_ITEMS]:
            doc = m.provenance.source_doc_id if m.provenance else ""
            body = {
                "medication": m.medicationCodeableConcept.text, "rxnorm": rxnorm_of(m),
                "status": m.status, "dose_mg_per_day": m.dose_mg_per_day,
            }
            items.append(self._emit(f"med:{m.id}", {**body, "source_doc": doc}, body, [doc]))
        out: dict[str, Any] = {"items": items}
        if not items:
            out["note"] = "no medications in the record"
        return out

    def list_signals(self) -> dict:
        items = []
        # Лише ЧИТАННЯ: сигнали рахує конвеєр, цей модуль їх не породжує.
        for s in self.card.current_signals(self.lang)[:_MAX_ITEMS]:
            body = {"kind": s.kind, "severity": s.severity, "detail": s.detail}
            items.append(self._emit(f"signal:{s.key}", body, body, self._signal_docs(s)))
        out: dict[str, Any] = {"items": items}
        if not items:
            out["note"] = "no signals"
        return out

    def _signal_docs(self, s) -> list[str]:
        """Документи-джерела сигналу: через ресурси-суб'єкти або ряд LOINC."""
        docs: list[str] = []
        for subj in s.subjects:
            if subj in self.card.graph.g:
                docs += [d.split("/", 1)[-1] for d in self.card.graph.provenance_of(subj)]
            else:
                docs += [f.source_doc_id or "" for f in self.card.factstore.series(subj)]
        return docs

    def _passages(self) -> list[tuple[str, Any]]:
        """Усі пасажі карти: (тег іпостасі, Passage). Тег `gen:` — текст моделі."""
        out = []
        for nid in self.card.graph.nodes_of_type("Document"):
            node = self.card.graph.g.nodes[nid]
            doc_id = nid.split("/", 1)[-1]
            for field, tag in (("text", ""), ("generated_text", "gen:")):
                out.extend((tag, p) for p in chunk(doc_id, node.get(field) or ""))
        return out

    def _passage_item(self, tag: str, p) -> dict:
        ref = f"doc:{p.doc_id}:{tag}{p.span[0]}-{p.span[1]}"
        body = {"text": p.text, "generated_by_model": bool(tag)}
        return self._emit(ref, {**body, "doc": p.doc_id, "span": list(p.span)},
                          body, [p.doc_id])

    def search_documents(self, query: str = "") -> dict:
        passages = self._passages()
        by_id = {id(p): tag for tag, p in passages}
        hits = rank(query or "", [p for _, p in passages], top_k=5)  # лексично, offline
        items = [self._passage_item(by_id[id(p)], p) for p in hits]
        out: dict[str, Any] = {"items": items}
        if not items:
            out["note"] = "no matching passages"
        return out

    def index_everything(self) -> None:
        """Повний реєстр усього, що інструменти МОГЛИ б повернути (для перевірки)."""
        for lo in self.card.factstore.loincs():
            self.get_timeline(lo)
        self.search_facts("")  # факти без LOINC
        for f in self.card.factstore.uncoded():
            self._fact(f)
        self.list_medications()
        self.list_signals()
        for tag, p in self._passages():
            self._passage_item(tag, p)

    def run(self, name: str, args: dict) -> dict:
        """Виконати read-only інструмент; помилки — у відповідь моделі, а не виняток."""
        if name not in _READ_ONLY:
            return {"error": f"unknown tool {name!r}"}
        clean = {k: v for k, v in args.items() if isinstance(v, str)}
        try:
            return getattr(self, name)(**clean)
        except TypeError as exc:  # зайві/відсутні аргументи
            return {"error": f"bad arguments: {exc}"}


# ── перевірка тверджень ───────────────────────────────────────────────────────
_NUM_RE = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?(?![\w]|[.,]\d)")
_CODE_KEYS = frozenset({"loinc", "rxnorm", "snomed", "code", "date_from_document"})
_ISO_RE = re.compile(r"(?<!\d)(\d{4})-(\d{1,2})-(\d{1,2})(?!\d)")
_DMY_RE = re.compile(r"(?<!\d)(\d{1,2})[./](\d{1,2})[./](\d{4})(?!\d)")
# Дати словами — так модель природно пише відповідь («October 15, 2024»,
# «15 жовтня 2024 року»). Без них правдиве твердження з датою відкидалось би
# через «непідтверджені» 15 і 2024 (виміряно: 3 з 3 відкинутих у E4B).
_MONTHS: dict[str, int] = {}
for _i, _names in enumerate((
    ("january", "jan", "січня", "січень"), ("february", "feb", "лютого", "лютий"),
    ("march", "mar", "березня", "березень"), ("april", "apr", "квітня", "квітень"),
    ("may", "травня", "травень"), ("june", "jun", "червня", "червень"),
    ("july", "jul", "липня", "липень"), ("august", "aug", "серпня", "серпень"),
    ("september", "sep", "sept", "вересня", "вересень"),
    ("october", "oct", "жовтня", "жовтень"), ("november", "nov", "листопада", "листопад"),
    ("december", "dec", "грудня", "грудень"),
), start=1):
    for _n in _names:
        _MONTHS[_n] = _i
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_MDY_WORD_RE = re.compile(
    rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})(?!\d)", re.IGNORECASE)
_DMY_WORD_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_ALT})\.?,?\s+(\d{{4}})(?!\d)"
    r"(?:\s*(?:року|р\.))?", re.IGNORECASE)
_DATE_ANY_RE = re.compile(
    f"{_ISO_RE.pattern}|{_DMY_RE.pattern}|{_MDY_WORD_RE.pattern}|{_DMY_WORD_RE.pattern}",
    re.IGNORECASE)


def _numbers(text: str) -> set[float]:
    return {float(m.replace(",", ".")) for m in _NUM_RE.findall(text)}


def _date_mentions(text: str) -> list[set[str]]:
    """Кожна згадана дата — множина її ISO-прочитань. «03/02/2024» неоднозначна
    (MM/DD чи DD/MM), тож має два прочитання; підтвердити треба хоча б одне."""
    out: list[set[str]] = []
    for y, m, d in _ISO_RE.findall(text):
        out.append({f"{int(y):04d}-{int(m):02d}-{int(d):02d}"})
    for a, b, y in _DMY_RE.findall(text):
        out.append({
            f"{int(y):04d}-{int(mm):02d}-{int(dd):02d}"
            for dd, mm in ((a, b), (b, a)) if 1 <= int(mm) <= 12 and 1 <= int(dd) <= 31
        })
    for mon, d, y in _MDY_WORD_RE.findall(text):
        out.append({f"{int(y):04d}-{_MONTHS[mon.lower()]:02d}-{int(d):02d}"})
    for d, mon, y in _DMY_WORD_RE.findall(text):
        out.append({f"{int(y):04d}-{_MONTHS[mon.lower()]:02d}-{int(d):02d}"})
    return [m for m in out if m]


def _dates(text: str) -> set[str]:
    """Усі ISO-прочитання дат тексту (для реєстру елементів)."""
    return set().union(*_date_mentions(text)) if text else set()


def _claim_numbers(text: str, refs: list[str]) -> set[float]:
    """Числа в тексті твердження без дат і без тих, що є частиною посилань.

    Вирізаються лише справжні посилання (видані інструментами), а не будь-що
    схоже на `range:…` — інакше «(normal range:50-200)» у прозі ховав би вигадану
    норму від перевірки.
    """
    for ref in sorted(refs, key=len, reverse=True):
        text = text.replace(ref, " ")
    return _numbers(_DATE_ANY_RE.sub(" ", text))


def verify_claims(
    raw: Any, registry: dict[str, _Entry], allowed: set[str]
) -> tuple[list[Claim], list[DroppedClaim]]:
    """Відфільтрувати твердження за правилами (а)–(в); повертає (збережені, відкинуті).

    `allowed` — посилання, видані ДО ходу з `answer` (підмножина `registry`).
    """
    kept: list[Claim] = []
    dropped: list[DroppedClaim] = []
    if not isinstance(raw, list):
        return kept, [DroppedClaim(text="", reason="malformed: claims is not a list")]
    for item in raw:
        if not (isinstance(item, dict) and isinstance(item.get("text"), str)
                and item["text"].strip()):
            dropped.append(DroppedClaim(text=str(item)[:200], reason="malformed claim"))
            continue
        text = item["text"].strip()
        refs_raw = item.get("refs")
        refs = list(dict.fromkeys(
            r.strip() for r in refs_raw if isinstance(r, str) and r.strip()
        )) if isinstance(refs_raw, list) else []
        if not refs:
            dropped.append(DroppedClaim(text=text, refs=refs, reason="no_refs"))
            continue
        unknown = [r for r in refs if r not in allowed]
        if unknown:
            dropped.append(DroppedClaim(
                text=text, refs=refs, reason="unknown_ref: " + ", ".join(unknown)))
            continue
        available: set[float] = set()
        known_dates: set[str] = set()
        for r in refs:
            available |= set(registry[r].numbers)
            known_dates |= set(registry[r].dates)
        unknown_dates = [m for m in _date_mentions(text) if not m & known_dates]
        if unknown_dates:
            dropped.append(DroppedClaim(
                text=text, refs=refs,
                reason="date_not_in_refs: " + ", ".join(sorted(min(m) for m in unknown_dates))))
            continue
        missing = sorted(
            n for n in _claim_numbers(text, list(allowed)) if n not in available)
        if missing:
            dropped.append(DroppedClaim(
                text=text, refs=refs,
                reason="number_not_in_refs: " + ", ".join(f"{n:g}" for n in missing)))
            continue
        kept.append(Claim(text=text, refs=refs))
    return kept, dropped


# ── цикл ──────────────────────────────────────────────────────────────────────
def reverify(card: Any, claims: list[Claim], lang: Lang = "uk") -> list[DroppedClaim]:
    """Незалежна повторна перевірка показаних тверджень проти ВСІЄЇ картки.

    Не залежить від того, що бачила модель: реєстр будується з усіх даних картки.
    Повертає твердження, які не проходять (для показаних має бути порожньо).
    """
    session = _Session(card, lang)
    session.index_everything()
    _, bad = verify_claims(
        [c.model_dump() for c in claims], session.registry, set(session.registry))
    return bad


def _assistant_message(content: str, calls: list[dict]) -> dict:
    return {
        "role": "assistant", "content": content or None,
        "tool_calls": [{
            "id": c["id"], "type": "function",
            "function": {"name": c["name"],
                         "arguments": json.dumps(c["arguments"], ensure_ascii=False)},
        } for c in calls],
    }


def _deterministic(card: Any, question: str) -> tuple[str, list[str]]:
    qa = QA(
        card.factstore, card.graph, card.current_signals(detect_lang(question)),
        sex=card.patient.gender, temporal=card.temporal(),
    )
    ans = qa.ask(question)
    return ans.text, ans.sources


def answer_question(
    card: Any,
    question: str,
    *,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_rounds: int = MAX_ROUNDS,
    temperature: float = 0.0,
    timeout: float = 180.0,
) -> AgentAnswer:
    """Агентна відповідь на питання про картку, або детермінований fallback."""
    lang = detect_lang(question)
    model = model or config.QA_AGENT_MODEL or None
    base_url = base_url or config.QA_AGENT_URL
    meta = {"agent": agent_id("qa_agent", model), "prompt_id": prompt_id()}
    session = _Session(card, lang)
    messages: list[dict] = [
        {"role": "system", "content": _SYSTEM_TEMPLATE.format(language=_LANG_NAME[lang])},
        {"role": "user", "content": question},
    ]
    dropped: list[DroppedClaim] = []
    n_calls = 0
    rounds = 0

    def fallback(reason: str) -> AgentAnswer:
        text, sources = _deterministic(card, question)
        return AgentAnswer(
            text=text, sources=sources, dropped_claims=dropped, generated=False,
            fallback=True, fallback_reason=reason, rounds=rounds, tool_calls=n_calls,
            **meta,
        )

    for rounds in range(1, max_rounds + 1):
        # Останній раунд примушує `answer`: без цього модель, що «досліджує» до
        # кінця ліміту, гарантовано не відповість. Іменований `tool_choice`
        # ({"function": {"name": …}}) LM Studio відхиляє (400, виміряно), тож
        # примус — це `required` при списку з одного інструмента.
        last = rounds == max_rounds
        choice = "required" if last else "auto"
        tools = [t for t in TOOLS if t["function"]["name"] == "answer"] if last else TOOLS
        try:
            content, calls = llm_client.chat_with_tools(
                messages, tools, model=model, base_url=base_url,
                temperature=temperature, timeout=timeout,
                service_name="агентним Q&A", tool_choice=choice,
            )
        except llm_client.LLMError as exc:
            return fallback(f"llm_error: {exc}")

        if not calls:
            # Текст без виклику інструмента — не відповідь: за правилами пілота
            # твердження без посилань не існують.
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user",
                             "content": "Use the tools, then finish by calling `answer`."})
            continue

        seen_before = set(session.registry)  # що модель реально бачила до цього ходу
        messages.append(_assistant_message(content, calls))
        final: Optional[dict] = None
        for call in calls:
            n_calls += 1
            if call["name"] == "answer":
                final = call
                result: dict = {"status": "received"}
            else:
                result = session.run(call["name"], call["arguments"])
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False)})

        if final is not None:
            kept, bad = verify_claims(
                final["arguments"].get("claims"), session.registry, seen_before)
            dropped.extend(bad)
            if not kept:
                return fallback("no_verified_claims")
            docs = list(dict.fromkeys(
                d for c in kept for r in c.refs for d in session.registry[r].docs))
            return AgentAnswer(
                text="\n".join(c.text for c in kept), sources=docs, claims=kept,
                dropped_claims=dropped, generated=True, fallback=False,
                rounds=rounds, tool_calls=n_calls, **meta,
            )

    return fallback("no_answer_within_round_limit")
