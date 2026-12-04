"""MedGemma 2: міркування Gemma 4, калібрування за моделлю, витяг із цитатами.

Реальний сервер не потрібен: `llm_client.chat_with_tools` підміняється
сценарієм. Перевіряється не модель, а те, що код робить з її відповіддю —
це і є межа детермінізму.
"""
from __future__ import annotations

import json
from datetime import date, datetime
from unittest.mock import MagicMock, patch

import pytest

from livemedcard import calibration, llm_client
from livemedcard.config import UNVERIFIED_CONFIDENCE
from livemedcard.dto import Document
from livemedcard.fhir import Patient, loinc_of, rxnorm_of
from livemedcard.layers import l2b_medgemma2 as mg2
from livemedcard.layers.l2b_extractor import MedGemma2Extractor, StubExtractor
from livemedcard.layers.l2b_stage1 import extract_json_object
from livemedcard.pipeline import LiveMedCard
from livemedcard.versioning import agent


# ── фаза 1: міркування Gemma 4 не мають дійти до парсера ──────────────────────
def test_gemma4_channel_thought_is_stripped():
    raw = '<|channel>thought\nмабуть {"LABS": "вигадка"}<channel|>{"LABS": "Креатинін: 121"}'
    assert llm_client.strip_reasoning(raw) == '{"LABS": "Креатинін: 121"}'


def test_stage1_parser_ignores_json_inside_gemma4_reasoning():
    """Регрес, заради якого патч: перша «{» належала міркуванням."""
    raw = (
        '<|channel>thought\nчернетка {"LABS": "Калій: 9.9"}\n<channel|>'
        '{"LABS": "Калій: 4.4", "VITALS": "not stated"}'
    )
    assert extract_json_object(raw)["LABS"] == "Калій: 4.4"


def test_gemma3_and_think_wrappers_still_stripped():
    assert llm_client.strip_reasoning("<unused94>thought\nx<unused95>ok") == "ok"
    assert llm_client.strip_reasoning("<think>x</think>ok") == "ok"


def test_unclosed_reasoning_keeps_answer_by_default():
    """Незакритий блок не має з'їдати відповідь, що йде за ним."""
    s = llm_client.strip_reasoning("<unused95>thought\n[1, 2]")
    assert "[1, 2]" in s and "<unused95>" not in s
    assert llm_client.strip_reasoning("<think>half", drop_unclosed=True) == ""


def _fake_urlopen(payloads: list):
    def opener(req, timeout=None):
        payloads.append(json.loads(req.data.decode("utf-8")))
        resp = MagicMock()
        resp.read.return_value = json.dumps(
            {"choices": [{"message": {"content": "ok"}}]}
        ).encode("utf-8")
        resp.__enter__.return_value = resp
        return resp
    return opener


def test_thinking_disabled_on_every_request_but_explicit_flag_wins():
    sent: list = []
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen(sent)):
        llm_client.chat_completions([{"role": "user", "content": "x"}], model="m")
        llm_client.chat_completions(
            [{"role": "user", "content": "x"}], model="m",
            extra_body={"chat_template_kwargs": {"enable_thinking": True, "mode": "md"}},
        )
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent[1]["chat_template_kwargs"] == {"enable_thinking": True, "mode": "md"}


def test_chat_with_tools_parses_tool_calls():
    msg = {"content": "", "tool_calls": [{"id": "c1", "function": {
        "name": "record_facts", "arguments": '{"facts": []}'}}, {"function": {
        "name": "record_facts", "arguments": "{broken"}}]}

    def opener(req, timeout=None):
        payload = json.loads(req.data.decode("utf-8"))
        assert payload["tools"][0]["function"]["name"] == "t"
        resp = MagicMock()
        resp.read.return_value = json.dumps({"choices": [{"message": msg}]}).encode()
        resp.__enter__.return_value = resp
        return resp

    with patch("urllib.request.urlopen", side_effect=opener):
        text, calls = llm_client.chat_with_tools(
            [{"role": "user", "content": "x"}],
            [{"type": "function", "function": {"name": "t"}}], model="m",
        )
    assert calls[0] == {"id": "c1", "name": "record_facts", "arguments": {"facts": []}}
    assert calls[1]["arguments"] == {"_raw": "{broken"}  # не губимо, а позначаємо


# ── фаза 0: квантизація й калібрування за моделлю ─────────────────────────────
@pytest.mark.parametrize("model_id,quant", [
    ("medgemma-2-E4B-it-Q4_K_M.gguf", "Q4_K_M"),
    ("ggml-org/medgemma-2-26B-A4B-it-GGUF/medgemma-2-26B-A4B-it-Q8_0.gguf", "Q8_0"),
    ("medgemma-2-E4B-it-UD-Q4_K_XL", "UD-Q4_K_XL"),
    ("nativ-community/medgemma-2-E4B-it-4bit", "4bit"),
    ("medgemma-2-e4b-it", None),
])
def test_quant_of(model_id, quant):
    assert llm_client.quant_of(model_id) == quant


def test_agent_id_carries_quant_once():
    assert agent("medgemma2", "medgemma-2-e4b-it", "Q4_K_M") == "medgemma2@medgemma-2-e4b-it#Q4_K_M"
    assert agent("m", "x-Q4_K_M", "Q4_K_M") == "m@x-Q4_K_M"   # уже видно в id
    assert agent("m", None, "Q4_K_M") == "m"


def _calib(entries: dict):
    return lambda: {"extractors": entries}


def test_calibration_is_tied_to_model_and_prompt(monkeypatch):
    """Заміна моделі, квантизації або промпту скасовує записане число."""
    monkeypatch.setattr(calibration, "_data", _calib({
        "medgemma2@e4b#Q4_K_M": {"wilson_low": 0.81, "prompt_id": "p1"},
    }))
    assert calibration.confidence_for("medgemma2@e4b#Q4_K_M", "p1") == 0.81
    assert calibration.confidence_for("medgemma2@e4b#Q4_K_M", "p2") is None   # інший промпт
    assert calibration.confidence_for("medgemma2@e4b#Q8_0", "p1") is None     # інша квантизація
    assert calibration.confidence_for("medgemma2@e4b#Q4_K_M") is None         # без промпту


def test_stub_calibration_still_applies():
    assert calibration.confidence_for("StubExtractor") is not None


# ── фаза 2: перевірка цитат ───────────────────────────────────────────────────
_TEXT = (
    "Призначено: метформин 850 мг тричі на добу.\n"
    "Креатинин .......... 135 мкмоль/л (2024-03-01)\n"
    "Калій не визначався. Норма креатиніну 44-106."
)


def _doc(text: str = _TEXT) -> Document:
    return Document(id="d1", kind="note", text=text, received_at=datetime(2024, 3, 5))


def _claims() -> list[dict]:
    return [
        {"kind": "medication", "name": "Метформін", "value": "850", "unit": "мг",
         "evidence": "метформін 850 мг тричі на добу"},
        {"kind": "lab", "name": "Креатинін", "value": "135", "unit": "мкмоль/л",
         "date": "2024-03-01", "evidence": "Креатинін .......... 135 мкмоль/л"},
        # вигадано: такого рядка в документі немає
        {"kind": "lab", "name": "Калій", "value": "5.1", "unit": "mmol/L",
         "evidence": "Калій 5.1 mmol/L"},
        # число не з цитати
        {"kind": "lab", "name": "Креатинін", "value": "140", "unit": "",
         "evidence": "Креатинин .......... 135"},
        # кінець діапазону норми — не значення, хоч цитата й дослівна
        {"kind": "lab", "name": "Креатинін", "value": "106", "unit": "µmol/L",
         "evidence": "Норма креатиніну 44-106"},
    ]


def test_locate_folds_homoglyphs_and_whitespace():
    span = mg2.locate("Креатинін   ..........\n135", _TEXT)
    assert span is not None
    assert _TEXT[span[0]:span[1]].startswith("Креатинин")


def test_to_resources_accepts_only_verified_claims():
    obs, meds, conds, rejected = mg2.to_resources(
        _claims(), _doc(), "p", extracted_by="medgemma2@t", prompt_id="pid",
    )
    reasons = sorted(r["reason"] for r in rejected)
    assert reasons == ["evidence_not_in_source", "value_not_in_evidence",
                       "value_not_in_evidence"]   # 106 — кінець діапазону норми

    creat = [o for o in obs if o.valueQuantity.value == 135.0][0]
    assert loinc_of(creat) == "2160-0"
    assert creat.valueQuantity.unit == "мкмоль/л"
    assert creat.provenance.date_stated is True
    assert creat.effectiveDateTime.date() == date(2024, 3, 1)
    s, e = creat.provenance.source_span
    assert "135" in _TEXT[s:e]

    assert not [o for o in obs if o.valueQuantity.value == 106.0]

    (met,) = meds
    assert rxnorm_of(met) == "6809"
    assert met.dose_mg_per_day == 2550.0   # 850 × «тричі», розбір кодом, не моделлю
    assert met.provenance.source_span is not None


def test_every_accepted_resource_has_span_into_original():
    obs, meds, conds, _ = mg2.to_resources(
        _claims(), _doc(), "p", extracted_by="medgemma2@t", prompt_id="pid",
    )
    for r in (*obs, *meds, *conds):
        assert r.provenance.source_span is not None
        assert r.provenance.source_doc_id == "d1"


def test_undated_claim_falls_back_honestly():
    obs, *_ = mg2.to_resources(
        [{"kind": "lab", "name": "Калій", "value": "4.4", "unit": "mmol/L",
          "date": "2023-01-01", "evidence": "Калій 4.4 mmol/L"}],
        _doc("Калій 4.4 mmol/L."), "p", extracted_by="t", prompt_id=None,
    )
    # дати 2023-01-01 у документі немає → не вигадуємо її
    assert obs[0].provenance.date_stated is False
    assert obs[0].effectiveDateTime == datetime(2024, 3, 5)


def test_dictionary_gap_does_not_lower_confidence(monkeypatch):
    """«Невідомін» чесно процитовано — межа словника, не галюцинація."""
    monkeypatch.setattr(llm_client, "chat_with_tools", _scripted([
        {"kind": "lab", "name": "Калій", "value": "4.4", "unit": "mmol/L",
         "evidence": "Калій 4.4 mmol/L"},
        {"kind": "medication", "name": "Невідомін", "value": "5", "unit": "мг",
         "evidence": "Невідомін 5 мг"},
    ]))
    res = MedGemma2Extractor(model="m", resolve_quant=False).extract(
        _doc("Калій 4.4 mmol/L. Невідомін 5 мг на добу."), "p")
    assert res.rejected_claims[0]["reason"] == "uncoded_medication"
    assert res.mean_confidence == UNVERIFIED_CONFIDENCE


def test_uncoded_medication_is_rejected_not_invented():
    _, meds, _, rejected = mg2.to_resources(
        [{"kind": "medication", "name": "Невідомін", "value": "5", "unit": "мг",
          "evidence": "Невідомін 5 мг"}],
        _doc("Невідомін 5 мг на добу."), "p", extracted_by="t", prompt_id=None,
    )
    assert meds == [] and rejected[0]["reason"] == "uncoded_medication"


def test_claims_from_json_content_when_no_tool_call():
    content = '```json\n{"facts": [{"kind": "lab", "name": "K", "value": "1", "evidence": "K 1"}]}\n```'
    assert mg2._claims_from_content(content)[0]["name"] == "K"


# ── екстрактор і картка ───────────────────────────────────────────────────────
def _scripted(claims: list[dict]):
    def fake(messages, tools, **kw):
        assert tools[0]["function"]["name"] == "record_facts"
        assert messages[0]["role"] == "system"
        return "", [{"id": "c", "name": "record_facts", "arguments": {"facts": claims}}]
    return fake


def test_extractor_confidence_is_attenuated_by_rejections(monkeypatch):
    monkeypatch.setattr(llm_client, "chat_with_tools", _scripted(_claims()))
    ex = MedGemma2Extractor(model="medgemma-2-e4b-it", resolve_quant=False)
    res = ex.extract(_doc(), "p")
    # не відкалібровано → «не перевірено» × 2/5 прийнятих
    assert res.mean_confidence == pytest.approx(round(UNVERIFIED_CONFIDENCE * 2 / 5, 3))
    assert len(res.rejected_claims) == 3
    assert res.observations[0].provenance.extracted_by == "medgemma2@medgemma-2-e4b-it"
    assert res.observations[0].provenance.prompt_id == mg2.prompt_id()
    # free-text іпостась — оригінал, а не текст моделі
    assert res.document_reference.provenance.prompt_id is None


def test_extractor_uses_calibration_of_its_own_model(monkeypatch):
    monkeypatch.setattr(llm_client, "chat_with_tools", _scripted(_claims()[:2]))
    monkeypatch.setattr(calibration, "_data", _calib({
        "medgemma2@m#Q4_K_M": {"wilson_low": 0.9, "prompt_id": mg2.prompt_id()},
    }))
    monkeypatch.setattr(llm_client, "model_quant", lambda url, model: "Q4_K_M")
    res = MedGemma2Extractor(model="m").extract(_doc(), "p")
    assert res.mean_confidence == 0.9


def test_empty_extraction_is_zero_confidence(monkeypatch):
    monkeypatch.setattr(llm_client, "chat_with_tools", _scripted([]))
    res = MedGemma2Extractor(model="m", resolve_quant=False).extract(_doc(), "p")
    assert res.mean_confidence == 0.0 and res.is_empty()


def _patient() -> Patient:
    return Patient(id="p", gender="female", birthDate=date(1950, 1, 1))


# ── фаза 3: друга спроба іншою моделлю ────────────────────────────────────────
def test_fallback_model_replaces_worse_attempt_and_is_audited(monkeypatch):
    """E4B процитувала неіснуюче → низька впевненість → друга спроба 26B; у журналі
    видно, ЯКА модель дала прийнятий результат (а не просто ім'я класу)."""
    def fake(messages, tools, *, model, **kw):
        claims = _claims() if model == "e4b" else _claims()[:2]
        return "", [{"id": "c", "name": "record_facts", "arguments": {"facts": claims}}]

    monkeypatch.setattr(llm_client, "chat_with_tools", fake)
    card = LiveMedCard(
        _patient(),
        MedGemma2Extractor(model="e4b", resolve_quant=False),
        fallback_extractor=MedGemma2Extractor(model="26b", resolve_quant=False),
    )
    card.ingest(_doc())
    (entry,) = card.audit_log()
    assert entry["attempts"] == 2
    assert entry["extractor"] == "medgemma2@26b"


def test_card_rejects_nothing_silently(monkeypatch):
    """Провенанс-інваріант картки виконується і для MedGemma 2."""
    monkeypatch.setattr(llm_client, "chat_with_tools", _scripted(_claims()))
    card = LiveMedCard(_patient(), MedGemma2Extractor(model="m", resolve_quant=False))
    report = card.ingest(_doc())
    assert report.extraction.rejected_claims
    assert all(o.provenance.source_span for o in card.observations)


def test_stub_path_unchanged_by_frequency_refactor():
    res = StubExtractor().extract(_doc("Метформін 850 мг тричі на добу."), "p")
    assert res.medications[0].dose_mg_per_day == 2550.0


# ── API: вибір екстрактора й другої спроби ────────────────────────────────────
def test_api_builds_medgemma2_and_fallback(monkeypatch):
    from livemedcard import api

    monkeypatch.setattr(api, "EXTRACTOR", "medgemma2")
    monkeypatch.setattr(api, "FALLBACK_EXTRACTOR", "medgemma2")
    card = api._new_card()
    assert isinstance(card.extractor, MedGemma2Extractor)
    assert isinstance(card.fallback_extractor, MedGemma2Extractor)
    assert card.fallback_extractor._model == api.FALLBACK_MODEL


def test_ask_uses_agent_only_when_enabled(monkeypatch):
    """Пілот вимкнено за замовчуванням; увімкнений — відповідає агент по копії картки."""
    from fastapi.testclient import TestClient

    from livemedcard import api, qa_agent

    client = TestClient(api.app)
    client.post("/ingest/samples?lang=uk")
    plain = client.post("/ask", json={"question": "Що з нирками?"}).json()
    assert "generated" not in plain

    seen = {}

    def fake_answer(card, question):
        seen["docs"] = card.document_count
        return qa_agent.AgentAnswer(text="t", generated=True)

    monkeypatch.setattr(qa_agent, "enabled", lambda: True)
    monkeypatch.setattr(qa_agent, "answer_question", fake_answer)
    agentic = client.post("/ask", json={"question": "Що з нирками?"}).json()
    assert agentic["generated"] is True
    assert seen["docs"] > 0   # агент бачив ту саму картку (копію)


def test_single_char_unit_is_kept():
    """«%» — одиниця з одного символу; раніше губилась через мінімальну довжину цитати."""
    obs, *_ = mg2.to_resources(
        [{"kind": "lab", "name": "глікований гемоглобін", "value": "7.9", "unit": "%",
          "evidence": "глікований гемоглобін 7.9 %"}],
        _doc("Гемоглобін 118 g/L, глікований гемоглобін 7.9 %."), "p",
        extracted_by="t", prompt_id=None,
    )
    assert obs[0].valueQuantity.unit == "%"
    assert loinc_of(obs[0]) == "4548-4"   # довший термін, не «гемоглобін»


def test_one_char_evidence_is_not_a_quote():
    assert mg2.locate("5", "Калій 5.1") is None


def test_unit_not_in_quote_is_dropped_not_invented():
    obs, *_ = mg2.to_resources(
        [{"kind": "lab", "name": "Калій", "value": "5.1", "unit": "mmol/L",
          "evidence": "Калій 5.1"}],
        _doc("Калій 5.1, креатинін 140."), "p", extracted_by="t", prompt_id=None,
    )
    assert obs[0].valueQuantity.unit is None   # L2a чесно скаже «межі не перевірено»


@pytest.mark.parametrize("value,evidence", [
    ("106", "норма 44-106"), ("44", "норма 44–106 µmol/L"), ("28", "2024-01-28"),
])
def test_range_ends_and_dates_are_not_values(value, evidence):
    assert mg2.value_in(value, evidence) is None


def test_value_does_not_match_inside_decimal():
    assert mg2.value_in("5", "Калій 5.2") is None
    assert mg2.value_in("5,2", "Калій 5.2").raw == "5.2"


def test_locate_survives_multichar_lowercase():
    text = "İ Креатинін 135"
    s, e = mg2.locate("креатинін 135", text)
    assert text[s:e] == "Креатинін 135"


# ── знахідки незалежного ревʼю (Gemini 4): кожна — регресійний тест ──────────
def _one(claim: dict, text: str):
    return mg2.to_resources([claim], _doc(text), "p", extracted_by="t", prompt_id=None)


def test_name_must_be_in_the_quote_not_just_in_the_claim():
    """Цитата «Глюкоза 5.6» з назвою «Калій» записала б калій 5.6 і хибний сигнал."""
    obs, _, _, rej = _one({"kind": "lab", "name": "Калій", "value": "5.6", "unit": "ммоль/л",
                           "evidence": "Глюкоза 5.6 ммоль/л"}, "Глюкоза 5.6 ммоль/л. Огляд.")
    assert obs == [] and rej[0]["reason"] == "name_not_in_evidence"
    _, meds, _, rej = _one({"kind": "medication", "name": "Варфарин", "value": "",
                            "evidence": "Призначено огляд"}, "Призначено огляд.")
    assert meds == [] and rej[0]["reason"] == "name_not_in_evidence"


def test_truncated_quote_cannot_hide_the_rest_of_the_number():
    """«Калій 5» з «Калій 5.6» — гіперкаліємія стала б нормою."""
    obs, *_ = _one({"kind": "lab", "name": "Калій", "value": "5", "evidence": "Калій 5"},
                   "Калій 5.6 ммоль/л.")
    assert obs == []


def test_value_must_belong_to_its_own_analyte_in_multifact_quote():
    obs, *_ = _one({"kind": "lab", "name": "калій", "value": "141",
                    "evidence": "креатинін 141 µmol/L, калій 5.3 mmol/L"},
                   "креатинін 141 µmol/L, калій 5.3 mmol/L.")
    assert obs == []


@pytest.mark.parametrize("value,text", [
    ("320", "Вітамін B12 - 320 пг/мл"),
    ("135", "2024-03-01 — 135 мкмоль/л"),
    ("142", "14.05.2024 - 142 мкмоль/л"),
    ("-3.2", "BE -3.2 mmol/L"),
])
def test_values_after_dashes_are_not_mistaken_for_ranges(value, text):
    assert mg2.value_in(value, text) is not None


@pytest.mark.parametrize("value,text", [
    ("1", "HbA1c 7.9%"), ("2", "SpO2 98%"), ("15", "2024-03-15T10:00"),
    ("15.03", "Креатинін від 15.03.2024р."), ("3.2", "BE -3.2 mmol/L"),
])
def test_values_inside_words_dates_or_with_lost_sign_are_rejected(value, text):
    assert mg2.value_in(value, text) is None


@pytest.mark.parametrize("unit,text", [
    ("g/L", "Bilirubin 18 mg/L"), ("г/л", "Феритин 45 нг/л"), ("g", "Hemoglobin 118"),
])
def test_unit_must_be_a_whole_token_right_after_the_number(unit, text):
    num = mg2.numbers_in(text)[-1]
    assert mg2.unit_after(text, num.end, unit) is None


def test_table_unit_after_pipe_is_found():
    text = "| Креатинін | 142 | мкмоль/л | 53-97 |"
    num = mg2.numbers_in(text)[0]
    assert mg2.unit_after(text, num.end, "мкмоль/л") == "мкмоль/л"


def test_frequency_after_the_quote_counts():
    """Модель законно цитує «Метформін 850 мг» без «тричі» — доза не має втратити ×3."""
    _, meds, _, _ = _one({"kind": "medication", "name": "Метформін", "value": "850",
                          "unit": "мг", "evidence": "Метформін 850 мг"},
                         "Метформін 850 мг тричі на добу.")
    assert meds[0].dose_mg_per_day == 2550.0


@pytest.mark.parametrize("text,dose", [
    ("Ibuprofen 400 mg max 1200 mg", 400.0),
    ("Варфарин 5 мг (МНО в межах 2-3)", 5.0),
    ("Метформін 500 мг у таблетках 30 шт", 500.0),
])
def test_multiplier_sign_inside_words_is_not_a_frequency(text, dose):
    """«max», «межах», «таблетках» закінчуються на x/х — це не кратність."""
    res = StubExtractor().extract(_doc(text), "p")
    assert res.medications[0].dose_mg_per_day == dose


@pytest.mark.parametrize("text", [
    "Warfarin was stopped. Started amiodarone 200 mg daily.",
    "Аспірин відмінено. Продовжує метформін 500 мг двічі на день.",
])
def test_discontinued_drug_is_not_an_active_medication(text):
    stopped = "Warfarin" if "Warfarin" in text else "Аспірин"
    _, meds, _, rej = _one({"kind": "medication", "name": stopped, "value": "",
                            "evidence": text.split(".")[0]}, text)
    assert meds == [] and rej[0]["reason"] == "discontinued"


def test_inflected_term_is_accepted():
    obs, *_ = _one({"kind": "lab", "name": "Креатинін", "value": "135",
                    "evidence": "рівень креатиніну 135 мкмоль/л"},
                   "Сьогодні рівень креатиніну 135 мкмоль/л.")
    assert obs and obs[0].valueQuantity.value == 135.0


def test_unclosed_reasoning_is_dropped_before_stage1_sees_it():
    """Урвані міркування Gemma 4 не мають стати фактами Stage 1."""
    raw = '<|channel>thought\nчернетка {"LABS": "Калій: 9.9"}\nдумаю'
    sent: list = []

    def opener(req, timeout=None):
        sent.append(1)
        resp = MagicMock()
        resp.read.return_value = json.dumps(
            {"choices": [{"message": {"content": raw}}]}).encode()
        resp.__enter__.return_value = resp
        return resp

    from livemedcard.layers import l2b_stage1

    with patch("urllib.request.urlopen", side_effect=opener):
        with pytest.raises((ValueError, llm_client.LLMError)):
            l2b_stage1.summarize("Калій 4.4 ммоль/л.", model="m")


def test_identity_follows_the_server_not_a_cache(monkeypatch):
    """Сервер ще стартує → без квантизації; піднявся → Q4_K_M; перезапущений з
    іншими вагами під тим самим псевдонімом → Q8_0. Кешу немає ні в
    `model_quant`, ні в екстракторі (знахідки ревʼю Gemini і Copilot)."""
    answers = iter([OSError("starting"), OSError("starting"), "Q4_K_M", "Q8_0"])

    def server(req, timeout=None):
        a = next(answers)
        if isinstance(a, Exception):
            raise a
        resp = MagicMock()
        resp.read.return_value = json.dumps({"quantization": a}).encode()
        resp.__enter__.return_value = resp
        return resp

    with patch("urllib.request.urlopen", side_effect=server):
        ex = MedGemma2Extractor(url="http://h:1/v1", model="m-x")
        assert ex.agent_id == "medgemma2@m-x"
        assert ex.agent_id == "medgemma2@m-x#Q4_K_M"
        assert ex.agent_id == "medgemma2@m-x#Q8_0"


def test_import_keeps_fallback(monkeypatch):
    """Після /import друга спроба не має мовчки зникати."""
    from fastapi.testclient import TestClient

    from livemedcard import api

    built: list = []
    real = api.from_bundle

    def spy(bundle, extractor):
        card = real(bundle, extractor)
        built.append(card)
        return card

    monkeypatch.setattr(api, "FALLBACK_EXTRACTOR", "medgemma2")
    monkeypatch.setattr(api, "from_bundle", spy)
    client = TestClient(api.app)
    bundle = client.get("/export").json()
    assert client.post("/import", json=bundle).status_code == 200
    assert isinstance(built[0].fallback_extractor, MedGemma2Extractor)


@pytest.mark.parametrize("text,dose", [
    ("Метформін по 1 таблетці 1000 мг двічі на добу.", 2000.0),
    ("Metformin 1 tablet of 1000 mg twice a day.", 2000.0),
])
def test_dose_is_the_mg_number_not_the_tablet_count(text, dose):
    name = text.split()[0]
    _, meds, _, rej = _one({"kind": "medication", "name": name, "value": "1000",
                            "unit": "мг" if "мг" in text else "mg", "evidence": text}, text)
    assert not rej and meds[0].dose_mg_per_day == dose


# ── знахідки ревʼю Copilot (PR #79) ──────────────────────────────────────────
@pytest.mark.parametrize("text,dose", [
    ("Метформін 1000 мг×3 на добу.", 3000.0),
    ("Метформін 1000 мг × 3 на добу.", 3000.0),
    ("Metformin 1000 mg x3 daily.", 3000.0),
    ("Ibuprofen 400 mg max 1200 mg", 400.0),
])
def test_multiplication_sign_right_after_the_unit(text, dose):
    """«мг×3» — кратність, хоч «×» і впритул до літери; «max» — ні."""
    assert StubExtractor().extract(_doc(text), "p").medications[0].dose_mg_per_day == dose


def test_negated_measurement_cannot_borrow_the_next_value():
    """«Potassium not measured. Glucose 4.4» — 4.4 належить глюкозі."""
    obs, _, _, rej = _one({"kind": "lab", "name": "Potassium", "value": "4.4",
                           "unit": "mmol/L", "evidence": "Potassium not measured."},
                          "Potassium not measured. Glucose 4.4 mmol/L.")
    assert obs == [] and rej[0]["reason"] == "negated"
    assert "negated" in mg2.VERIFICATION_FAILURES


def test_value_lookup_stops_at_the_clause_of_the_term():
    obs, _, _, rej = _one({"kind": "lab", "name": "Калій", "value": "4.4", "evidence": "Калій"},
                          "Калій; глюкоза 4.4 ммоль/л.")
    assert obs == [] and rej[0]["reason"] == "value_not_in_evidence"


@pytest.mark.parametrize("text,value", [
    ("Креатинін .......... 96 µmol/L", 96.0),   # крапки-заповнювачі — не межа
    ("Калій 5.6 ммоль/л", 5.6),                # десяткова крапка — не межа
    ("Калій 5,6 ммоль/л", 5.6),                # десяткова кома — не межа
])
def test_clause_boundary_does_not_cut_values_off(text, value):
    name = text.split()[0]
    obs, *_ = _one({"kind": "lab", "name": name, "value": str(value), "evidence": text}, text)
    assert obs and obs[0].valueQuantity.value == value


def test_unhandled_medication_routes_document_as_medication(monkeypatch):
    """Лаб + препарат поза словником: L1 препарат не бачив, тож поріг — для ліків,
    а не 0.80 для вимірювань (інакше документ пройшов би без людини)."""
    from livemedcard import economics

    monkeypatch.setattr(llm_client, "chat_with_tools", _scripted([
        {"kind": "lab", "name": "Калій", "value": "4.4", "unit": "mmol/L",
         "evidence": "Калій 4.4 mmol/L"},
        {"kind": "medication", "name": "Невідомін", "value": "5", "unit": "мг",
         "evidence": "Невідомін 5 мг"},
    ]))
    monkeypatch.setattr(calibration, "_data", _calib({
        "medgemma2@m": {"wilson_low": 0.867, "prompt_id": mg2.prompt_id()}}))
    card = LiveMedCard(_patient(), MedGemma2Extractor(model="m", resolve_quant=False))
    report = card.ingest(_doc("Калій 4.4 mmol/L. Невідомін 5 мг на добу."))
    assert report.extraction.mentions_medication()
    assert report.extraction.mean_confidence > economics.escalation_threshold("measurement")
    assert report.decision.escalate is True
    assert card.audit_log()[0]["hazard"] == "medication"


def test_model_less_identity_never_gets_calibration(monkeypatch):
    from livemedcard.layers.l2b_extractor import llm_confidence

    monkeypatch.setattr(calibration, "_data", _calib({"two_stage": {"wilson_low": 0.99}}))
    assert llm_confidence("two_stage", None, True) == UNVERIFIED_CONFIDENCE


def test_two_stage_identity_is_the_model_that_actually_ran(monkeypatch):
    """Модель не задано → її називає сервер, і саме нею викликаємо Stage 1."""
    from livemedcard.layers import l2b_extractor as x
    from livemedcard.layers import l2b_stage1

    monkeypatch.setattr(llm_client, "resolve_model", lambda url: "served-model")
    monkeypatch.setattr(llm_client, "model_quant", lambda url, m: "Q5_K_M")
    seen = {}

    def summarize(text, *, model=None, base_url=None):
        seen["model"] = model
        return "## LABS\nКалій: 4.4 mmol/L"

    monkeypatch.setattr(l2b_stage1, "summarize", summarize)
    ex = x.TwoStageExtractor(url="http://h:1/v1")
    res = ex.extract(_doc("Калій 4.4 mmol/L"), "p")
    assert seen["model"] == "served-model"
    assert res.observations[0].provenance.extracted_by == "two_stage@served-model#Q5_K_M"


def test_lora_identity_includes_both_stages(monkeypatch):
    from livemedcard.layers import l2b_extractor as x

    monkeypatch.setattr(llm_client, "resolve_model", lambda url: None)
    monkeypatch.setattr(llm_client, "model_quant", lambda url, m: "Q5_K_M")
    a = x.LoraStage2Extractor(stage1_model="s1-a", stage2_model="lora").agent_id
    b = x.LoraStage2Extractor(stage1_model="s1-b", stage2_model="lora").agent_id
    assert a != b and "s1-a" in a and "lora" in a


def test_nuextract_identity_includes_quant(monkeypatch):
    from livemedcard.layers import l2b_extractor as x

    monkeypatch.setattr(llm_client, "model_quant", lambda url, m: "Q4_K_M")
    assert x.NuExtractExtractor(model="NuExtract3").agent_id == "nuextract@NuExtract3#Q4_K_M"


def test_bench_refuses_tuning_corpus_and_unknown_model_calibration():
    from bench.run_extraction_bench import check_calibration_write

    with pytest.raises(SystemExit):
        check_calibration_write("medgemma2", "medgemma2@m#Q4", {"version": "1.0.0"})
    with pytest.raises(SystemExit):
        check_calibration_write("two_stage", "two_stage", {"version": "holdout-1.0"})
    check_calibration_write("medgemma2", "medgemma2@m#Q4", {"version": "holdout-1.0"})
    check_calibration_write("stub", "StubExtractor", {"version": "1.0.0"})


@pytest.mark.parametrize("kind", ["stub", "two_stage_lora"])
def test_bench_rejects_flags_it_cannot_honour(kind):
    from bench.run_extraction_bench import make_extractor

    with pytest.raises(SystemExit):
        make_extractor(kind, model="m", url="http://h:1/v1")
