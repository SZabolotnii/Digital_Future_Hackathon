"""Тести агентного Q&A (пілот): інструменти, перевірка тверджень, fallback.

Реального сервера немає: `llm_client.chat_with_tools` підміняється скриптом, що
віддає виклики інструментів по черзі. Перевіряється саме те, заради чого пілот
існує, — твердження без опори в даних до користувача не доходять.
"""
from __future__ import annotations

import ast
import json
import pathlib

import pytest

from livemedcard import llm_client, qa_agent
from livemedcard.dto import Document
from livemedcard.fhir import Patient
from livemedcard.pipeline import LiveMedCard
from livemedcard.reference import load_sample_docs


def _card(lang: str = "en") -> LiveMedCard:
    card = LiveMedCard(Patient(id="p-1", gender="female"))
    card.ingest_all([Document(**d) for d in load_sample_docs(lang)])
    return card


def _call(name: str, **args) -> dict:
    return {"id": f"c-{name}", "name": name, "arguments": args}


class FakeLLM:
    """Скрипт: список ходів; кожен — `(content, calls)` або виняток."""

    def __init__(self, turns: list) -> None:
        self.turns = list(turns)
        self.requests: list[dict] = []

    def __call__(self, messages, tools, **kwargs):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools, **kwargs})
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


@pytest.fixture
def fake(monkeypatch):
    def install(turns: list) -> FakeLLM:
        llm = FakeLLM(turns)
        monkeypatch.setattr(llm_client, "chat_with_tools", llm)
        return llm

    return install


def _latest_creatinine(card: LiveMedCard):
    return card.factstore.series("2160-0")[-1]


def _ans(*claims: dict) -> tuple[str, list[dict]]:
    return "", [_call("answer", claims=list(claims))]


# ── happy path ────────────────────────────────────────────────────────────────
def test_happy_path_keeps_verified_claim(fake):
    card = _card()
    fact = _latest_creatinine(card)
    llm = fake([
        ("", [_call("search_facts", query="creatinine")]),
        _ans({"text": "The latest creatinine is 135 µmol/L (2024-10-15).",
              "refs": [f"fact:{fact.obs_id}"]}),
    ])
    res = qa_agent.answer_question(card, "What is the latest creatinine?")
    assert res.generated and not res.fallback
    assert res.text == "The latest creatinine is 135 µmol/L (2024-10-15)."
    assert res.sources == [fact.source_doc_id]
    assert res.dropped_claims == [] and len(res.claims) == 1
    assert res.rounds == 2 and res.tool_calls == 2
    assert res.prompt_id == qa_agent.prompt_id() and res.agent.startswith("qa_agent")
    # Результат інструмента повернувся моделі як role=tool разом із ref.
    tool_msgs = [m for m in llm.requests[1]["messages"] if m["role"] == "tool"]
    assert f"fact:{fact.obs_id}" in tool_msgs[0]["content"]
    # Останній раунд примушує `answer`, попередні — auto.
    assert llm.requests[0]["tool_choice"] == "auto"


def test_system_prompt_uses_question_language(fake):
    llm = fake([_ans()])
    qa_agent.answer_question(_card("uk"), "Який останній креатинін?")
    assert "Ukrainian" in llm.requests[0]["messages"][0]["content"]
    llm = fake([_ans()])
    qa_agent.answer_question(_card(), "What is the latest creatinine?")
    assert "English" in llm.requests[0]["messages"][0]["content"]


def test_signal_medication_and_document_refs(fake):
    card = _card()
    first = card.medications[0]
    meds_ref = f"med:{first.id}"
    passage = qa_agent._Session(card, "en").search_documents("warfarin")["items"][0]
    llm = fake([
        ("", [_call("list_medications"), _call("list_signals"),
              _call("search_documents", query="warfarin")]),
        _ans(
            {"text": "Warfarin 5 mg per day is prescribed.", "refs": [meds_ref]},
            {"text": "Warfarin and aspirin interact: bleeding risk.",
             "refs": ["signal:interaction:11289|1191"]},
            {"text": "The discharge summary says: " + passage["text"][:20],
             "refs": [passage["ref"]]},
        ),
    ])
    res = qa_agent.answer_question(card, "What medications and interactions?")
    assert res.generated and len(res.claims) == 3 and not res.dropped_claims
    assert "doc-2023-05-en" in res.sources and "doc-2024-04-en" in res.sources
    assert llm.requests[1]["messages"][-1]["role"] == "tool"


# ── перевірка тверджень ───────────────────────────────────────────────────────
def test_claim_with_unreturned_ref_is_dropped(fake):
    card = _card()
    fact = _latest_creatinine(card)
    fake([
        ("", [_call("search_facts", query="creatinine")]),
        _ans(
            {"text": "Creatinine is 135 µmol/L.", "refs": [f"fact:{fact.obs_id}"]},
            {"text": "Potassium is 5.1 mmol/L.", "refs": ["fact:obs-never-returned"]},
        ),
    ])
    res = qa_agent.answer_question(card, "creatinine and potassium?")
    assert [c.text for c in res.claims] == ["Creatinine is 135 µmol/L."]
    (bad,) = res.dropped_claims
    assert bad.reason.startswith("unknown_ref") and "obs-never-returned" in bad.reason


def test_ref_known_to_card_but_not_to_this_session_is_dropped(fake):
    """Реальний ref, якого модель не отримувала від інструмента, — теж не опора."""
    card = _card()
    potassium = card.factstore.series("2823-3")[-1]
    fake([_ans({"text": "Potassium is 5.1 mmol/L.", "refs": [f"fact:{potassium.obs_id}"]})])
    res = qa_agent.answer_question(card, "What is potassium?")
    assert res.fallback  # жодного твердження не вижило → детермінована відповідь


def test_ref_returned_in_the_same_turn_as_answer_is_not_trusted(fake):
    card = _card()
    fact = _latest_creatinine(card)
    fake([("", [
        _call("search_facts", query="creatinine"),
        _call("answer", claims=[{"text": "Creatinine 135.", "refs": [f"fact:{fact.obs_id}"]}]),
    ])])
    res = qa_agent.answer_question(card, "What is the creatinine?")
    assert res.fallback and res.dropped_claims[0].reason.startswith("unknown_ref")


def test_claim_with_number_absent_from_cited_payload_is_dropped(fake):
    card = _card()
    fact = _latest_creatinine(card)
    ref = f"fact:{fact.obs_id}"
    fake([
        ("", [_call("search_facts", query="creatinine")]),
        _ans(
            {"text": "Creatinine is 135 µmol/L.", "refs": [ref]},
            {"text": "Creatinine is 140 µmol/L.", "refs": [ref]},  # хибне число
            {"text": "Creatinine rose by 47 overall.", "refs": [ref]},  # обчислення
        ),
    ])
    res = qa_agent.answer_question(card, "creatinine?")
    assert [c.text for c in res.claims] == ["Creatinine is 135 µmol/L."]
    reasons = [d.reason for d in res.dropped_claims]
    assert reasons == ["number_not_in_refs: 140", "number_not_in_refs: 47"]


def test_claim_without_refs_is_dropped_and_comma_decimal_is_normalised(fake):
    card = _card()
    k = card.factstore.series("2823-3")[-1]
    ref = f"fact:{k.obs_id}"
    fake([
        ("", [_call("search_facts", query="potassium")]),
        _ans(
            {"text": "Potassium is 5,1 mmol/L.", "refs": [ref]},  # 5,1 == 5.1
            {"text": "Everything is fine.", "refs": []},
        ),
    ])
    res = qa_agent.answer_question(card, "potassium?")
    assert [c.text for c in res.claims] == ["Potassium is 5,1 mmol/L."]
    assert res.dropped_claims[0].reason == "no_refs"


def test_numbers_inside_ref_ids_are_ignored_and_ids_never_confirm_numbers():
    card = _card()
    sess = qa_agent._Session(card, "en")
    ref = sess.search_facts("creatinine")["items"][-1]["ref"]
    registry, allowed = sess.registry, set(sess.registry)
    # Число з самого ref-а в тексті не вимагає підтвердження…
    kept, dropped = qa_agent.verify_claims(
        [{"text": f"Creatinine 135 [{ref}]", "refs": [ref]}], registry, allowed)
    assert kept and not dropped
    # …а сам id не потрапляє в payload, тож цифри хеша нічого не «підтверджують».
    assert ref.split(":", 1)[1] not in registry[ref].payload


def test_malformed_claims_are_dropped_with_reason():
    kept, dropped = qa_agent.verify_claims(
        [{"text": "", "refs": ["x"]}, "just a string", {"refs": ["x"]}], {}, set())
    assert not kept and len(dropped) == 3 and all("malformed" in d.reason for d in dropped)
    kept, dropped = qa_agent.verify_claims("not a list", {}, set())
    assert not kept and "malformed" in dropped[0].reason


# ── fallback ──────────────────────────────────────────────────────────────────
def test_no_surviving_claims_falls_back_to_deterministic_qa(fake):
    card = _card()
    fake([_ans({"text": "Creatinine is 999.", "refs": []})])
    res = qa_agent.answer_question(card, "What is the latest creatinine?")
    assert res.fallback and not res.generated
    assert res.fallback_reason == "no_verified_claims"
    assert res.claims == [] and len(res.dropped_claims) == 1
    assert "135" in res.text and res.sources  # відповідь детермінованого QA.ask


def test_llm_error_falls_back(fake):
    fake([llm_client.LLMError("сервер недоступний")])
    res = qa_agent.answer_question(_card(), "What is the latest creatinine?")
    assert res.fallback and res.fallback_reason.startswith("llm_error")
    assert "135" in res.text


def test_model_never_answering_falls_back_after_round_limit(fake):
    llm = fake([("thinking…", [])] + [
        ("", [_call("list_signals")]) for _ in range(10)
    ])
    res = qa_agent.answer_question(_card(), "What is the latest creatinine?", max_rounds=3)
    assert res.fallback and res.fallback_reason == "no_answer_within_round_limit"
    assert len(llm.requests) == 3 and res.rounds == 3
    # Текст без інструмента не приймається — модель отримує нагадування.
    assert llm.requests[1]["messages"][-1]["role"] == "user"
    # Останній раунд примушує `answer`: `required` + лише інструмент `answer`
    # (іменований tool_choice LM Studio відхиляє з 400).
    assert llm.requests[-1]["tool_choice"] == "required"
    assert [t["function"]["name"] for t in llm.requests[-1]["tools"]] == ["answer"]
    assert "135" in res.text


def test_unknown_tool_and_bad_arguments_do_not_crash(fake):
    llm = fake([
        ("", [_call("delete_everything"), _call("get_timeline", wrong=1)]),
        _ans(),
    ])
    res = qa_agent.answer_question(_card(), "What is the latest creatinine?")
    tool_msgs = [m["content"] for m in llm.requests[1]["messages"] if m["role"] == "tool"]
    assert "unknown tool" in tool_msgs[0]
    assert res.fallback  # порожня відповідь → детермінований


# ── інструменти ───────────────────────────────────────────────────────────────
def test_tools_return_refs_and_support_both_languages():
    card = _card()
    s = qa_agent._Session(card, "en")
    assert len(s.search_facts("креатинін")["items"]) == 4
    # Найдовший збіг: «glycated hemoglobin» не тягне звичайний гемоглобін.
    hba1c = s.search_facts("glycated hemoglobin")["items"]
    assert {i["loinc"] for i in hba1c} == {"4548-4"}
    assert len(s.search_facts("2160-0")["items"]) == 4
    assert s.search_facts("zzz")["note"] == "no matching facts"
    tl = s.get_timeline("2160-0")["items"]
    assert tl[-1]["ref"] == "range:2160-0" and tl[-1]["reference_high"] == 90
    assert all(i["ref"].startswith("fact:") for i in tl[:-1])
    sigs = s.list_signals()["items"]
    assert any(i["ref"] == "signal:interaction:11289|1191" for i in sigs)
    # Документи: ref із зсувами, що валідні як зріз оригінального тексту.
    hit = s.search_documents("creatinine potassium")["items"][0]
    _, doc_id, span = hit["ref"].split(":")
    start, end = map(int, span.split("-"))
    assert card._document_texts[doc_id][start:end] == hit["text"]
    json.dumps(hit)  # JSON-сумісно для role=tool


def test_signal_sources_resolve_through_series_and_resources():
    card = _card()
    s = qa_agent._Session(card, "en")
    s.list_signals()
    assert "doc-2024-04-en" in s.registry["signal:interaction:11289|1191"].docs
    assert "doc-2024-10-en" in s.registry["signal:range_breach:2160-0:above"].docs


def test_disabled_by_default():
    assert qa_agent.enabled() is False


# ── межа детермінізму ─────────────────────────────────────────────────────────
def test_qa_agent_never_constructs_signals():
    """Інваріант: модуль лише читає сигнали, а не створює (як temporal.py)."""
    assert not hasattr(qa_agent, "Signal")
    tree = ast.parse(pathlib.Path(qa_agent.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    modules: set[str] = set()
    constructed: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            modules.add(node.module or "")
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            modules.update(a.name for a in node.names)
        elif isinstance(node, ast.Call):
            f = node.func
            constructed.add(f.id if isinstance(f, ast.Name) else getattr(f, "attr", ""))
    assert "Signal" not in imported and "Signal" not in constructed
    assert not any(m.endswith("dto") for m in modules)
    assert not any("l1_safety" in m or "l2a" in m for m in modules)
    # Ні dto.Signal(...) через атрибут.
    assert "Signal" not in {
        n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}


# ── бенчмарк ──────────────────────────────────────────────────────────────────
def _load_bench():
    import importlib.util

    path = pathlib.Path(__file__).resolve().parents[1] / "bench" / "run_qa_agent_bench.py"
    spec = importlib.util.spec_from_file_location("run_qa_agent_bench", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bench_core_counts_dropped_and_reverifies_shown(monkeypatch):
    bench = _load_bench()

    def scripted(messages, tools, **kwargs):
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            return "", [_call("list_medications")]
        items = json.loads(tool_msgs[-1]["content"])["items"]
        claims = [{"text": f"{i['medication']} is prescribed.", "refs": [i["ref"]]}
                  for i in items]
        claims.append({"text": "Dose is 999 mg.", "refs": [items[0]["ref"]]})  # галюцинація
        return "", [_call("answer", claims=claims)]

    monkeypatch.setattr(llm_client, "chat_with_tools", scripted)
    gold = json.loads(bench.GOLD.read_text(encoding="utf-8"))["cases"]
    case = next(c for c in gold if c["id"] == "en-meds")
    out = bench.run([case])
    s = out["summary"]
    assert s["unsupported_claims_shown"] == 0
    assert s["claims_kept"] == 3 and s["claims_dropped"] == 1
    assert s["dropped_rate"] == 0.25 and s["fallback_rate"] == 0.0
    assert s["answer_hit_rate"] == 1.0
    assert len(gold) >= 12 and {c["lang"] for c in gold} == {"uk", "en"}


def test_reverify_catches_a_claim_the_card_cannot_support():
    card = _card()
    fact = _latest_creatinine(card)
    good = qa_agent.Claim(text="Creatinine 135.", refs=[f"fact:{fact.obs_id}"])
    bad = qa_agent.Claim(text="Creatinine 140.", refs=[f"fact:{fact.obs_id}"])
    assert qa_agent.reverify(card, [good]) == []
    assert len(qa_agent.reverify(card, [bad])) == 1


# ── знахідки незалежного ревʼю ────────────────────────────────────────────────
def _registry_with_fact():
    from livemedcard.qa_agent import _Session

    class _F:
        keyword, loinc, value, unit = "Creatinine", "2160-0", 135.0, "µmol/L"
        date_stated, source_doc_id, obs_id = True, "d1", "obs-1"

        class ts:
            @staticmethod
            def date():
                import datetime as _d
                return _d.date(2024, 10, 15)

    session = _Session.__new__(_Session)
    session.registry = {}
    session._fact(_F())
    return session.registry


@pytest.mark.parametrize("text", [
    "Creatinine is 2160 µmol/L.",      # цифри LOINC
    "Creatinine is 0 µmol/L.",         # «-0» з LOINC
    "Creatinine is 15 µmol/L.",        # день дати
    "Creatinine is 135 µmol/L (normal range:50-200).",  # проза, схожа на ref
])
def test_codes_dates_and_ref_lookalikes_do_not_confirm_numbers(text):
    from livemedcard.qa_agent import verify_claims

    reg = _registry_with_fact()
    kept, dropped = verify_claims([{"text": text, "refs": ["fact:obs-1"]}], reg, set(reg))
    assert not kept and dropped


@pytest.mark.parametrize("text", [
    "Креатинін 135 мкмоль/л (15.10.2024).",
    "Creatinine 135 µmol/L on 2024-10-15.",
])
def test_true_dates_in_any_format_are_accepted(text):
    from livemedcard.qa_agent import verify_claims

    reg = _registry_with_fact()
    kept, _ = verify_claims([{"text": text, "refs": ["fact:obs-1"]}], reg, set(reg))
    assert kept


def test_wrong_date_is_rejected():
    from livemedcard.qa_agent import verify_claims

    reg = _registry_with_fact()
    kept, dropped = verify_claims(
        [{"text": "Creatinine 135 µmol/L on 2023-01-01.", "refs": ["fact:obs-1"]}], reg, set(reg))
    assert not kept and dropped[0].reason.startswith("date_not_in_refs")


@pytest.mark.parametrize("text", [
    "The latest creatinine value is 135.0 µmol/L recorded on October 15, 2024.",
    "Останній рівень креатиніну 135 мкмоль/л, зафіксований 15 жовтня 2024 року.",
    "Creatinine 135 µmol/L (15 Oct 2024).",
])
def test_dates_written_in_words_are_verified_not_dropped(text):
    """Виміряно на E4B: усі три відкинуті твердження були правдиві, з датою словами."""
    from livemedcard.qa_agent import verify_claims

    reg = _registry_with_fact()
    kept, dropped = verify_claims([{"text": text, "refs": ["fact:obs-1"]}], reg, set(reg))
    assert kept, dropped


def test_wrong_word_date_is_still_rejected():
    from livemedcard.qa_agent import verify_claims

    reg = _registry_with_fact()
    kept, _ = verify_claims(
        [{"text": "Creatinine 135 µmol/L on October 16, 2024.", "refs": ["fact:obs-1"]}],
        reg, set(reg))
    assert not kept


def test_last_round_forces_answer_without_named_tool_choice(monkeypatch):
    """LM Studio відхиляє іменований tool_choice (400): примус — `required` з
    одним інструментом `answer`."""
    from livemedcard import llm_client as lc
    from livemedcard import qa_agent

    seen = []

    def fake(messages, tools, *, tool_choice="auto", **kw):
        seen.append((tool_choice, [t["function"]["name"] for t in tools]))
        return "", [{"id": f"c{len(seen)}", "name": "list_medications", "arguments": {}}]

    monkeypatch.setattr(lc, "chat_with_tools", fake)
    card = _card() if "_card" in globals() else None
    if card is None:
        pytest.skip("немає фікстури картки")
    qa_agent.answer_question(card, "Які ліки?", max_rounds=2)
    assert seen[-1] == ("required", ["answer"])
    assert all(isinstance(tc, str) for tc, _ in seen)
