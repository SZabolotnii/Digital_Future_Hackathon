"""Бенчмарк агентного Q&A (пілот фази 4): чи доходить до користувача лише перевірене.

Потребує ЖИВОГО OpenAI-сумісного сервера з моделлю, що вміє tool calling
(MedGemma 2). Без сервера кожне питання піде в fallback — бенчмарк це покаже, а не
приховає (`fallback_rate` = 1.0).

    uv run python bench/run_qa_agent_bench.py \
        --url http://127.0.0.1:1234/v1 --model medgemma-2-e4b-it

Метрики (кожне питання ставиться над демо-карткою відповідної мови):

* `unsupported_claims_shown` — показані твердження, що НЕ проходять незалежну
  повторну перевірку проти всієї картки (`qa_agent.reverify`). За побудовою 0:
  ненульове значення означає баг верифікатора, а не «погану модель»;
* `dropped_rate` — частка тверджень моделі, відкинутих верифікатором. Це проксі
  галюцинацій ДО фільтра: те, що модель написала б без перевірки;
* `fallback_rate` — частка питань, де відповідь дав детермінований QA;
* `answer_hit_rate` — частка питань, де відповідь (чи то модельна, чи fallback)
  містить усі очікувані значення. Це якість відповіді, а не безпека.

Результат пишеться в `bench/qa_agent_results.json`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from livemedcard import qa_agent
from livemedcard.dto import Document
from livemedcard.fhir import Patient
from livemedcard.pipeline import LiveMedCard
from livemedcard.reference import load_sample_docs

GOLD = Path(__file__).with_name("qa_agent_gold.json")
OUT = Path(__file__).with_name("qa_agent_results.json")


def build_card(lang: str) -> LiveMedCard:
    card = LiveMedCard(Patient(id="bench-patient", gender="female"))
    card.ingest_all([Document(**d) for d in load_sample_docs(lang)])
    return card


def _norm(text: str) -> str:
    return text.lower().replace(",", ".")


def hits(text: str, expect: list[str]) -> bool:
    t = _norm(text)
    return all(_norm(e) in t for e in expect)


def run(cases: list[dict], *, url: str | None = None, model: str | None = None,
        max_rounds: int = qa_agent.MAX_ROUNDS) -> dict:
    """Прогнати питання; `qa_agent.answer_question` викликає `llm_client` як є."""
    cards: dict[str, LiveMedCard] = {}
    rows = []
    for case in cases:
        card = cards.setdefault(case["lang"], build_card(case["lang"]))
        started = perf_counter()
        res = qa_agent.answer_question(
            card, case["question"], model=model, base_url=url, max_rounds=max_rounds)
        latency = round(perf_counter() - started, 2)
        bad = qa_agent.reverify(card, res.claims, case["lang"])
        rows.append({
            "id": case["id"], "question": case["question"],
            "kept_claims": [c.model_dump() for c in res.claims],
            "dropped_claims": [d.model_dump() for d in res.dropped_claims],
            "fallback": res.fallback, "fallback_reason": res.fallback_reason,
            "answer": res.text, "expect": case["expect"],
            "answer_hit": hits(res.text, case["expect"]),
            "unsupported_shown": len(bad),
            "rounds": res.rounds, "tool_calls": res.tool_calls,
            "latency_s": latency,
        })
    kept = sum(len(r["kept_claims"]) for r in rows)
    dropped = sum(len(r["dropped_claims"]) for r in rows)
    n = len(rows)
    return {
        "agent": qa_agent.agent_id("qa_agent", model),
        "prompt_id": qa_agent.prompt_id(),
        "summary": {
            "n_questions": n,
            "unsupported_claims_shown": sum(r["unsupported_shown"] for r in rows),
            "dropped_rate": round(dropped / (kept + dropped), 3) if kept + dropped else None,
            "fallback_rate": round(sum(r["fallback"] for r in rows) / n, 3) if n else None,
            "answer_hit_rate": round(sum(r["answer_hit"] for r in rows) / n, 3) if n else None,
            "claims_kept": kept, "claims_dropped": dropped,
            "mean_latency_s": round(sum(r["latency_s"] for r in rows) / n, 2) if n else None,
        },
        "questions": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default=None, help="OpenAI-сумісний endpoint (типово LMC_QA_AGENT_URL)")
    ap.add_argument("--model", default=None, help="модель (типово LMC_QA_AGENT_MODEL)")
    ap.add_argument("--max-rounds", type=int, default=qa_agent.MAX_ROUNDS)
    ap.add_argument("--gold", type=Path, default=GOLD)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    cases = json.loads(args.gold.read_text(encoding="utf-8"))["cases"]
    result = run(cases, url=args.url, model=args.model, max_rounds=args.max_rounds)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in result["questions"]:
        mark = "FALLBACK" if r["fallback"] else "agent"
        print(f"{r['id']:20} {mark:8} kept={len(r['kept_claims'])} "
              f"dropped={len(r['dropped_claims'])} hit={r['answer_hit']} {r['latency_s']}s")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
