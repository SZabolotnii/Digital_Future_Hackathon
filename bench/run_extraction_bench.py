"""Вимірювання витягу L2b на gold-корпусі: precision / recall / F1 по полях.

Свідомо НЕ так, як `run_bench.py`, де метрика — входження підрядка. Там це було
доречно (перевіряли транскрипцію), але для витягу таке міряло б не те: хибний
факт не карається взагалі, а `121` знайдеться в тексті й тоді, коли модель
приписала його не тому показнику.

Тут збіг — це кортеж `(LOINC, значення ± допуск, одиниця)`. Одиниця входить у
ключ, бо «глюкоза 122» у mg/dL і в mmol/L — різні твердження, і плутанина між
ними саме та помилка, яку шар L2a потім чесно назве `unit_mismatch`.

Результат — вхід для калібрування (`livemedcard/data/extractor_calibration.json`):
впевненість витягу перестає бути константою з конфігу й починає бути виміряною
величиною. Береться нижня межа Вілсона, а не точковий recall — недооцінювати
себе безпечно, переоцінювати ні.

    uv run python bench/run_extraction_bench.py                  # stub
    uv run python bench/run_extraction_bench.py --write-calibration
    # LLM-шляхи (потрібен живий сервер):
    uv run python bench/run_extraction_bench.py --extractor medgemma2 \
        --model medgemma-2-e4b-it --out bench/extraction_results_medgemma2-e4b.json
    # друга спроба (фаза 3): E4B → 26B MoE, частка знятих ескалацій
    uv run python bench/run_extraction_bench.py --extractor medgemma2 \
        --model medgemma-2-e4b-it --fallback-model medgemma-2-26b-a4b-it

Калібрування пишеться за ідентичністю агента (`medgemma2@<model>#<quant>`) і
відбитком промпту: запис чинний лише для тієї моделі й того промпту, з якими
його знято (`livemedcard/calibration.py`). Записи інших екстракторів у файлі
зберігаються.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from math import sqrt
from pathlib import Path
from time import perf_counter

from livemedcard import economics
from livemedcard.config import DATA_DIR
from livemedcard.dto import Document
from livemedcard.fhir import loinc_of, rxnorm_of
from livemedcard.layers import l3_router
from livemedcard.units import canonical
from livemedcard.layers.l2b_extractor import StubExtractor

GOLD = Path(__file__).with_name("extraction_gold.json")
OUT = Path(__file__).with_name("extraction_results.json")
CALIBRATION = DATA_DIR / "extractor_calibration.json"

VALUE_TOLERANCE = 1e-6


def wilson_lower(hits: int, n: int, z: float = 1.96) -> float:
    """Нижня межа Вілсона для частки — консервативна оцінка recall.

    На малому корпусі точковий recall завищує: 20/20 не означає 1.0, воно
    означає «не менше ніж ~0.84 з 95% упевненістю». Саме це число має йти в
    поріг ескалації, бо помилка в бік недовіри коштує перевірки, а в бік
    довіри — пропущеного факту.
    """
    if n == 0:
        return 0.0
    p = hits / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return max(0.0, (centre - margin) / denom)


def _norm_unit(unit) -> str:
    """Одиниця так, як її бачить шар безпеки (`units.canonical`), а не як рядок.

    «µmol/L» і «μmol/L» (мікро-знак і грецька мю) для L2a — одна одиниця, тож і
    тут не мають бути різними. А «μмоль/л» (мю + кирилиця, як переписує OCR)
    канонічною не стає — і це правильно рахується як промах: межі для такої
    одиниці L2a не перевірить.
    """
    return canonical(unit) or ""


def _fact_key(loinc, value, unit) -> tuple:
    return (loinc, round(float(value), 6), _norm_unit(unit))


def _expected_keys(doc: dict) -> tuple[set, set]:
    facts = {_fact_key(x["loinc"], x["value"], x["unit"]) for x in doc["facts"]}
    meds = {(x["rxnorm"], x["dose_mg_per_day"]) for x in doc["medications"]}
    return facts, meds


def _extracted_keys(result) -> tuple[set, set]:
    facts = set()
    for o in result.observations:
        code = loinc_of(o)
        if code is None or o.valueQuantity is None:
            continue  # некодований факт: правила його не бачать, отже і збігу нема
        facts.add(_fact_key(code, o.valueQuantity.value, o.valueQuantity.unit))
    meds = {(rxnorm_of(m), m.dose_mg_per_day) for m in result.medications}
    meds.discard((None, None))
    return facts, {(rx, dose) for rx, dose in meds if rx is not None}


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision and recall else (0.0 if precision is not None and recall is not None else None)
    )
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 3) if precision is not None else None,
        "recall": round(recall, 3) if recall is not None else None,
        "f1": round(f1, 3) if f1 is not None else None,
    }


def identity(extractor, results: list) -> tuple[str, str | None]:
    """Ключ калібрування: що витягувало і з яким промптом.

    Береться з провенансу фактів (те, що система справді записала), а не з
    аргументів запуску — інакше калібрування могло б описувати не ту модель,
    яку потім побачить `confidence_for`.
    """
    ident = getattr(extractor, "agent_id", None)
    if ident:
        # LLM-екстрактор сам знає, хто він (модель + квантизація, для LoRA — обидві
        # стадії) і з яким промптом його калібрувати; саме цей ключ потім читає
        # `llm_confidence`, тож не вгадуємо його з фактів.
        return ident, getattr(extractor, "calibration_prompt_id", None)
    for r in results:
        for res in (*r.observations, *r.medications, *r.conditions):
            p = res.provenance
            if p is not None:
                return p.extracted_by, p.prompt_id
    return type(extractor).__name__, None


def _hazard(result) -> str:
    return economics.hazard_of(
        has_medications=result.mentions_medication(),
        has_observations=bool(result.observations),
    )


def run(extractor, gold: dict, *, fallback=None) -> dict:
    """Прогін по корпусу. `fallback` — друга спроба за правилом `pipeline.ingest`.

    З `fallback` метрики якості рахуються по ОБРАНОМУ результату (кращий за
    впевненістю з двох, як у картці), а в `reinvocation` — скільки документів
    перевикликано, скільки з них отримали кращий результат і скільки ескалацій
    через впевненість лишилось до і після.
    """
    per_doc, misses, results, primary = [], [], [], []
    agg = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    reinv = {"documents": 0, "reinvoked": 0, "swapped": 0,
             "escalated_before": 0, "escalated_after": 0}
    rejected_total = claims_total = 0

    for g in gold["documents"]:
        doc = Document(
            id=g["id"], text=g["text"], kind=g["kind"],
            received_at=datetime.fromisoformat(g["received_at"]),
        )
        t0 = perf_counter()
        result = extractor.extract(doc, "bench-patient")
        first = result
        attempts = 1
        if fallback is not None:
            reinv["documents"] += 1
            hazard = _hazard(result)
            before = result.mean_confidence < economics.escalation_threshold(hazard)
            reinv["escalated_before"] += before
            if l3_router.should_reinvoke(result.mean_confidence, hazard, attempts):
                attempts += 1
                reinv["reinvoked"] += 1
                retry = fallback.extract(doc, "bench-patient")
                if retry.mean_confidence > result.mean_confidence:
                    result = retry
                    reinv["swapped"] += 1
            reinv["escalated_after"] += (
                result.mean_confidence < economics.escalation_threshold(_hazard(result))
            )
        latency_ms = round((perf_counter() - t0) * 1000, 1)
        primary.append(first)
        results.append(result)
        got_f, got_m = _extracted_keys(result)
        want_f, want_m = _expected_keys(g)
        rejected = getattr(result, "rejected_claims", []) or []
        n_claims = (
            len(result.observations) + len(result.medications)
            + len(result.conditions) + len(rejected)
        )
        rejected_total += len(rejected)
        claims_total += n_claims

        for scope, got, want in (("facts", got_f, want_f), ("medications", got_m, want_m)):
            tp, fp, fn = len(got & want), len(got - want), len(want - got)
            for bucket in (agg[scope], agg["all"], agg[f"lang:{g['lang']}"]):
                bucket["tp"] += tp
                bucket["fp"] += fp
                bucket["fn"] += fn
            if fp or fn:
                misses.append({
                    "id": g["id"], "scope": scope, "probes": g["probes"],
                    "missed": sorted(str(x) for x in (want - got)),
                    "spurious": sorted(str(x) for x in (got - want)),
                })

        spans = [
            res.provenance.source_span
            for res in (*result.observations, *result.medications, *result.conditions)
            if res.provenance is not None
        ]
        per_doc.append({
            "id": g["id"], "lang": g["lang"], "kind": g["kind"], "probes": g["probes"],
            "facts": _prf(len(got_f & want_f), len(got_f - want_f), len(want_f - got_f)),
            "medications": _prf(
                len(got_m & want_m), len(got_m - want_m), len(want_m - got_m)
            ),
            "latency_ms": latency_ms,
            "confidence": result.mean_confidence,
            "attempts": attempts,
            "facts_with_span": sum(1 for sp in spans if sp is not None),
            "facts_total": len(spans),
            "rejected_claims": rejected,
        })

    summary = {k: _prf(v["tp"], v["fp"], v["fn"]) for k, v in agg.items()}
    for stats in summary.values():
        stats["wilson_recall_low"] = round(
            wilson_lower(stats["tp"], stats["tp"] + stats["fn"]), 3
        )
    latencies = sorted(d["latency_ms"] for d in per_doc)
    spans_ok = sum(d["facts_with_span"] for d in per_doc)
    spans_all = sum(d["facts_total"] for d in per_doc)
    # Ідентичність — основного екстрактора: при другій спробі частина
    # результатів належить fallback-у, і за ними ключ калібрування був би чужим.
    agent_id, prompt = identity(extractor, primary)
    report = {
        "agent": agent_id, "prompt_id": prompt,
        "summary": summary, "documents": per_doc, "misses": misses,
        "latency_ms": {
            "mean": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "p50": latencies[len(latencies) // 2] if latencies else None,
            "max": latencies[-1] if latencies else None,
        },
        # Частка витягнутих ресурсів, що мають span в оригінал (провенанс до символу).
        "span_coverage": round(spans_ok / spans_all, 3) if spans_all else None,
        # Частка тверджень моделі, відкинутих перевіркою цитат — проксі галюцинацій.
        "claim_rejection_rate": (
            round(rejected_total / claims_total, 3) if claims_total else None
        ),
    }
    if fallback is not None:
        reinv["fallback_agent"] = identity(fallback, [])[0]
        report["reinvocation"] = reinv
    return report


def make_extractor(kind: str, *, model: str | None = None, url: str | None = None,
                   name: str | None = None):
    """Екстрактор за назвою режиму `LMC_EXTRACTOR` (LLM-шляхи — ліниво)."""
    from livemedcard.layers import l2b_extractor as x

    if kind in ("stub", "two_stage_lora") and (model or url):
        # Мовчки ігнорований прапорець означав би заміри не того розгортання.
        raise SystemExit(
            f"--model/--url не підтримуються для {kind}"
            + (": задайте LMC_STAGE1_URL/LMC_STAGE1_MODEL і LMC_STAGE2_URL/"
               "LMC_STAGE2_MODEL" if kind == "two_stage_lora" else ""))
    if kind == "stub":
        return StubExtractor()
    if kind == "medgemma2":
        return x.MedGemma2Extractor(model=model, url=url, name=name or "medgemma2")
    if kind == "two_stage":
        return x.TwoStageExtractor(model=model, url=url)
    if kind == "two_stage_lora":
        return x.LoraStage2Extractor()
    if kind == "nuextract":
        return x.NuExtractExtractor(**{k: v for k, v in (("model", model), ("url", url)) if v})
    raise ValueError(kind)


def check_calibration_write(extractor: str, agent_id: str, gold: dict) -> None:
    """Чи можна записати це калібрування — інакше SystemExit з причиною.

    LLM-шляхи калібруються лише на відкладеному корпусі: на основному правились
    промпти й код перевірки, і його число завищило б впевненість, на якій L3
    вирішує, чи кликати людину. І лише для ідентичності з відомою моделлю:
    запис під `two_stage` без `@…` не можна було б віднести до жодних ваг.
    """
    if extractor == "stub":
        return
    if not str(gold.get("version", "")).startswith("holdout"):
        raise SystemExit(
            f"калібрування {extractor} пишеться лише з відкладеного корпусу "
            "(--gold bench/extraction_holdout.json), не з корпусу, на якому правився код")
    if "@" not in agent_id:
        raise SystemExit(
            f"модель не визначено ({agent_id!r}): сервер не назвав, що завантажено; "
            "калібрування без ідентичності моделі не пишеться")


def calibration_entry(report: dict, gold: dict) -> dict:
    s = report["summary"]["all"]
    return {
        "recall": s["recall"],
        "precision": s["precision"],
        "n": s["tp"] + s["fn"],
        "wilson_low": s["wilson_recall_low"],
        "prompt_id": report["prompt_id"],
        "gold_version": gold["version"],
        "measured_at": report["measured_at"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extractor", default="stub",
                    choices=["stub", "medgemma2", "two_stage", "two_stage_lora", "nuextract"],
                    help="LLM-шляхи вимагають живого сервера; stub — offline")
    ap.add_argument("--model", help="id моделі на сервері (LLM-шляхи)")
    ap.add_argument("--url", help="OpenAI-сумісний ендпойнт (LLM-шляхи)")
    ap.add_argument("--fallback-model",
                    help="друга спроба MedGemma 2 іншою моделлю (фаза 3, напр. 26B MoE)")
    ap.add_argument("--fallback-url", help="ендпойнт другої спроби (типово --url)")
    ap.add_argument("--gold", type=Path, default=GOLD,
                    help="корпус (типово extraction_gold.json; відкладений — "
                         "extraction_holdout.json, з нього калібруються LLM-шляхи)")
    ap.add_argument("--out", type=Path, default=OUT, help="куди писати звіт")
    ap.add_argument("--write-calibration", action="store_true",
                    help="записати виміряну впевненість у data/extractor_calibration.json")
    args = ap.parse_args()

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    extractor = make_extractor(args.extractor, model=args.model, url=args.url)
    fallback = (
        make_extractor("medgemma2", model=args.fallback_model,
                       url=args.fallback_url or args.url)
        if args.fallback_model else None
    )
    report = {
        "extractor": args.extractor,
        "gold_version": gold["version"],
        "measured_at": datetime.now().date().isoformat(),
        **run(extractor, gold, fallback=fallback),
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")

    s = report["summary"]
    print(f"{report['agent']} (prompt {report['prompt_id']}): корпус "
          f"{len(gold['documents'])} документів (gold {gold['version']})")
    for scope in ("all", "facts", "medications", "lang:uk", "lang:en"):
        x = s.get(scope)
        if x is None:
            continue
        print(f"  {scope:<14} P={x['precision']} R={x['recall']} F1={x['f1']} "
              f"(Wilson low {x['wilson_recall_low']}) tp={x['tp']} fp={x['fp']} fn={x['fn']}")
    lat = report["latency_ms"]
    print(f"  латентність  mean={lat['mean']} мс p50={lat['p50']} max={lat['max']}")
    print(f"  span-покриття {report['span_coverage']}; відкинуто тверджень "
          f"{report['claim_rejection_rate']}")
    if "reinvocation" in report:
        r = report["reinvocation"]
        print(f"  друга спроба ({r['fallback_agent']}): перевикликано {r['reinvoked']}/"
              f"{r['documents']}, кращий результат {r['swapped']}; ескалацій за "
              f"впевненістю {r['escalated_before']} → {r['escalated_after']}")
    if report["misses"]:
        print(f"\n  розходжень: {len(report['misses'])} — див. {args.out}")

    if args.write_calibration:
        if "reinvocation" in report:
            raise SystemExit("калібрування пишеться лише для одного екстрактора, без --fallback")
        check_calibration_write(args.extractor, report["agent"], gold)
        existing = {}
        if CALIBRATION.exists():
            try:
                existing = json.loads(CALIBRATION.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing = {}
        extractors = dict(existing.get("extractors", {}))
        extractors[report["agent"]] = calibration_entry(report, gold)
        payload = {
            "_note": (
                "Виміряна впевненість витягу. Береться нижня межа Вілсона для "
                "recall, а не точкова оцінка: недооцінювати себе безпечно. "
                "Ключ — ідентичність агента (модель + квантизація); запис чинний "
                "лише при тому самому prompt_id. Оновлювати через "
                "bench/run_extraction_bench.py --write-calibration."
            ),
            "gold_version": gold["version"],
            "measured_at": report["measured_at"],
            "extractors": extractors,
        }
        CALIBRATION.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\n  калібрування записано: {CALIBRATION} [{report['agent']}]")


if __name__ == "__main__":
    main()
