"""Фото → факти: OCR vision-моделлю + витяг, польові P/R на gold-корпусі витягу.

Навіщо окремо від `run_bench.py`. Той міряє **покриття транскрипцією** на п'яти
реальних знімках (їх у git немає) і, як показав замір PP-OCR, рангує рушії не
так, як факти в картці. Тут міряється те, що дійде до шару безпеки: рендеримо
40 документів `extraction_gold.json` у PNG, віддаємо vision-моделі, і рахуємо
збіг `(LOINC, значення, одиниця)` так само, як `run_extraction_bench.py`.

Межі, які треба називати поруч із числами: це **синтетичний друк** (системний
шрифт), без рукопису, без реальних бланків; `--degrade` додає поворот, розмиття
й JPEG-артефакти, але це наближення скану, а не скан.

    uv run --with pillow python bench/run_image_extraction_bench.py \\
        --ocr-model medgemma-2-e4b-it --url http://127.0.0.1:1234/v1 \\
        --extractor medgemma2 [--degrade]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.run_extraction_bench import (  # noqa: E402
    GOLD, _expected_keys, _extracted_keys, _prf, make_extractor, wilson_lower,
)
from livemedcard.dto import Document  # noqa: E402
from livemedcard.ocr import OcrService  # noqa: E402

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"


def render(text: str, *, degrade: bool = False) -> str:
    """Текст → PNG/JPEG у base64 (рядки переносяться за шириною сторінки)."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    font = ImageFont.truetype(FONT, 26)
    width, margin = 1200, 60
    lines: list[str] = []
    probe = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    for para in text.split("\n"):
        words, cur = para.split(" "), ""
        for w in words:
            cand = (cur + " " + w) if cur else w
            if probe.textlength(cand, font=font) > width - 2 * margin and cur:
                lines.append(cur)
                cur = w
            else:
                cur = cand
        lines.append(cur)
    height = margin * 2 + 40 * len(lines)
    img = Image.new("RGB", (width, max(height, 300)), "white")
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((margin, margin + 40 * i), line, fill="black", font=font)
    buf = io.BytesIO()
    if degrade:
        img = img.rotate(1.5, expand=True, fillcolor="white").filter(
            ImageFilter.GaussianBlur(0.8))
        img.convert("L").save(buf, format="JPEG", quality=35)
    else:
        img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _num_variants(v) -> list[str]:
    s = f"{v:g}" if isinstance(v, float) else str(v)
    return [s, s.replace(".", ",")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ocr-model", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--extractor", default="medgemma2", choices=["medgemma2", "stub"])
    ap.add_argument("--model", help="модель витягу (типово = --ocr-model)")
    ap.add_argument("--degrade", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gold", type=Path, default=GOLD)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    docs = gold["documents"][: args.limit or None]
    extractor = make_extractor(args.extractor, model=args.model or args.ocr_model, url=args.url)

    agg = {"tp": 0, "fp": 0, "fn": 0}
    per_lang: dict[str, dict] = {}
    transcribed = expected_values = 0
    rows = []
    for g in docs:
        t0 = perf_counter()
        text = OcrService.perform_ocr(
            render(g["text"], degrade=args.degrade), model=args.ocr_model, base_url=args.url)
        t_ocr = perf_counter() - t0
        doc = Document(id=g["id"], text=text, kind=g["kind"],
                       received_at=datetime.fromisoformat(g["received_at"]))
        result = extractor.extract(doc, "bench-patient")
        t_all = perf_counter() - t0
        got_f, got_m = _extracted_keys(result)
        want_f, want_m = _expected_keys(g)
        got, want = got_f | got_m, want_f | want_m
        tp, fp, fn = len(got & want), len(got - want), len(want - got)
        for bucket in (agg, per_lang.setdefault(g["lang"], {"tp": 0, "fp": 0, "fn": 0})):
            bucket["tp"] += tp
            bucket["fp"] += fp
            bucket["fn"] += fn
        # верхня межа: чи числа еталону взагалі є в транскрипції
        values = [f["value"] for f in g["facts"]] + [
            m["dose_mg_per_day"] for m in g["medications"] if m["dose_mg_per_day"]]
        expected_values += len(values)
        transcribed += sum(1 for v in values if any(x in text for x in _num_variants(v)))
        rows.append({
            "id": g["id"], "lang": g["lang"], "tp": tp, "fp": fp, "fn": fn,
            "ocr_s": round(t_ocr, 1), "total_s": round(t_all, 1),
            "missed": sorted(map(str, want - got)), "spurious": sorted(map(str, got - want)),
            "transcript": text,
        })
        print(f"{g['id']}: tp={tp} fp={fp} fn={fn} ocr={t_ocr:.1f}s total={t_all:.1f}s",
              flush=True)

    s = _prf(agg["tp"], agg["fp"], agg["fn"])
    s["wilson_recall_low"] = round(wilson_lower(agg["tp"], agg["tp"] + agg["fn"]), 3)
    report = {
        "ocr_model": args.ocr_model, "extractor": args.extractor,
        "agent": getattr(extractor, "agent_id", type(extractor).__name__),
        "degrade": args.degrade, "measured_at": datetime.now().date().isoformat(),
        "gold_version": gold["version"], "summary": s,
        "by_lang": {k: _prf(**v) for k, v in per_lang.items()},
        "transcription_coverage": f"{transcribed}/{expected_values}",
        "mean_total_s": round(sum(r["total_s"] for r in rows) / len(rows), 1),
        "documents": rows,
    }
    out = args.out or Path(__file__).with_name(
        f"image_extraction_{args.extractor}{'_degraded' if args.degrade else ''}.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n{report['agent']} via OCR {args.ocr_model} (degrade={args.degrade}): "
          f"P={s['precision']} R={s['recall']} F1={s['f1']} Wilson={s['wilson_recall_low']} "
          f"transcription {report['transcription_coverage']} "
          f"mean {report['mean_total_s']} s/doc → {out.name}")


if __name__ == "__main__":
    main()
