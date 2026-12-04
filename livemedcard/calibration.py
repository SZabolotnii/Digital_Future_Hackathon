"""Виміряна впевненість витягу замість константи з конфігу.

Досі `extraction_confidence` була трипозиційним перемикачем: 0.95 для stub, 0.5
для будь-якого LLM-шляху, 0.0 на порожньому витязі. Поріг ескалації при цьому
виводився з вартостей із точністю до третього знака — тобто строга формула
порівнювалась із числом, яке ніхто не міряв. `docs/economics.md` називав це
головною діркою моделі.

Тут вона закривається: число приходить із прогону по gold-корпусу
(`bench/run_extraction_bench.py`).

**Береться нижня межа Вілсона, а не точковий recall.** На корпусі з 60 полів
51/60 — це не 0.85, а «не менше ніж ~0.74 з 95% упевненістю». Асиметрія помилок
тут очевидна: недооцінка коштує зайвої перевірки людиною, переоцінка — тихо
пропущеного факту в медичній картці. Тож консервативний бік обирається не з
обережності взагалі, а тому що ціни різні.

Без файла калібрування поведінка лишається колишньою: `UNVERIFIED_CONFIDENCE`.
Відсутність вимірювання не привід вважати витяг надійним.

**Ключ — те, що витягувало, а не клас коду.** Для LLM-шляхів запис береться за
`agent@model` (з квантизацією) і чинний лише при тому самому відбитку промпту
(`prompt_id`). Заміна MedGemma 1.5 → 2, Q8 → Q4 чи правка промпту робить
записане число недійсним автоматично — так само, як `ruleset_version()` для
правил: модель неможливо змінити так, щоб калібрування цього не помітило.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Optional

from .config import DATA_DIR, UNVERIFIED_CONFIDENCE

__all__ = ["confidence_for", "calibration_summary"]

_FILE = "extractor_calibration.json"


@lru_cache(maxsize=None)
def _data() -> dict:
    path = DATA_DIR / _FILE
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        # Бите калібрування трактуємо як його відсутність, а не як привід
        # впасти: система лишається робочою, просто консервативнішою.
        return {}


def confidence_for(extractor: str, prompt_id: Optional[str] = None) -> Optional[float]:
    """Виміряна впевненість екстрактора або None, якщо його не міряли.

    `extractor` — ідентифікатор агента (`StubExtractor`, `medgemma2@<model>#<quant>`).
    Запис, знятий з іншим промптом, вважається відсутнім: його число описує
    іншу систему.
    """
    entry = _data().get("extractors", {}).get(extractor)
    if not entry:
        return None
    if entry.get("prompt_id") != prompt_id:
        return None
    value = entry.get("wilson_low")
    return float(value) if isinstance(value, (int, float)) else None


def calibration_summary() -> dict:
    """Що саме виміряно й коли — для `/metrics` і для аудиту.

    Дата вимірювання тут не прикраса: калібрування старіє разом із моделлю та
    промптом, і `null` у ній чесніше за число без дати.
    """
    data = _data()
    extractors = data.get("extractors", {})
    return {
        "measured_at": data.get("measured_at"),
        "gold_version": data.get("gold_version"),
        "extractors": {
            name: {
                "recall": e.get("recall"),
                "precision": e.get("precision"),
                "confidence_used": e.get("wilson_low"),
                "n_fields": e.get("n"),
                "prompt_id": e.get("prompt_id"),
                # Корпус і дата — на запис, не на файл: stub міряли на основному
                # корпусі, LLM-шляхи — на відкладеному, і змішувати їх не можна.
                "gold_version": e.get("gold_version", data.get("gold_version")),
                "measured_at": e.get("measured_at", data.get("measured_at")),
            }
            for name, e in extractors.items()
        },
        "fallback_confidence": UNVERIFIED_CONFIDENCE,
    }
