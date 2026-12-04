"""Спільний клієнт до локального OpenAI-сумісного сервера (LM Studio, llama.cpp).

Один канал доступу до on-device MedGemma для обох споживачів: OCR (`ocr.py`) і
Stage 1 SGR-стиснення (`layers/l2b_stage1.py`). Використовує лише stdlib
(`urllib`), щоб тести могли мокати `urllib.request.urlopen` так само, як для OCR.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request

from .config import DISABLE_THINKING, EMBED_MODEL, LMSTUDIO_URL, OCR_MODEL

# ── міркування моделі (reasoning) ─────────────────────────────────────────────
# Три відомі обгортки, і жодна не є відповіддю:
#   Gemma 3 / MedGemma 1.x — `<unusedNN>thought … <unusedNN>`;
#   Gemma 4 / MedGemma 2   — `<|channel>thought … <channel|>`;
#   Qwen / DeepSeek-подібні — `<think> … </think>`.
# Якщо сервер не вирізав їх сам, перша «{» у тексті може належати міркуванням, і
# парсер JSON узяв би за витяг те, що модель лише обмірковувала.
_CLOSED_RES = (
    re.compile(r"<unused\d+>thought.*?<unused\d+>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|channel\|?>\s*thought.*?<\|?channel\|>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE),
)
_UNCLOSED_RE = re.compile(
    r"(?:<unused\d+>thought|<\|channel\|?>\s*thought|<think>).*$", re.DOTALL | re.IGNORECASE
)
_STRAY_TOKENS_RE = re.compile(
    r"<unused\d+>|<\|think\|>|<\|?channel\|?>|<\|?turn\|?>|</?think>", re.IGNORECASE
)


def strip_reasoning(text: str, *, drop_unclosed: bool = False) -> str:
    """Прибрати блоки міркувань і службові токени, лишивши саму відповідь.

    Закритий блок вирізається завжди. Незакритий (модель урвалась або тег
    відповіді не надруковано) за замовчуванням лишається без самого тегу: інакше
    разом із ним зникла б і відповідь, що йде після. `drop_unclosed=True` — для
    споживачів, які певні, що відповіді після незакритого блоку не буває.
    """
    s = text or ""
    for rx in _CLOSED_RES:
        s = rx.sub("", s)
    if drop_unclosed:
        s = _UNCLOSED_RE.sub("", s)
    return _STRAY_TOKENS_RE.sub("", s).strip()


# ── квантизація як частина ідентичності моделі ────────────────────────────────
# GGUF/MLX-збірки спільноти поводяться не так, як bf16, тож «модель X» без
# квантизації — неповна відповідь на питання «чим витягнуто».
_QUANT_RE = re.compile(
    r"(?<![a-z0-9])(?:UD-)?(?:I?Q\d(?:_[0-9A-Z]+)*|BF16|F16|F32|MXFP4|NVFP4|MXFP8|[2-8]bit)"
    r"(?![a-z0-9])",
    re.IGNORECASE,
)


def quant_of(model_id: str | None) -> str | None:
    """Тег квантизації з id/шляху моделі (`…-Q4_K_M.gguf` → `Q4_K_M`) або None."""
    if not model_id:
        return None
    m = _QUANT_RE.search(model_id)
    return m.group(0) if m else None


def model_quant(base_url: str, model: str) -> str | None:
    """Квантизація завантаженої моделі: з id, або з метаданих сервера.

    LM Studio віддає `quantization` у `/api/v0/models/{id}`, llama-server —
    шлях до файлу в `/props`. Best-effort: недоступний сервер → None, і в
    провенансі стоїть просто id моделі (чесніше, ніж вгадана квантизація).

    **Без кешу.** Сервер можна перезапустити з іншими вагами під тим самим
    псевдонімом, поки API живе; кешована квантизація тоді приписала б новим
    фактам старі ваги — і їхнє калібрування. Запит локальний і дешевий порівняно
    з самим витягом, тож питаємо щоразу.
    """
    q = quant_of(model)
    if q:
        return q
    root = base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    quoted = urllib.parse.quote(model, safe="")
    for url, key in ((f"{root}/api/v0/models/{quoted}", "quantization"),
                     (f"{root}/props", "model_path")):
        try:
            with urllib.request.urlopen(urllib.request.Request(url), timeout=3.0) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception:
            continue
        value = data.get(key) if isinstance(data, dict) else None
        if isinstance(value, str) and value:
            found = quant_of(value) or (value if key == "quantization" else None)
            if found:
                return found
    return None


class LLMError(Exception):
    """Помилка виклику локальної LLM (недоступний сервер, порожня відповідь тощо)."""


def embeddings(
    texts: list[str],
    *,
    model: str | None = None,
    base_url: str | None = None,
    timeout: float = 30.0,
) -> list[list[float]]:
    """Embedding-вектори для списку рядків через OpenAI-сумісний `/embeddings`.

    Живить семантичний ретрив Q&A (`retrieval.rank`). Порядок векторів = порядок
    входу. Лише stdlib — тести мокають `urllib.request.urlopen`.
    """
    endpoint = base_url or LMSTUDIO_URL
    url = f"{endpoint.rstrip('/')}/embeddings"
    payload = {"model": model or EMBED_MODEL, "input": texts}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            res_data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise LLMError(
            f"Не вдалося з'єднатися з сервером embeddings за адресою {endpoint}. "
            f"Помилка: {exc.reason if hasattr(exc, 'reason') else exc}"
        ) from exc
    except Exception as exc:
        raise LLMError(f"Помилка виклику embeddings: {exc}") from exc

    data = res_data.get("data", [])
    if not data:
        raise LLMError("Сервер embeddings повернув порожню відповідь (data порожній).")
    return [d["embedding"] for d in data]


def resolve_model(base_url: str | None = None) -> str | None:
    """Id завантаженої моделі з `/models` або None — **без** відкату на дефолт.

    Для ідентичності (провенанс, ключ калібрування) вгадана назва гірша за
    відсутню: `detect_model` на недоступному сервері повертає `OCR_MODEL`, і
    факт записався б як витягнутий моделлю, яка його не бачила.
    """
    url = f"{(base_url or LMSTUDIO_URL).rstrip('/')}/models"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=5.0) as response:
            data = json.loads(response.read().decode("utf-8"))
        model_id = (data.get("data") or [{}])[0].get("id")
        return model_id if isinstance(model_id, str) and model_id else None
    except Exception:
        return None


def detect_model(base_url: str | None = None) -> str:
    """Назва завантаженої моделі з `/models`; fallback на `OCR_MODEL`."""
    url = f"{(base_url or LMSTUDIO_URL).rstrip('/')}/models"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=5.0) as response:
            data = json.loads(response.read().decode("utf-8"))
            if data.get("data"):
                model_id = data["data"][0].get("id")
                if model_id:
                    return model_id
    except Exception:
        pass
    return OCR_MODEL


def _payload(
    messages: list[dict], model_name: str, temperature: float, max_tokens: int,
    frequency_penalty: float | None, presence_penalty: float | None,
    extra_body: dict | None,
) -> dict:
    payload: dict = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if frequency_penalty is not None:
        payload["frequency_penalty"] = frequency_penalty
    if presence_penalty is not None:
        payload["presence_penalty"] = presence_penalty
    extra = dict(extra_body or {})
    ctk = dict(extra.pop("chat_template_kwargs", None) or {})
    if DISABLE_THINKING:
        # Явний прапорець виклику (напр. NuExtract) має пріоритет над дефолтом.
        ctk = {"enable_thinking": False, **ctk}
    if ctk:
        payload["chat_template_kwargs"] = ctk
    payload.update(extra)  # напр. tools / tool_choice
    return payload


def _post(endpoint: str, payload: dict, timeout: float, service_name: str) -> dict:
    url = f"{endpoint.rstrip('/')}/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            res_data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise LLMError(
            f"Не вдалося з'єднатися з {service_name} за адресою {endpoint}. "
            f"Переконайтеся, що сервер запущено та завантажено модель. "
            f"Помилка: {exc.reason if hasattr(exc, 'reason') else exc}"
        ) from exc
    except Exception as exc:
        raise LLMError(f"Помилка виклику локальної LLM: {exc}") from exc

    choices = res_data.get("choices", [])
    if not choices:
        raise LLMError("LLM повернула порожню відповідь (choices порожній).")
    return choices[0].get("message", {}) or {}


def chat_completions(
    messages: list[dict],
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout: float = 120.0,
    service_name: str = "локальною LLM",
    frequency_penalty: float | None = None,
    presence_penalty: float | None = None,
    base_url: str | None = None,
    extra_body: dict | None = None,
    drop_unclosed_reasoning: bool = False,
) -> str:
    """Викликати `/chat/completions` і повернути текст першого choice.

    `messages` — у форматі OpenAI (роль + content; content може бути рядком або
    списком частин для vision). `model=None` → автовизначення через `detect_model()`.
    `service_name` — назва сервісу у повідомленні про помилку з'єднання (напр.
    «LM Studio» для OCR). `frequency_penalty`/`presence_penalty` (коли задані) —
    придушення повторів (напр. зациклення на підписах осей при OCR інфографіки).
    `base_url` — override ендпойнта (напр. окремий llama.cpp-сервер LoRA-Stage 2).

    Режим міркувань вимикається явно (`config.DISABLE_THINKING`), а те, що все ж
    просочилось у текст, вирізається (`strip_reasoning`).
    """
    endpoint = base_url or LMSTUDIO_URL
    model_name = model or detect_model(endpoint)
    payload = _payload(messages, model_name, temperature, max_tokens,
                       frequency_penalty, presence_penalty, extra_body)
    message = _post(endpoint, payload, timeout, service_name)
    # Незакритий блок міркувань (модель урвалась на max_tokens) вирізається тут,
    # а не в споживача: після зняття тегу його вже не впізнати.
    content = strip_reasoning(
        message.get("content") or "", drop_unclosed=drop_unclosed_reasoning)
    if not content:
        raise LLMError("У відповіді моделі відсутній вміст (content).")
    return content


def chat_with_tools(
    messages: list[dict],
    tools: list[dict],
    *,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    timeout: float = 180.0,
    service_name: str = "локальною LLM",
    base_url: str | None = None,
    tool_choice: str | dict = "auto",
) -> tuple[str, list[dict]]:
    """Один хід із викликом інструментів (OpenAI `tools`).

    Повертає `(текст, виклики)`; кожен виклик — `{"id", "name", "arguments"}`, де
    `arguments` уже розібрано в dict (некоректний JSON → `{"_raw": рядок}`, щоб
    рішення, що з ним робити, лишилось за споживачем, а не губилось тут).
    Порожня відповідь без викликів — не помилка: модель могла відповісти текстом.
    """
    endpoint = base_url or LMSTUDIO_URL
    model_name = model or detect_model(endpoint)
    payload = _payload(messages, model_name, temperature, max_tokens, None, None,
                       {"tools": tools, "tool_choice": tool_choice})
    message = _post(endpoint, payload, timeout, service_name)
    calls: list[dict] = []
    for i, tc in enumerate(message.get("tool_calls") or []):
        fn = tc.get("function") or {}
        raw = fn.get("arguments")
        if isinstance(raw, dict):
            args = raw
        else:
            try:
                args = json.loads(raw or "{}")
            except (TypeError, json.JSONDecodeError):
                args = {"_raw": raw}
        calls.append({"id": tc.get("id") or f"call_{i}", "name": fn.get("name", ""),
                      "arguments": args if isinstance(args, dict) else {"_raw": args}})
    return strip_reasoning(message.get("content") or ""), calls
