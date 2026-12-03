"""
Tesseract на удалённом CPU (ПК), флаг — непустой `OCR_REMOTE_ENDPOINT` (по умолчанию пусто).

Полный OCR и слой распознавания скана стоят ~4,5 с CPU на страницу (замер 03.12 на
ref20, образ Normalizer): при 400 стр/мин это ~20 ядер сервера только под Tesseract.
Здесь тот же вызов `image_to_data` / `image_to_string` над уже подготовленным листом
уходит на сервис `tools/ocr_remote_server.py` (тот же образ, тот же Tesseract). Подготовка
листа, разбор слов в строки и координаты остаются на месте — меняется только где
работает процесс tesseract.

Удалённо читается не больше `OCR_REMOTE_MAX_INFLIGHT` страниц сразу; остальные — как
раньше, локально, поэтому ядра сервера тоже работают. Любой сбой, таймаут, чужая версия
Tesseract или неверный ответ — `None`, и страница читается локально; после обрыва связи
сервис не спрашивается `UNAVAILABLE_TTL` секунд.
"""
from __future__ import annotations

import io
import logging
import threading
import time
from typing import Any, Dict, Optional

import requests
from celery.exceptions import SoftTimeLimitExceeded

from core.config import settings

logger = logging.getLogger(__name__)

UNAVAILABLE_TTL = 60.0
_DATA_KEYS = ("text", "conf", "block_num", "par_num", "line_num", "left", "top", "width", "height")

_lock = threading.Lock()
_slots: Optional[threading.BoundedSemaphore] = None
_slots_size = 0
_unavailable_until = 0.0
# Совпала ли версия Tesseract удалённого сервиса (по адресу); False — сервис не используется
# до перезапуска воркера. Сбой самой проверки не запоминается.
_checked: Dict[str, bool] = {}


def _endpoint() -> str:
    return str(settings.OCR_REMOTE_ENDPOINT or "").strip().rstrip("/")


def _slot() -> Optional[threading.BoundedSemaphore]:
    global _slots, _slots_size
    size = max(0, int(settings.OCR_REMOTE_MAX_INFLIGHT or 0))
    if size <= 0:
        return None
    with _lock:
        if _slots is None or _slots_size != size:
            _slots, _slots_size = threading.BoundedSemaphore(size), size
        return _slots


def _headers() -> Dict[str, str]:
    token = str(settings.OCR_REMOTE_TOKEN or "")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _local_version() -> str:
    import pytesseract

    return str(pytesseract.get_tesseract_version())


def _same_tesseract(endpoint: str) -> bool:
    """Удалённый Tesseract той же версии, что и местный: иначе прочтение было бы другим."""
    known = _checked.get(endpoint)
    if known is not None:
        return known
    response = requests.get(f"{endpoint}/health", headers=_headers(), timeout=10)
    response.raise_for_status()
    remote = str((response.json() or {}).get("tesseract") or "")
    same = bool(remote) and remote == _local_version()
    if not same:
        logger.error("OCR_REMOTE_ENDPOINT: версия Tesseract %r не совпадает с местной"
                     " — не используется", remote)
    _checked[endpoint] = same
    return same


def _png(image: Any) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _call(mode: str, image: Any, lang: str, config: str) -> Optional[Dict[str, Any]]:
    global _unavailable_until
    endpoint = _endpoint()
    if not endpoint or time.time() < _unavailable_until:
        return None
    if "'" in config or '"' in config:
        return None  # путь tessdata в кавычках сервис не примет — читаем здесь
    slot = _slot()
    if slot is None or not slot.acquire(blocking=False):
        return None  # удалённый сервис занят — страница читается здесь
    try:
        if not _same_tesseract(endpoint):
            return None
        response = requests.post(
            f"{endpoint}/ocr", headers={**_headers(), "Content-Type": "image/png"},
            params={"mode": mode, "lang": lang, "config": config}, data=_png(image),
            timeout=max(1, int(settings.OCR_REMOTE_TIMEOUT or 120)),
        )
        response.raise_for_status()
        return response.json()
    except SoftTimeLimitExceeded:
        raise  # срок задачи важнее: страница не перечитывается локально
    except (requests.ConnectionError, requests.Timeout) as exc:
        # Обрыв или зависший ПК: иначе каждая следующая страница ждала бы таймаут.
        _unavailable_until = time.time() + UNAVAILABLE_TTL
        logger.warning("OCR_REMOTE_ENDPOINT недоступен (%s): %d с читаем локально",
                       type(exc).__name__, int(UNAVAILABLE_TTL))
        return None
    except Exception as exc:  # noqa: BLE001 — любой сбой удалённого чтения = чтение здесь
        logger.warning("Удалённый OCR не удался (%s), страница читается локально",
                       type(exc).__name__)
        return None
    finally:
        slot.release()


def image_to_data(image: Any, *, lang: str, config: str) -> Optional[Dict[str, list]]:
    """Ответ `pytesseract.image_to_data(..., output_type=DICT)` с удалённого сервиса.

    None — читать здесь.
    """
    body = _call("data", image, lang, config)
    data = (body or {}).get("data")
    if not isinstance(data, dict):
        return None
    lengths = {len(data[key]) if isinstance(data.get(key), list) else -1 for key in _DATA_KEYS}
    if len(lengths) != 1 or -1 in lengths:
        return None
    return data


def image_to_string(image: Any, *, lang: str, config: str) -> Optional[str]:
    """Ответ `pytesseract.image_to_string` с удалённого сервиса; None — читать здесь."""
    text = (_call("string", image, lang, config) or {}).get("text")
    return text if isinstance(text, str) else None


def reset() -> None:
    """Тестам: забыть недоступность, проверку версии и слоты."""
    global _slots, _slots_size, _unavailable_until
    with _lock:
        _slots, _slots_size, _unavailable_until = None, 0, 0.0
        _checked.clear()
