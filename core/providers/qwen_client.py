"""
Клиент внешней мультимодальной модели Qwen3-VL (vLLM, OpenAI-совместимый /v1).

Почему модель внешняя. В бюджет видеокарты рабочего хоста укладывается либо
парсер документов, либо модель зрения — вместе они не живут. Поэтому разбор
чертежа вынесен на отдельный хост с GPU: конвейер ходит туда по HTTP и не
знает ни про веса, ни про CUDA. Если адрес не задан (`QWEN_ENDPOINT` пуст),
ветка чертежей честно ничего не возвращает — это видно в логе и в полноте
фрагмента, а не маскируется сплошным распознаванием листа.

Что здесь важно.

* **Ответ только JSON.** Модель просят вернуть объект заданной формы, а
  разбор терпит обёртку в ```json и болтовню вокруг: берётся первый
  сбалансированный объект. Непригодный ответ — это `None`, а не выдумка.
* **Температура 0 и потолок токенов.** Чертёж читается как документ, а не
  сочиняется; разброс ответов тут вреден.
* **Повтор только на транспорте.** Таймаут и 5xx повторяются с паузой,
  ответ «модель сказала ерунду» не повторяется: это не сетевой сбой.
* **Одна сессия на процесс.** Клиент создаётся на каждый документ, а пул
  соединений общий: иначе на каждый лист уходило бы новое рукопожатие, а
  сокеты копились бы — закрывать их было некому.
* **Картинка ужимается перед отправкой.** Лист в 300 dpi — это десятки
  мегабайт base64; длинная сторона режется до `QWEN_SHEET_MAX_SIDE`, а
  вырезанная область, наоборот, может быть увеличена — мелкий текст штампа
  модель читает заметно лучше на увеличенном фрагменте.
"""

from __future__ import annotations

import base64
import contextvars
import hashlib
import io
import json
import logging
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests
from requests.adapters import HTTPAdapter

from core import deadline, outage, telemetry
from core.config import settings
from core.providers import disputed_reread, gpu_gate, title_block

logger = logging.getLogger(__name__)

# Одна HTTP-сессия на процесс. Клиент чертежей создаётся на каждый документ,
# и своя сессия у каждого означала бы новое соединение на каждый лист плюс
# сокеты, которые некому закрыть: у клиента нет ни владельца, ни конца
# жизни. Пул соединений живёт столько же, сколько воркер.
_session_lock = threading.Lock()
_shared: Optional[requests.Session] = None
# Код отказа 4xx последнего вызова потока: по нему ограждённый проход листа
# отличает «модель не приняла схему» от «модель не ответила».
_rejection = threading.local()
# Список отказов клиента (DRAWING_VLM_REJECT_DETAILS) пополняется из потоков проходов.
_rejected_lock = threading.Lock()


def shared_session() -> requests.Session:
    """Общая сессия процесса; создаётся при первом обращении."""
    global _shared
    with _session_lock:
        if _shared is None:
            _shared = requests.Session()
            # Пул соединений не меньше, чем запросов к модели разом: листы
            # документа (VLM_SHEET_CONCURRENCY) по проходам листа
            # (DRAWING_PASSES_PARALLEL) по частям листа
            # (DRAWING_TRANSCRIBE_TILE_PARALLEL). Сессия requests общая для
            # всех этих потоков: пул urllib3 потокобезопасен, а состояние,
            # которое Session меняет на запросе (куки), здесь пусто — vLLM
            # их не ставит. У requests по умолчанию 10,
            # и лишние соединения сверх пула закрывались бы после ответа
            # с предупреждением «Connection pool is full».
            size = max(10, pool_size())
            adapter = HTTPAdapter(pool_connections=10, pool_maxsize=size)
            _shared.mount("http://", adapter)
            _shared.mount("https://", adapter)
        return _shared


def pool_size() -> int:
    """Сколько запросов к модели может идти из одного документа разом."""
    sheets = max(1, int(settings.VLM_SHEET_CONCURRENCY))
    passes = max(1, int(settings.DRAWING_PASSES_PARALLEL))
    tiles = max(1, int(settings.DRAWING_TRANSCRIBE_TILE_PARALLEL))
    return sheets * passes * tiles


def close_shared_session() -> None:
    """Закрыть пул. Нужна при остановке воркера и в тестах."""
    global _shared
    with _session_lock:
        if _shared is not None:
            _shared.close()
            _shared = None


# Кэш ответов модели (VLM_RESPONSE_CACHE). Подробно, от чего ключ зависит и
# почему кэшируется именно сырой ответ, — в core/config.py у флага.
def _cache_dir() -> Path:
    name = settings.VLM_RESPONSE_CACHE_DIR or str(
        Path(settings.ARTIFACTS_MOUNT) / "vlm-cache"
    )
    return Path(name)


# Версия ключа. Ключи прежней версии (без адреса сервера и без тела запроса
# целиком) с новыми не совпадают: старые файлы на томе остаются как есть и
# просто не находятся.
_CACHE_KEY_VERSION = b"vlm-cache-key-v2"


def cache_key(base_url: str, body: Dict[str, Any], encoded: str) -> str:
    """
    Отпечаток вызова. В него входит всё, что уходит в модель: адрес
    сервера (одно имя модели на другом сервере — другие веса), тело
    запроса целиком — модель, потолок ответа, температура, формат ответа,
    системный и пользовательский текст — и байты картинки в том виде, в
    каком они уходят в модель. Тело хешируется целиком, без списка полей:
    новое поле запроса само попадает в ключ, и неполный ключ не выдаст
    чужой ответ. Картинка в `body` должна стоять пустой строкой и
    хешируется отдельно, чтобы её длинная base64-строка не собиралась в
    памяти второй раз.
    """
    digest = hashlib.sha256()
    digest.update(_CACHE_KEY_VERSION)
    digest.update(b"\0")
    namespace = settings.VLM_RESPONSE_CACHE_NAMESPACE
    if namespace:
        # Пространство имён (N-02): переобработка с новым значением не видит
        # прежних записей, не удаляя их. Пусто — ключ прежний байт в байт.
        digest.update(b"namespace\0" + str(namespace).encode("utf-8") + b"\0")
    digest.update(base_url.encode("utf-8"))
    digest.update(b"\0")
    digest.update(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    )
    digest.update(b"\0")
    digest.update(encoded.encode("utf-8"))
    return digest.hexdigest()


def cache_key_v1(model: str, max_tokens: int, prompt: str, encoded: str) -> str:
    """
    Ключ прежней версии — ровно как его считал старый код (до адреса сервера
    и тела запроса целиком). Нужен только для переноса записей старого кэша
    в новый (VLM_CACHE_V1_FALLBACK); убрать вместе с настройкой.
    """
    digest = hashlib.sha256()
    digest.update(_SYSTEM.encode("utf-8"))
    digest.update(b"\0")
    digest.update(
        f"{model}\0{max_tokens}\0{settings.QWEN_TEMPERATURE}\0".encode("utf-8")
    )
    digest.update(prompt.encode("utf-8"))
    digest.update(b"\0")
    digest.update(encoded.encode("utf-8"))
    return digest.hexdigest()


def _thinking_off() -> Dict[str, Any]:
    """
    Рассуждение модели выключено (DRAWING_VLM_STABLE): шаблон Qwen иначе
    открывает блок <think>, и JSON-формат держит ответ внутри него.
    """
    if not settings.DRAWING_VLM_STABLE:
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def _non_empty(content: str, finish: Optional[str]) -> bool:
    """Ответ — непустой JSON-объект (пустой «{}» — сбой, а не ответ)."""
    data = extract_json(content)
    return not (isinstance(data, dict) and not data)


def _empty_answer(content: str, finish: Optional[str]) -> bool:
    """Ответ листа без единой надписи и не оборванный: «{}», «[]», пустой список."""
    if finish == "length":
        return False
    return not _sheet_items(content)


def reject_reason(content: str, finish: Optional[str]) -> str:
    """
    Почему ответ не принят — одним словом (DRAWING_VLM_REJECT_DETAILS): без
    причины в логе не отличить оборванный ответ от пустого «{}», а разброс
    от прогона к прогону разбирается именно по ней.
    """
    if finish == "length":
        return "cut"
    data = extract_json(content)
    if data is None:
        return "not_json"
    if isinstance(data, dict) and not data:
        return "empty_object"
    return "check_failed"


def _log_rejected(key: str, answer: Tuple[str, Optional[str]]) -> None:
    """
    Непринятый ответ модели — в лог и, с DRAWING_VLM_REJECTED_LOG, строкой
    JSON в файл: сырые отказы иначе нигде не хранятся (карточка E).
    С DRAWING_VLM_REJECT_DETAILS — ещё причина и ответ целиком (до
    DRAWING_VLM_REJECT_RAW_MAX символов): по началу ответа не видно, где он
    сломался.
    """
    content, finish = answer
    details = settings.DRAWING_VLM_REJECT_DETAILS
    reason = reject_reason(content, finish) if details else None
    if details:
        logger.warning("Ответ модели отбракован (%s, finish=%s, причина %s): %.300s",
                       key[:12], finish, reason, content)
    else:
        logger.warning("Ответ модели отбракован (%s, finish=%s): %.300s", key[:12], finish, content)
    path = settings.DRAWING_VLM_REJECTED_LOG
    if not path:
        return
    record: Dict[str, Any] = {"key": key, "finish": finish, "head": content[:300],
                              "length": len(content)}
    if details:
        record["reason"] = reason
        record["raw"] = content[: max(0, int(settings.DRAWING_VLM_REJECT_RAW_MAX))]
    try:
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        logger.warning("Лог отбракованных ответов не записан: %s", exc)


def cache_get(key: str) -> Optional[Tuple[str, Optional[str]]]:
    """Сохранённый ответ или None. Битый файл — это промах, не ошибка."""
    if not settings.VLM_RESPONSE_CACHE:
        return None
    path = _cache_dir() / key[:2] / f"{key}.json"
    if _expired(path):
        logger.info("Ответ модели в кэше старше срока (%s): спрашивается заново", key[:12])
        return None
    answer = _read_answer(path)
    if answer is not None:
        logger.info("Ответ модели взят из кэша (%s)", key[:12])
    return answer


def _expired(path: Path) -> bool:
    """Запись старше VLM_RESPONSE_CACHE_TTL_DAYS (по времени файла); 0 — без срока."""
    days = float(settings.VLM_RESPONSE_CACHE_TTL_DAYS or 0)
    if days <= 0:
        return False
    try:
        age = time.time() - path.stat().st_mtime
    except OSError:
        return False
    return age > days * 86400


# Строк слоя распознавания на странице листа, который сейчас читается
# (VLM_CACHE_VALIDATE): ответ листа с надписями меньше четверти этого числа
# в кэш не пишется. Ставит `DrawingProcessor.process`; 0 — неизвестно.
_expected_text_lines: contextvars.ContextVar[int] = contextvars.ContextVar(
    "qwen_expected_text_lines", default=0
)
# Пороги бедного ответа листа — VLM_CACHE_SHEET_MIN_LINES и
# VLM_CACHE_SHEET_MIN_SHARE (core/config.py).

# Момент по `time.monotonic()`, после которого вызов модели этого листа
# уже не нужен (DRAWING_ROBUST_PASSES): срок HTTP-вызова не больше остатка.
_call_until: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "qwen_call_until", default=None
)


def set_expected_text_lines(count: int) -> contextvars.Token:
    return _expected_text_lines.set(max(0, int(count or 0)))


def reset_expected_text_lines(token: contextvars.Token) -> None:
    _expected_text_lines.reset(token)


def set_call_until(until: Optional[float]) -> contextvars.Token:
    return _call_until.set(until)


def reset_call_until(token: contextvars.Token) -> None:
    _call_until.reset(token)


def call_timeout(timeout: float) -> float:
    """
    Срок одного HTTP-вызова (DRAWING_ROBUST_PASSES): не больше остатка срока
    задачи и бюджета листа, но не меньше DRAWING_ROBUST_MIN_CALL_TIMEOUT.
    Без флага — как передан.
    """
    if not settings.DRAWING_ROBUST_PASSES:
        return timeout
    limits = [float(timeout)]
    left = deadline.remaining()
    if left is not None:
        limits.append(left)
    until = _call_until.get()
    if until is not None:
        limits.append(until - time.monotonic())
    return max(float(settings.DRAWING_ROBUST_MIN_CALL_TIMEOUT), min(limits))


def outer_json(content: str) -> Optional[Dict[str, Any]]:
    """
    Внешний объект ответа и только он (N-02, N-13). В отличие от
    `extract_json`, вложенный объект оборванного ответа
    (`{"fields": {...}, "rows": [[` -> `{...}`) за ответ не принимается.
    """
    if not content:
        return None
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0]
    start = text.find("{")
    if start == -1:
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(text, start)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def cache_check(required: Sequence[str] = (), sheet: bool = False) -> Callable[[str, Optional[str]], bool]:
    """
    Проверка ответа перед кэшем (VLM_CACHE_VALIDATE): JSON целиком, не
    оборван, не пустой объект, нужные проходу ключи на месте. У листа ещё —
    список надписей не зациклен и не беден против слоя распознавания.
    """
    def check(content: str, finish: Optional[str]) -> bool:
        if finish == "length":
            return False
        data = outer_json(content)
        if not isinstance(data, dict) or not data:
            return False
        if any(key not in data for key in required):
            return False
        if sheet:
            items = data.get("annotations")
            if not isinstance(items, list) or sheet_verdict(finish, items) is not None:
                return False
            lines = _expected_text_lines.get()
            if (lines >= int(settings.VLM_CACHE_SHEET_MIN_LINES)
                    and len(items) < float(settings.VLM_CACHE_SHEET_MIN_SHARE) * lines):
                # Счётчик — чтобы замер видел, как часто срабатывает правило:
                # разреженный лист над плотным слоем не кэшируется никогда.
                telemetry.add("parse.vlm_cache_rejected_sparse", 1)
                return False
        return True

    return check


def salvage_object(content: str, lists: Sequence[str] = (), objects: Sequence[str] = (),
                   strings: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
    """
    Дописанное из оборванного ответа (DRAWING_ASK_SALVAGE): целые элементы
    списков `lists`, целые пары «графа: значение» словарей `objects` и
    законченные строки `strings`. None — спасти нечего.
    """
    data: Dict[str, Any] = {}
    for key in strings:
        match = re.search(r'"%s"\s*:\s*("(?:[^"\\]|\\.)*")' % re.escape(key), content or "")
        if match:
            try:
                data[key] = json.loads(match.group(1))
            except ValueError:
                pass
    for key in lists:
        items = salvage_list(content or "", key)
        if items:
            data[key] = items
    for key in objects:
        pairs = salvage_pairs(content or "", key)
        if pairs:
            data[key] = pairs
    return data or None


def salvage_pairs(content: str, key: str) -> Dict[str, Any]:
    """Целые пары словаря `key` из оборванного ответа `{"key": {"a": "1", "b": "2`."""
    marker = content.find(f'"{key}"')
    if marker == -1:
        return {}
    index = content.find("{", marker)
    if index == -1 or content[marker + len(key) + 2:index].strip(" \t\r\n:"):
        return {}
    decoder = json.JSONDecoder()
    try:
        whole, _ = decoder.raw_decode(content, index)
        return whole if isinstance(whole, dict) else {}
    except ValueError:
        pass
    pairs: Dict[str, Any] = {}
    index += 1
    while index < len(content):
        while index < len(content) and (content[index].isspace() or content[index] == ","):
            index += 1
        try:
            name, index = decoder.raw_decode(content, index)
            while index < len(content) and content[index].isspace():
                index += 1
            if index >= len(content) or content[index] != ":" or not isinstance(name, str):
                break
            index += 1
            while index < len(content) and content[index].isspace():
                index += 1
            value, index = decoder.raw_decode(content, index)
        except ValueError:
            break
        pairs[name] = value
    return pairs


def cache_put(key: str, answer: Tuple[str, Optional[str]]) -> None:
    """Записать ответ (см. `_write_answer`)."""
    if not settings.VLM_RESPONSE_CACHE:
        return
    _write_answer(_cache_dir() / key[:2] / f"{key}.json", key, answer)


# Отложенные отказы (VLM_SAME_REQUEST_ONCE): оборванный или зациклившийся
# ответ ограждённого прохода листа, который повтор того же запроса
# воспроизведёт. Лежат рядом с кэшем под своим расширением: в кэш они не
# попадают, и отчёт по кэшу (`tools/vlm_cache_guard_report.py`, *.json) их
# не считает. Только при температуре 0: иначе повтор вправе ответить иначе.
def _keeps_rejected() -> bool:
    return bool(settings.VLM_RESPONSE_CACHE and settings.VLM_SAME_REQUEST_ONCE
                and not settings.QWEN_TEMPERATURE)


def rejected_get(key: str) -> Optional[Tuple[str, Optional[str]]]:
    if not _keeps_rejected():
        return None
    answer = _read_answer(_cache_dir() / key[:2] / f"{key}.rejected")
    if answer is not None:
        logger.info("Отказ модели на этот же запрос уже был (%s): вызов не повторяется", key[:12])
    return answer


def rejected_put(key: str, answer: Tuple[str, Optional[str]]) -> None:
    if not _keeps_rejected():
        return
    _write_answer(_cache_dir() / key[:2] / f"{key}.rejected", key, answer)


def _read_answer(path: Path) -> Optional[Tuple[str, Optional[str]]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        content = data["content"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(content, str):
        return None
    finish = data.get("finish")
    return content, finish if isinstance(finish, str) else None


def _write_answer(path: Path, key: str, answer: Tuple[str, Optional[str]]) -> None:
    """
    Запись идёт во временный файл рядом и переименованием: два воркера
    пишут в один том, и половина файла, прочитанная третьим, стала бы
    молчаливым промахом с мусором вместо ответа.

    Временный файл у каждого писателя свой (mkstemp), а не по номеру
    процесса: потоки одного процесса пишут один ключ одновременно, и общий
    временный файл одного переписывал бы и уносил запись другого.
    """
    content, finish = answer
    tmp: Optional[str] = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{key}.", suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(
                json.dumps({"content": content, "finish": finish}, ensure_ascii=False)
            )
        os.replace(tmp, path)
        tmp = None
    except OSError as exc:
        logger.warning("Ответ модели не записан в кэш: %s", exc)
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass


class _Flight:
    """Запрос, который уже задан модели в этом процессе, и его ответ."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.answer: Optional[Tuple[str, Optional[str]]] = None


# Запросы в полёте по ключу кэша (VLM_SAME_REQUEST_ONCE).
_flights_lock = threading.Lock()
_flights: Dict[str, _Flight] = {}


def _join_flight(key: str) -> Tuple[_Flight, bool]:
    """Полёт этого запроса и правда ли, что задаёт его этот поток (первый)."""
    with _flights_lock:
        flight = _flights.get(key)
        if flight is not None:
            return flight, False
        flight = _flights[key] = _Flight()
        return flight, True


def _land_flight(key: str, flight: _Flight) -> None:
    with _flights_lock:
        if _flights.get(key) is flight:
            del _flights[key]
    flight.done.set()


# Категории полей чертежа, которые модель имеет право назвать. Всё прочее
# сводится к правилам разбора: выдуманная категория в индекс не попадает.
CATEGORIES = (
    "size", "tolerance", "roughness", "thread", "radius",
    "material", "title_block", "callout", "position", "note",
)

_SYSTEM = (
    "Ты читаешь машиностроительные чертежи, оформленные по ЕСКД (ГОСТ). "
    "Ты извлекаешь то, что написано на листе, и никогда не досочиняешь "
    "недостающее. Если надпись не читается — ты её пропускаешь. "
    "Ответ — только JSON, без пояснений и без markdown."
)

# Правило повторов прохода «лист целиком» и его замена (DRAWING_KEEP_REPEATS).
_NO_REPEATS_RULE = "Не повторяй одну надпись дважды и не выдумывай надписей, которых нет."
_KEEP_REPEATS_RULE = (
    "Надпись, которая стоит на листе в нескольких местах, пиши столько раз, сколько она "
    "стоит, каждую со своим местом; одну надпись в одном месте дважды не пиши. "
    "Не выдумывай надписей, которых нет."
)

_SHEET_PROMPT = """Прочитай чертёж и верни JSON:

{{"sheet_type": "detail|assembly|scheme|unknown",
  "annotations": [
    {{"category": "<одна из: {categories}>",
      "value": "надпись как на листе",
      "bbox": [x1, y1, x2, y2]}}
  ]}}

Правила:
- bbox — доли стороны листа от 0 до 1, порядок: лево, верх, право, низ.
- Знак диаметра пиши как ⌀, допуск как ±, шероховатость как Ra/Rz.
- Размер, посадку и допуск пиши одной надписью, как на листе: «⌀44H7», «20±0,1».
- position — номер позиции у выноски на сборочном чертеже.
- title_block — надписи основной надписи (штампа).
- Служебные графы бланка («Инв. № подл.», «Взам. инв. №», «Подп. и дата») пропускай.
- Не повторяй одну надпись дважды и не выдумывай надписей, которых нет.{hint}
"""

# Тот же проход в сжатом виде (DRAWING_SHEET_COMPACT_JSON). Надпись —
# массив `[код, надпись, x1, y1, x2, y2]` вместо объекта с тремя именами
# полей, рамка — целые тысячные доли вместо дробей с плавающей точкой: на
# листе в сотню надписей это заметная доля ответа модели, а проход «лист
# целиком» — две трети всего времени модели на чертежах. Разбор переводит
# ответ в те же объекты `{category, value, bbox}`, дальше ничего не
# меняется. Список остаётся под ключом `annotations`, чтобы спасение
# оборванного ответа (`salvage_list`) работало и здесь.
_COMPACT_CODES = {
    "s": "size", "t": "tolerance", "r": "roughness", "th": "thread", "rd": "radius",
    "m": "material", "tb": "title_block", "c": "callout", "p": "position", "n": "note",
}
_COMPACT_LEGEND = (
    "s — размер, t — допуск, r — шероховатость, th — резьба, rd — радиус, "
    "m — материал, tb — основная надпись (штамп), c — надпись у выноски, "
    "p — номер позиции у выноски, n — примечание"
)

# Содержание листа без рамок (DRAWING_SHEET_CONTENT_PASS, карточка B): на
# рамки уходило ~77 из ~87 токенов надписи, и модель перечисляла меньше
# надписей, когда должна была их ещё и разместить (59 против 83 на листе
# крышки). Место надписи берётся у прохода с рамками.
_CONTENT_PROMPT = """Прочитай чертёж и перечисли все надписи листа. Верни JSON:

{{"sheet_type": "detail|assembly|scheme|unknown",
  "annotations": [["<код>", "надпись как на листе"]]}}

Коды: {codes}.

Правила:
- Порядок — как читают лист: сверху вниз, слева направо; основная надпись (штамп) — в конце.
- Одинаковые надписи в разных местах листа перечисляй столько раз, сколько они стоят.
- Знак диаметра пиши как ⌀, допуск как ±, шероховатость как Ra/Rz.
- Размер, посадку и допуск пиши одной надписью, как на листе: «⌀44H7», «20±0,1».
- Пункт технических требований — одной надписью целиком, с номером.
- Служебные графы бланка («Инв. № подл.», «Взам. инв. №», «Подп. и дата») пропускай.
- Не выдумывай надписей, которых нет.
"""

# Плитка листа в родном разрешении (DRAWING_NATIVE_TILES): тот же короткий
# ответ, что у содержания листа, но про часть листа. Место надписи — сама
# плитка, поэтому рамок не просим.
_TILE_PROMPT = """На картинке — часть листа чертежа в полном разрешении. Перечисли все
надписи, которые на ней видны. Верни JSON:

{{"sheet_type": "detail|assembly|scheme|unknown",
  "annotations": [["<код>", "надпись как на листе"]]}}

Коды: {codes}.

Правила:
- Порядок — как читают: сверху вниз, слева направо.
- Одинаковые надписи в разных местах перечисляй столько раз, сколько они стоят.
- Знак диаметра пиши как ⌀, допуск как ±, шероховатость как Ra/Rz.
- Размер, посадку и допуск пиши одной надписью, как на листе: «⌀44H7», «20±0,1».
- Пункт технических требований — одной надписью целиком, с номером.
- Надпись, которую режет край картинки, пиши так, как она видна, не достраивай.
- Служебные графы бланка («Инв. № подл.», «Взам. инв. №», «Подп. и дата») пропускай.
- Не выдумывай надписей, которых нет.
"""

_SHEET_PROMPT_COMPACT = """Прочитай чертёж и верни JSON:

{{"sheet_type": "detail|assembly|scheme|unknown",
  "annotations": [
    ["<код>", "надпись как на листе", x1, y1, x2, y2]
  ]}}

Коды: {codes}.

Правила:
- x1, y1, x2, y2 — целые тысячные доли стороны листа от 0 до 1000, порядок: лево, верх, право, низ.
- Знак диаметра пиши как ⌀, допуск как ±, шероховатость как Ra/Rz.
- Размер, посадку и допуск пиши одной надписью, как на листе: «⌀44H7», «20±0,1».
- p — номер позиции у выноски на сборочном чертеже.
- tb — надписи основной надписи (штампа).
- Служебные графы бланка («Инв. № подл.», «Взам. инв. №», «Подп. и дата») пропускай.
- Не повторяй одну надпись дважды и не выдумывай надписей, которых нет.{hint}
"""

_TITLE_BLOCK_PROMPT = """На картинке — основная надпись (штамп) чертежа, вырезанная с листа.
Верни JSON:

{"fields": {"<название графы>": "<значение>"},
 "rows": [["<ячейка>", "..."]]}

Правила:
- fields — только заполненные графы: наименование, обозначение, материал,
  масштаб, масса, лист, листов, литера, организация, разработал, проверил.
- rows — та же таблица построчно, как она нарисована.
- Пустые графы пропускай, ничего не додумывай.
"""

# Отдельный проход по штампу (DRAWING_TITLE_BLOCK_PASS). Отличия от
# `_TITLE_BLOCK_PROMPT` — ровно те, на которых терялись данные: перечислены
# все графы ГОСТ 2.104, включая подписи, даты и боковые, рукописное
# помечается отдельно, а обозначение требуется со всеми точками. Старый
# промпт прямо велел пропускать служебные графы бланка — именно там лежат
# «Инв. № подл.» и «Перв. примен.».
_TITLE_BLOCK_FIELDS_PROMPT = """На картинке — основная надпись (штамп) чертежа по ГОСТ 2.104
с прилегающими графами, вырезанная с листа. Верни JSON:

{"fields": {"<название графы>": "<значение как на листе>"},
 "handwritten": ["<название графы, заполненной от руки>"],
 "rows": [["<ячейка>", "..."]]}

Правила:
- fields — все заполненные графы. Названия граф пиши ровно так:
  «Обозначение», «Наименование», «Материал», «Масса», «Масштаб», «Лист»,
  «Листов», «Литера», «Организация», «Разраб.», «Пров.», «Т.контр.»,
  «Н.контр.», «Утв.», «Формат», «Изм.», «Инв. № подл.», «Инв. № дубл.»,
  «Взам. инв. №», «Перв. примен.», «Справ. №», «Подп. и дата».
- Графы подписантов («Разраб.», «Пров.», «Т.контр.», «Н.контр.», «Утв.») —
  это фамилия в графе, без даты. Даты собери в «Подп. и дата» через «; ».
- «Изм.» — строки графы изменений целиком: «2 Нов. ТАДУ.409-23».
- Боковые графы читай обязательно: «Инв. № подл.» («инв. № 1085-02» ->
  «1085-02»), «Взам. инв. №», «Инв. № дубл.», «Перв. примен.», «Справ. №».
  Они бывают повёрнуты на 90°. Пропускать их нельзя.
- handwritten — названия тех граф, значение которых дописано от руки
  (даты, инвентарные номера, номера извещений). Рукописную закорючку без
  читаемого текста не возвращай, но рукописные цифры и буквы возвращай.
- Обозначение переписывай со всеми точками и пробелами:
  «ТАДУ 421451.001 СБ», а не «ТАДУ 421451001 СБ»; код документа пиши
  кириллицей: «СБ», «ТЗ», «ГЧ», а не «C6», «73».
- rows — та же таблица построчно, как она нарисована.
- Пустые графы пропускай, ничего не додумывай.
"""

_SIDE_COLUMN_PROMPT = """На картинке — колонка дополнительных граф у левого поля чертежа
(ГОСТ 2.104): «Перв. примен.», «Справ. №», «Инв. № подл.», «Подп. и дата»,
«Взам. инв. №», «Инв. № дубл.». Надписи в ней повёрнуты. Верни JSON:

{"fields": {"<название графы>": "<значение как на листе>"},
 "handwritten": ["<название графы, заполненной от руки>"]}

Правила:
- Возвращай только заполненные графы и только их значения: «Инв. № подл.»
  со значением «1085-02», а не с самим названием графы.
- Инвентарные номера и даты здесь почти всегда дописаны от руки — такие
  графы перечисли в handwritten.
- Обозначение в «Перв. примен.» переписывай со всеми точками.
- Ничего не додумывай; пустую графу пропускай.
"""

_TABLE_PROMPT = """На картинке — таблица, вырезанная с листа чертежа
(спецификация, таблица составных частей или ведомость). Верни JSON:

{"title": "<заголовок таблицы или пустая строка>",
 "headers": ["<шапка по колонкам>"],
 "rows": [["<ячейка>", "..."]]}

Правила:
- Число колонок в каждой строке равно числу колонок шапки.
- Пустая ячейка — пустая строка.
- Читай только то, что написано; порядок строк сохраняй.
"""


# Спецификация ЕСКД (TABLE_VLM_ESKD_SPEC): графы формы 1 ГОСТ 2.106 и
# правила, которые общая подсказка таблицы не задаёт: многострочное
# наименование — одна ячейка, раздел — строка, буквы — как на листе.
_SPEC_TABLE_PROMPT = """На картинке — лист спецификации ЕСКД (ГОСТ 2.106). Верни JSON:

{"title": "",
 "headers": ["Формат", "Зона", "Поз.", "Обозначение", "Наименование", "Кол.", "Примечание"],
 "rows": [["<формат>", "<зона>", "<поз.>", "<обозначение>", "<наименование>", "<кол.>", "<примечание>"]]}

Правила:
- Ровно 7 ячеек в каждой строке, пустая ячейка — пустая строка.
- Заголовок раздела («Документация», «Сборочные единицы», «Детали»,
  «Стандартные изделия», «Прочие изделия», «Комплекты») — отдельная строка,
  текст в ячейке «Наименование».
- Наименование или примечание на нескольких строках листа — одна ячейка
  одной позиции (строки через пробел); строка листа без номера позиции,
  которая продолжает наименование, отдельной строкой не выводится.
- Не пропускай ни одной позиции, даже с длинным наименованием.
- Буквы переписывай в том алфавите, в котором они написаны: русские слова
  кириллицей, латинские обозначения («DIN», тип «k») — латиницей.
- Основную надпись (штамп) внизу листа и графы слева не переписывай.
- Читай только то, что написано; порядок строк сохраняй.
"""


_TRANSCRIBE_PROMPT = """Перепиши весь текст, который есть на листе. Верни JSON:

{"lines": ["<строка текста как на листе>", "..."]}

Правила:
- Читай всё: основную надпись (штамп) со всеми графами и фамилиями,
  обозначение и наименование, лист и листов, масштаб, массу, литеру,
  строки изменений (изм., лист, № докум., дата), боковые графы
  («Инв. № подл.», «Подп. и дата», «Перв. примен.» и их значения),
  обозначение в верхнем углу (оно бывает перевёрнуто на 180°),
  технические требования и характеристики, примечания, заголовки видов,
  разрезов и рисунков, надписи у выносок, размеры, таблицы построчно,
  надписи на изображённых табличках и бирках, «Копировал», «Формат».
- Одна строка листа — один элемент lines, в порядке чтения: сверху вниз,
  слева направо. Строку таблицы пиши одной строкой, ячейки через « | ».
- Пиши как на листе: буквы, цифры, знаки ⌀ ± ° и индексы допусков,
  знак допуска (+ или −) ставь тот, что на листе.
- Обозначения переписывай со всеми точками и пробелами: «ТАДУ 421451.001 СБ»,
  а не «ТАДУ 421451001 СБ».
- Латиницу пиши латиницей, кириллицу кириллицей: коды KKS («30KUA70AX001»),
  марки и английские надписи не переводи в кириллицу.
- Рукописную подпись без читаемого текста пропускай. Ничего не додумывай.
"""


# Дочитывание спорных надписей вырезками (`DRAWING_DISPUTED_REREAD`).
_VALUES_PROMPT = """На картинке {count} пронумерованных вырезок с чертежа: номер — слева в рамке,
справа — одна надпись (размер, допуск, резьба, шероховатость или графа штампа).
Перепиши надпись каждой вырезки символ в символ и верни JSON:

{{"values": [{{"n": 1, "text": "надпись как на вырезке"}}]}}

Правила:
- Знак отклонения — ровно тот, что напечатан: «+», «−» или «±». Верхнее и
  нижнее отклонения пиши сразу за размером, верхнее первым, каждое со своим
  знаком: «⌀18+0,25+0,10», «40−0,25», «⌀4,5+0,2».
- Десятичную запятую не теряй и не добавляй: «M18x1,5», «1,5*», «1349».
- Знак диаметра — «⌀», градусы — «°», справочная звёздочка — «*».
- Буквы — как напечатаны, кириллицей: «Э» не путай с «З» и цифрой «3»,
  «п» — с латинской «n».
- Если на вырезке надписи нет или она не читается — пропусти этот номер.
"""

# Знак общей шероховатости в правом верхнем углу листа
# (`DRAWING_CORNER_ROUGHNESS`): проход листа целиком его не читает — знак
# мелкий и стоит вне видов.
_CORNER_ROUGHNESS_PROMPT = """На картинке — правый верхний угол чертежа детали.
Найди знак общей шероховатости поверхностей (галочка √ с числом, например
«√Ra 6,3 (√)») и верни JSON:

{"value": "Ra 6,3", "check_mark": true, "unsure": false}

Правила:
- value — только параметр и число: «Ra 6,3», «Rz 20». Десятичную запятую не теряй.
- check_mark — true, если после числа в скобках стоит знак «(√)».
- Знака нет, это не шероховатость или ты не уверен — верни {"value": "", "unsure": true}.
"""

# Графы поля подшивки и графа 26 (`DRAWING_MARGIN_COLUMNS`): повёрнутый текст
# проход листа не читает, а «Инв. № подл.» приходил одним хвостом «05».
# Ключи графы — внутренние имена: у двух граф «Подп. и дата» подпись одна.
_MARGIN_COLUMNS_PROMPT = """На картинке две части чертежа по ЕСКД (ГОСТ 2.104).
Сверху — полоса граф у левого поля, уже повёрнутая под чтение. Слева направо:
inventory «Инв. № подл.», signed_date «Подп. и дата», replaced_inventory
«Взам. инв. №», inventory_dup «Инв. № дубл.», signed_date_dup «Подп. и дата»,
затем пустое место, затем reference «Справ. №» и first_use «Перв. примен.».
Снизу — графа с обозначением документа из левого верхнего угла рамки.
Верни JSON:

{"columns": {"inventory": {"value": "", "handwritten": false},
             "signed_date": {"value": "", "handwritten": false},
             "replaced_inventory": {"value": "", "handwritten": false},
             "inventory_dup": {"value": "", "handwritten": false},
             "signed_date_dup": {"value": "", "handwritten": false},
             "reference": {"value": "", "handwritten": false},
             "first_use": {"value": "", "handwritten": false}},
 "top_designation": ""}

Правила:
- value — только то, что вписано в графу, целиком: «1012-05», а не «05»;
  название графы значением не является.
- Пустая графа — пустая строка. Ничего не додумывай.
- handwritten — true, если значение вписано от руки.
- top_designation — обозначение из нижней части картинки со всеми точками;
  нет его или не читается — пустая строка.
"""

# Знак отклонения и справочная звёздочка (`DRAWING_DIMENSION_FIDELITY`).
# В транскрипции листа «30±10*» приходило как «30+10*», а на вырезке вида
# знак был верный: модель подменяет «±» на «+» сама, и правится это запросом.
_SIGN_RULE = """- Знак отклонения переписывай ровно тот, что стоит на листе: «±» — это «±»,
  а не «+»; «−» — это «−», а не «+». Симметричное отклонение пиши одним
  знаком «±»: «30±10», «⌀4,5±1».
- Звёздочку справочного размера не теряй: «30±10*», «(Y+12)*».
"""

# Мелкий шрифт штампа и выносок (`DRAWING_DIMENSION_FIDELITY`). На проде
# «Ербасов» прочитано как «Ервасов», «Бажко» — как «Бахко», «Н1-ИНп» — как
# «H1-ИНн»: ошибка в одной букве, которую не выправит ни словарь (фамилии
# в нём нет), ни правило (прочтений у буквы два). Поэтому вырезка штампа
# увеличивается, а в запрос добавляется правило про эти буквы.
_CAREFUL_LETTERS_RULE = """- Фамилии в графах штампа читай по буквам и не подбирай похожее слово.
  В шрифте по ГОСТ 2.304 путаются «б» и «в», «ж» и «х», «н» и «п»,
  «и» и «н»: «Ербасов», а не «Ервасов»; «Бажко», а не «Бахко».
- Обозначение сварного шва пиши кириллицей и целиком: «Н1-ИНп», «У4-ИНп»,
  «Т1-ИНп» — не «H1-ИНн» и не «T1-ИНн».
"""

_SMALL_PRINT_RULE = """- Запятую в десятичной дроби не теряй: «M20x1,5», «Rz 3,2», «⌀8,5» — а не
  «M20x15», «Rz 32», «⌀85». Предельные отклонения, написанные мелко справа
  вверху и внизу от размера, пиши полностью, со знаком и запятой: «12+0,8»,
  «40−0,25», «⌀16(+0,018/−0,007)».
"""

@dataclass
class SheetReading:
    """
    Прочитанный лист: надписи и род чертежа. `cut` — ответ модели оборвался
    на потолке токенов, и список надписей неполон. `tiles` — сколько частей
    листа прочитано сверх самого листа (DRAWING_SHEET_TILES), `failed` —
    части листа (доли стороны), надписи которых прочитать не удалось,
    `lost` — сколько элементов списка не удалось превратить в надпись.
    """

    sheet_type: str = "unknown"
    annotations: List[Dict[str, Any]] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)
    cut: bool = False
    tiles: int = 0
    failed: List[List[float]] = field(default_factory=list)
    lost: int = 0
    # Почему ответ по листу отбракован (DRAWING_SHEET_GUARDED): REJECT_CUT,
    # REJECT_LOOP или REJECT_EMPTY; пусто — ответ принят.
    rejected: str = ""
    # Учёт плиток в родном разрешении (DRAWING_NATIVE_TILES): причина,
    # сетка, dpi, прочитано плиток, надписей плиток и добавлено без пары.
    native_tiles: Dict[str, Any] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        """
        Список надписей полон: либо ответ не обрывался, либо оборванный лист
        дочитан частями и все части прочитаны, и ни один элемент списка не
        пропал по виду. `cut` при этом остаётся правдой — она говорит, что
        ответ по листу целиком не поместился, и это видно в логе и в payload.
        """
        if self.failed or self.lost:
            return False
        return not (self.cut or self.rejected) or bool(self.tiles)


@dataclass
class Transcript:
    """
    Весь текст листа. `failed` — части листа (доли стороны: лево, верх,
    право, низ) и причина, по которой их текст не прочитан целиком.
    """

    lines: List[str]
    tiles: int = 0
    failed: List[Tuple[List[float], str]] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.failed


# Почему ответ прохода «лист целиком» отбракован (DRAWING_SHEET_GUARDED).
REJECT_CUT = "cut"        # упёрся в потолок токенов
REJECT_LOOP = "loop"      # модель зациклилась на одной надписи
REJECT_EMPTY = "empty"    # надписей нет, а текст на листе есть

# Зацикленный ответ: одно значение у большей доли надписей, чем эта, при
# списке не короче _LOOP_MIN_ITEMS. Порог — половина, а не треть: на малом
# листе «⌀6» у четырёх отверстий из двенадцати надписей — треть, и это
# настоящий лист.
_LOOP_SHARE = 0.5
_LOOP_MIN_ITEMS = 10
# Строк у MinerU в области таблицы, начиная с которых ответ модели из
# одной шапки — сбой чтения (DRAWING_SHEET_GUARDED, `read_table`).
_TABLE_EXPECT_MIN_ROWS = 5
# Строк текста на листе, при которых пустой ответ по надписям — сбой, а не
# пустой лист.
GUARD_MIN_TEXT_LINES = 5

# Причины, по которым часть листа не прочитана целиком.
TILE_CUT = "transcript_cut"            # ответ оборвался на потолке токенов
TILE_NOT_READ = "transcript_not_read"  # модель не ответила
TILE_NO_TIME = "time_budget"           # до срока задачи вызов не уложится


class QwenVisionClient:
    """HTTP-клиент к Qwen3-VL. Все методы возвращают `None` при неудаче."""

    def __init__(
        self,
        endpoint: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: Optional[int] = None,
        session: Optional[requests.Session] = None,
    ):
        self.endpoint = (endpoint if endpoint is not None else settings.QWEN_ENDPOINT) or ""
        self.endpoint = self.endpoint.rstrip("/")
        self.model = model or settings.QWEN_MODEL
        self.api_key = api_key if api_key is not None else settings.QWEN_API_KEY
        self.timeout = timeout or settings.QWEN_TIMEOUT
        self.retries = max(0, int(settings.QWEN_RETRIES))
        # Своя сессия — только если её передали снаружи (тесты, стенд).
        self.session = session or shared_session()

    # --------------------------------------------------------------- наружу
    @property
    def available(self) -> bool:
        """Адрес задан. Доступность самого хоста проверяется вызовом."""
        return bool(self.endpoint)

    def read_sheet(
        self, image, hint: str = "", until: Optional[float] = None, with_content: bool = True,
        native: Optional[Any] = None,
    ) -> Optional[SheetReading]:
        """
        Лист целиком (см. `_read_sheet_located`). С DRAWING_SHEET_CONTENT_PASS
        следом — содержание листа без рамок (`read_sheet_content`): короткий
        ответ «[код, надпись]» в родном разрешении; место каждой надписи —
        от прежнего прохода с рамками (`merge_content`).

        `native` — лист в родном разрешении (`native_tiles.NativeSheet`,
        DRAWING_NATIVE_TILES): мелкий для ужатия или плотный лист читается
        плитками, и они заменяют содержание листа (`with_tiles`). Плитки не
        прочитаны — дальше как без них.

        Содержание читается раз на лист: `with_content=False` — повторное
        чтение того же листа (DRAWING_CONSENSUS_READS). Вызов не начинается,
        если до `until` (часы `gpu_gate.budget_now()`) или до срока задачи
        меньше VLM_TIMEOUT: бюджет листа общий с частями прохода с рамками.
        """
        located = self._read_sheet_located(image, hint, until)
        if native is not None and with_content:
            from core.providers import native_tiles

            tiles = native_tiles.read(self, native, located, until)
            if tiles is not None:
                return with_tiles(tiles, located)
        if not settings.DRAWING_SHEET_CONTENT_PASS or not with_content:
            return located
        if not _time_for_call(until):
            logger.info("Содержание листа пропущено: бюджет листа исчерпан")
            return located
        content = self.read_sheet_content(image)
        if content is None:
            return located
        return merge_content(content, located)

    def read_sheet_content(self, image) -> Optional[SheetReading]:
        """
        Содержание листа без рамок (карточка B). Ответ под схемой с
        обязательными ключами: пустого «{}» под ней не бывает. Сторона
        картинки — DRAWING_SHEET_CONTENT_MAX_SIDE (A3 в 200 dpi — родная).
        """
        answer = self._ask_text(
            image, _CONTENT_PROMPT.format(codes=_COMPACT_LEGEND), settings.DRAWING_SHEET_CONTENT_MAX_SIDE,
            max_tokens=settings.DRAWING_SHEET_MAX_TOKENS, response_format=content_schema(),
        )
        if answer is None:
            return None
        data = extract_json(answer[0])
        if not isinstance(data, dict):
            logger.warning("Содержание листа: ответ не JSON (finish=%s)", answer[1])
            return None
        items = content_items(data.get("annotations"))
        sheet_type = str(data.get("sheet_type") or "unknown")
        if sheet_type not in ("detail", "assembly", "scheme", "unknown"):
            sheet_type = "unknown"
        return SheetReading(sheet_type=sheet_type, annotations=items, raw=data, cut=answer[1] == "length")

    def read_sheet_tile(self, image, max_side: int) -> Optional[SheetReading]:
        """
        Плитка листа в родном разрешении (DRAWING_NATIVE_TILES): надписи
        «[код, надпись]» без рамок под той же схемой, что у содержания листа.
        Оборванный ответ отдаёт дописанные надписи (`cut`), зацикленный — None.
        """
        answer = self._ask_text(
            image, _TILE_PROMPT.format(codes=_COMPACT_LEGEND), max_side,
            max_tokens=settings.DRAWING_NATIVE_TILES_MAX_TOKENS, response_format=content_schema(),
        )
        if answer is None:
            return None
        content, finish = answer
        cut = finish == "length"
        data = extract_json(content)
        if not isinstance(data, dict) or not isinstance(data.get("annotations"), list):
            salvaged = salvage_list(content, "annotations")
            if not salvaged:
                logger.warning("Плитка листа: ответ не JSON (finish=%s)", finish)
                return None
            data, cut = {"annotations": salvaged}, True
        if sheet_verdict(None, data["annotations"]) == REJECT_LOOP:
            logger.warning("Плитка листа: ответ зациклен, не берётся")
            return None
        sheet_type = str(data.get("sheet_type") or "unknown")
        if sheet_type not in ("detail", "assembly", "scheme", "unknown"):
            sheet_type = "unknown"
        return SheetReading(sheet_type=sheet_type, annotations=content_items(data["annotations"]), cut=cut)

    def _read_sheet_located(
        self, image, hint: str = "", until: Optional[float] = None,
    ) -> Optional[SheetReading]:
        """
        Лист целиком: надписи с их местами и род чертежа.

        Плотный лист не помещается в потолок ответа: JSON обрывается посреди
        списка надписей. С DRAWING_SHEET_TILES такой лист читается заново
        частями с перекрытием, а списки надписей сливаются без повторов.
        `until` — момент по часам `gpu_gate.budget_now()`, после которого
        части листа уже не читаются (бюджет листа DRAWING_TIME_BUDGET).
        """
        prompt = self._sheet_prompt(hint)
        if settings.DRAWING_SMALL_PRINT_CARE:
            image = enlarge_small(image, settings.DRAWING_SMALL_IMAGE_SIDE)
        if disputed_reread.needs_native_tiles(image):
            # Крупный лист (A1/A2) ужимается до QWEN_SHEET_MAX_SIDE так, что
            # мелкий шрифт не читается: плитки — сразу, без вызова по листу.
            return self._read_sheet_tiles(image, prompt, SheetReading(), until, native=True)
        whole = self._read_sheet_piece(image, prompt, whole_sheet=True)
        if whole is not None and settings.DRAWING_SHEET_GUARDED and whole.rejected:
            # Оборванный или зациклившийся ответ дочитывается частями всегда:
            # без этого лист остаётся с хвостом выдумки или без хвоста надписей.
            return self._read_sheet_tiles(image, prompt, whole, until)
        if whole is None or not whole.cut or not settings.DRAWING_SHEET_TILES:
            return whole
        return self._read_sheet_tiles(image, prompt, whole, until)

    def reread_sheet_by_tiles(
        self, image, whole: SheetReading, hint: str = "", until: Optional[float] = None,
    ) -> SheetReading:
        """
        Лист, ответ по которому отбракован уже после чтения (пустой при
        непустом тексте листа, DRAWING_SHEET_GUARDED), — частями.
        """
        prompt = self._sheet_prompt(hint)
        if settings.DRAWING_SMALL_PRINT_CARE:
            image = enlarge_small(image, settings.DRAWING_SMALL_IMAGE_SIDE)
        return self._read_sheet_tiles(image, prompt, whole, until)

    def _sheet_prompt(self, hint: str) -> str:
        """Запрос прохода «лист целиком». Один и тот же для листа и частей."""
        hint_rule = f"\n- Подсказка по разметке листа: {hint}" if hint else ""
        if settings.DRAWING_SHEET_COMPACT_JSON:
            prompt = _SHEET_PROMPT_COMPACT.format(codes=_COMPACT_LEGEND, hint=hint_rule)
        else:
            prompt = _SHEET_PROMPT.format(categories=", ".join(CATEGORIES), hint=hint_rule)
        if settings.DRAWING_KEEP_REPEATS:
            # Карточка D: «15±0,1» стоит на листе четырежды — четыре поля.
            prompt = prompt.replace(_NO_REPEATS_RULE, _KEEP_REPEATS_RULE)
        if settings.DRAWING_DIMENSION_FIDELITY:
            prompt += _SIGN_RULE + _CAREFUL_LETTERS_RULE
        if settings.DRAWING_SMALL_PRINT_CARE:
            prompt += _SMALL_PRINT_RULE
        return prompt

    @staticmethod
    def _sheet_max_tokens() -> Optional[int]:
        """
        Потолок ответа прохода «лист целиком». Без флага — общий
        QWEN_MAX_TOKENS, как и было.
        """
        if settings.DRAWING_SHEET_HIGH_TOKENS:
            return settings.DRAWING_SHEET_MAX_TOKENS
        return None

    def _read_sheet_piece(self, image, prompt: str, whole_sheet: bool = False) -> Optional[SheetReading]:
        """
        Лист или его часть одним вызовом. `cut` — ответ оборвался: модель
        упёрлась в потолок токенов или JSON не разобрался и надписи пришлось
        спасать из оборванного текста. `None` — ответа нет вовсе.
        `whole_sheet` — лист целиком, не часть: только его ответ сверяется
        со строками слоя распознавания перед кэшем (VLM_CACHE_VALIDATE).
        """
        if not self.available:
            logger.error("QWEN_ENDPOINT не задан — разбор чертежа невозможен")
            return None
        check = {"required": ("annotations",), "sheet": whole_sheet}
        if settings.DRAWING_SHEET_GUARDED:
            answer = self._ask_sheet_guarded(image, prompt, **check)
        else:
            answer = self._ask_text(image, prompt, settings.QWEN_SHEET_MAX_SIDE,
                                    self._sheet_max_tokens(), **check)
        if answer is None:
            return None
        content, finish = answer
        data = extract_json(content)
        cut = finish == "length"
        if data is None or not isinstance(data.get("annotations"), list):
            # Ответ оборван потолком токенов: целого объекта нет, и разбор
            # находил первый вложенный — одну надпись вместо всего листа.
            items = salvage_list(content, "annotations")
            if items:
                logger.warning("Ответ модели оборван: из списка %s спасено %d элементов",
                               "annotations", len(items))
                cut = True
                salvaged: Dict[str, Any] = {"annotations": items}
                kind = re.search(r'"sheet_type"\s*:\s*"([^"]*)"', content)
                if kind:
                    salvaged["sheet_type"] = kind.group(1)
                data = salvaged
        if data is None:
            logger.error("Модель вернула не-JSON (%d символов): %.200s", len(content), content)
            if settings.DRAWING_SHEET_GUARDED and finish == "length":
                # Весь потолок ушёл на ответ без единой надписи (на проде под
                # схемой — 12 тыс. токенов пробелов): это обрыв, и лист
                # дочитывается частями, а не теряется целиком.
                return SheetReading(cut=True, rejected=REJECT_CUT)
            return None
        annotations = data.get("annotations")
        if not isinstance(annotations, list):
            logger.warning("Модель вернула JSON без списка annotations")
            annotations = []
        readable, lost = as_annotations(annotations, compact=settings.DRAWING_SHEET_COMPACT_JSON)
        if lost:
            # Вид элемента называется в логе: каким именно он был, по
            # сохранённому ответу уже не узнать — сырые ответы модели нигде
            # не хранятся, и разбирать следующий такой случай придётся
            # отсюда.
            logger.warning(
                "Из списка annotations не прочитано %d элементов (%s): "
                "прочтения на листе не найдены",
                sum(lost.values()),
                ", ".join(f"{name} — {count}" for name, count in sorted(lost.items())),
            )
        reading = SheetReading(
            sheet_type=str(data.get("sheet_type") or "unknown"),
            annotations=[_with_fixed_grade(a) for a in readable],
            raw=data,
            cut=cut,
            lost=sum(lost.values()),
        )
        if settings.DRAWING_SHEET_GUARDED:
            reading.rejected = sheet_verdict(finish, annotations) or ""
            if reading.rejected == REJECT_LOOP:
                # Хвост цикла — выдумка: остаётся одно прочтение каждой надписи.
                reading.annotations = _first_of_each(reading.annotations)
            if reading.rejected:
                logger.warning("Ответ по листу отбракован (%s): надписей %d",
                               reading.rejected, len(annotations))
        return reading

    def _ask_sheet_guarded(self, image, prompt: str, required: Sequence[str] = (),
                           sheet: bool = False) -> Optional[Tuple[str, Optional[str]]]:
        """
        Вызов прохода «лист целиком» с оградой (DRAWING_SHEET_GUARDED):
        схема ответа, срок от потолка токенов, в кэш — только принятый ответ.
        Отказ vLLM принять схему — тот же вызов без схемы.
        """
        _rejection.status = None
        limit = self._sheet_max_tokens() or settings.QWEN_MAX_TOKENS
        timeout = max(int(self.timeout),
                      -(-int(limit) // max(1, int(settings.QWEN_MIN_TOKENS_PER_SECOND))))
        schema = (sheet_schema() if settings.DRAWING_SHEET_SCHEMA
                  and not settings.DRAWING_SHEET_COMPACT_JSON else None)
        guarded = {"accept": sheet_answer_accepted, "keep_rejected": sheet_answer_repeats,
                   "timeout": timeout, "read_timeout_retries": 1,
                   "required": required, "sheet": sheet}
        answer: Optional[Tuple[str, Optional[str]]] = None
        asked = False
        if schema is not None:
            answer = self._ask_text(image, prompt, settings.QWEN_SHEET_MAX_SIDE, limit,
                                    response_format=schema, **guarded)
            asked = answer is not None or not self._rejected_now()
            if not asked:
                logger.warning("Модель не приняла схему ответа листа: лист читается без схемы")
        if not asked:
            answer = self._ask_text(image, prompt, settings.QWEN_SHEET_MAX_SIDE, limit, **guarded)
        if settings.DRAWING_VLM_STABLE and answer is not None and _empty_answer(*answer):
            # Без рассуждения модель на плотном листе отвечает «{}» и при
            # повторе — тем же: лист терял все надписи с местами. Переспрос —
            # с рассуждением и прежним правилом повторов (DRAWING_KEEP_REPEATS
            # на таком листе тоже давал «{}»), как читал прежний разбор.
            logger.warning("Ответ по листу пуст: лист читается ещё раз с рассуждением модели")
            plain = prompt.replace(_KEEP_REPEATS_RULE, _NO_REPEATS_RULE)
            again = self._ask_text(image, plain, settings.QWEN_SHEET_MAX_SIDE, limit,
                                   think=True, **guarded)
            if again is not None and not _empty_answer(*again):
                return again
        return answer

    def _rejected_now(self) -> bool:
        """Последний вызов этого потока отклонён моделью как неверный запрос (4xx)."""
        return bool(getattr(_rejection, "status", None))

    def _read_sheet_tiles(
        self, image, prompt: str, whole: SheetReading, until: Optional[float],
        native: bool = False,
    ) -> Optional[SheetReading]:
        """
        Лист, ответ по которому оборвался, частями с перекрытием. Сетка та
        же, что у прохода «весь текст листа» (`tile_boxes`): часть листа
        меньше, надписей в ней меньше, и ответ по ней в потолок помещается.

        Деления вглубь нет: часть, которая тоже оборвалась, и часть, на
        которую не ответили или не осталось времени, записываются в `failed`
        — лист честно недочитан. Так цена ограничена четырьмя вызовами, а не
        растёт вчетверо на каждом уровне.
        """
        boxes = tile_boxes([0.0, 0.0, 1.0, 1.0], settings.DRAWING_SHEET_TILE_GRID,
                           settings.DRAWING_SHEET_TILE_OVERLAP)
        if native:
            logger.info("Лист ужат ниже порога читаемости: читается %d частями сразу", len(boxes))
        else:
            logger.warning(
                "Надписи листа не поместились в ответ (%d до обрыва): лист "
                "дочитывается %d частями", len(whole.annotations), len(boxes),
            )
        limit = threading.Semaphore(max(1, settings.DRAWING_TRANSCRIBE_TILE_PARALLEL))

        def read(part):
            # Срок проверяется после ожидания очереди: часть, дождавшаяся
            # места, не должна начинать вызов, на который времени уже нет.
            with limit:
                left = deadline.remaining()
                if left is not None and left < settings.VLM_TIMEOUT:
                    return None
                # Проверяется не «срок ещё не прошёл», а «вызов успеет
                # закончиться до срока». Иначе часть, допущенная за секунду
                # до срока, работает ещё до VLM_TIMEOUT и выносит проход
                # листа далеко за свою долю бюджета — а за ней у прохода
                # «весь текст листа» не остаётся времени на свои части, и
                # документ уходит человеку. Сам HTTP-таймаут ограничивает и
                # вызов, который vLLM выполняет не параллельно с другими, —
                # поэтому срез по одному VLM_TIMEOUT ограничивает всю
                # четвёрку частей, а не одну.
                if until is not None and gpu_gate.budget_now() + settings.VLM_TIMEOUT > until:
                    return None
                return self._read_sheet_piece(crop_box(image, part), prompt)

        # Срок задачи хранится в contextvars: потоку нужна копия контекста.
        with ThreadPoolExecutor(max_workers=len(boxes)) as pool:
            futures = [pool.submit(contextvars.copy_context().run, read, part) for part in boxes]
            answers = [future.result() for future in futures]

        parts: List[List[Dict[str, Any]]] = []
        failed: List[List[float]] = []
        kinds: List[str] = []
        read_count, lost = 0, 0
        for box, part in zip(boxes, answers):
            if part is None:
                failed.append([round(value, 4) for value in box])
                continue
            read_count += 1
            kinds.append(part.sheet_type)
            lost += part.lost
            parts.append([place_in_sheet(a, box) for a in part.annotations])
            if part.cut or part.rejected == REJECT_LOOP:
                failed.append([round(value, 4) for value in box])
        # Части идут первыми — они покрывают весь лист; надписи оборванного
        # ответа по листу добавляются, если такой надписи нет ни в одной
        # части (надпись на стыке, которую обе части прочитали кусками).
        merged = merge_annotations(parts + [whole.annotations])
        logger.info(
            "Надписи листа дочитаны частями: частей %d, не прочитано %d, надписей %d",
            read_count, len(failed), len(merged),
        )
        sheet_type = whole.sheet_type
        if native:
            # Вызова по листу не было: род чертежа — тот, что назвали части.
            known = [kind for kind in kinds if kind != "unknown"]
            sheet_type = max(set(known), key=known.count) if known else "unknown"
            if not read_count:
                return None
        return SheetReading(
            sheet_type=sheet_type,
            annotations=merged,
            raw=whole.raw,
            cut=whole.cut,
            tiles=read_count,
            failed=failed,
            # Непрочитанные по виду элементы листа дочитываются частями, а
            # вот такие же элементы самих частей дочитывать уже нечем.
            lost=lost,
            rejected=whole.rejected,
        )

    def read_title_block(self, image, max_side: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """
        Вырезанный штамп -> графы и та же таблица построчно. `max_side` —
        свой потолок стороны (DRAWING_STAMP_MAX_SIDE), без него —
        QWEN_REGION_MAX_SIDE.
        """
        prompt = _TITLE_BLOCK_PROMPT
        if settings.DRAWING_DIMENSION_FIDELITY:
            # Фамилии в штампе — мелкий рукописный шрифт: вырезка
            # увеличивается, как и вырезка вида с мелкими отклонениями.
            prompt += _CAREFUL_LETTERS_RULE
            image = enlarge_small(image, settings.DRAWING_SMALL_IMAGE_SIDE)
        data = self._ask(image, _single_form(prompt), max_side or settings.QWEN_REGION_MAX_SIDE,
                         required=("fields",), salvage=_STAMP_SALVAGE)
        if data is None:
            return None
        fields = data.get("fields")
        named = (
            {str(key): str(value) for key, value in fields.items() if value not in (None, "")}
            if isinstance(fields, dict) else {}
        )
        result = {"fields": named, "rows": _string_rows(data.get("rows"))}
        if data.get("cut") is True:
            result["cut"] = True
        return result

    def read_title_block_fields(self, image) -> Optional[Dict[str, Any]]:
        """
        Вырезка штампа в высоком разрешении -> графы с подписями,
        рукописные отдельно, та же таблица построчно
        (DRAWING_TITLE_BLOCK_PASS). Разбор — `title_block.parse`.

        Своя длинная сторона (`QWEN_TITLE_BLOCK_MAX_SIDE`) — не настройка
        «на всякий случай»: вырезка штампа A4 в 200 dpi после увеличения
        даёт около 2900 px, а `QWEN_REGION_MAX_SIDE` = 1600 ужимал её
        обратно, и увеличение не доезжало до модели вовсе. На ужатой
        вырезке и путаются фамилии и код документа. Тот же потолок обязан
        стоять и в `drawing_vision.crop`, иначе вырезку ужмут до отправки.
        """
        data = self._ask(image, _single_form(_careful(_TITLE_BLOCK_FIELDS_PROMPT)),
                         settings.QWEN_TITLE_BLOCK_MAX_SIDE,
                         required=("fields",), salvage=_STAMP_SALVAGE)
        if data is None:
            return None
        return _with_cut(title_block.parse(data), data)

    def read_side_column(self, image) -> Optional[Dict[str, Any]]:
        """Колонка дополнительных граф у левого поля -> графы и рукописные."""
        data = self._ask(image, _careful(_SIDE_COLUMN_PROMPT),
                         settings.QWEN_TITLE_BLOCK_MAX_SIDE,
                         required=("fields",), salvage=_STAMP_SALVAGE)
        if data is None:
            return None
        return _with_cut(title_block.parse(data), data)

    def read_table(self, image, expect_rows: int = 0,
                   max_side: Optional[int] = None, spec: bool = False) -> Optional[Dict[str, Any]]:
        """
        Вырезанная таблица -> заголовок, шапка и строки.

        `expect_rows` — строк у MinerU в той же области (DRAWING_SHEET_GUARDED):
        ответ, в котором строк меньше трети этого, — сбой чтения, а не
        таблица из шапки. Он не кэшируется, и таблица спрашивается ещё раз;
        берётся ответ, где строк больше. Без ограды вызов прежний.
        """
        if settings.DRAWING_SHEET_GUARDED and expect_rows >= _TABLE_EXPECT_MIN_ROWS:
            data = self._read_table_guarded(image, expect_rows, max_side)
        else:
            data = self._ask(image, _SPEC_TABLE_PROMPT if spec else _TABLE_PROMPT,
                             max_side or settings.QWEN_REGION_MAX_SIDE,
                             required=("rows",), salvage=_TABLE_SALVAGE)
        if data is None:
            return None
        headers = data.get("headers")
        result = {
            "title": str(data.get("title") or ""),
            "headers": [str(h) for h in headers] if isinstance(headers, list) else [],
            "rows": _string_rows(data.get("rows")),
        }
        if data.get("cut") is True:
            result["cut"] = True
        return result

    def _read_table_guarded(self, image, expect_rows: int,
                            max_side: Optional[int] = None) -> Optional[Dict[str, Any]]:
        def enough(content: str, finish: Optional[str]) -> bool:
            data = extract_json(content)
            rows = _string_rows(data.get("rows")) if isinstance(data, dict) else []
            return len(rows) * 3 >= expect_rows

        best: Optional[Dict[str, Any]] = None
        for _ in range(2):
            if not self.available:
                return None
            answer = self._ask_text(image, _TABLE_PROMPT, max_side or settings.QWEN_REGION_MAX_SIDE,
                                    accept=enough, required=("rows",))
            if answer is None:
                continue
            data = extract_json(answer[0])
            if not isinstance(data, dict):
                continue
            if best is None or len(_string_rows(data.get("rows"))) > len(_string_rows(best.get("rows"))):
                best = data
            if enough(*answer):
                break
            if settings.DRAWING_TABLE_NO_SAME_REASK and not settings.QWEN_TEMPERATURE:
                # При температуре 0 тот же запрос вернёт тот же ответ (замер
                # 17.11: 161 повтор на 251 проход, почти все впустую).
                logger.debug("Таблица листа короткая (строк %d при %d у MinerU): повтор того же запроса при "
                             "температуре 0 пропущен", len(_string_rows(data.get("rows"))), expect_rows)
                break
            logger.warning("Таблица листа прочитана не целиком (строк %d при %d у MinerU): спрашивается ещё раз",
                           len(_string_rows(data.get("rows"))), expect_rows)
        return best

    def read_values(self, image, count: int) -> Optional[Dict[int, str]]:
        """
        Картинка пронумерованных вырезок надписей (DRAWING_DISPUTED_REREAD)
        -> {номер: надпись символ в символ}. `None` — ответа нет.
        """
        data = self._ask(image, _VALUES_PROMPT.format(count=count),
                         settings.DRAWING_REREAD_MAX_SIDE, max_tokens=64 + 48 * count)
        if data is None:
            return None
        return disputed_reread.parse_values(data, count)

    def read_corner_roughness(self, image) -> Optional[Dict[str, Any]]:
        """
        Вырезка правого верхнего угла листа (DRAWING_CORNER_ROUGHNESS) ->
        ответ модели как есть; разбирает его `sense_rules.corner_roughness`.
        """
        return self._ask_short(image, _CORNER_ROUGHNESS_PROMPT, settings.DRAWING_REREAD_MAX_SIDE, max_tokens=64)

    def read_margin_columns(self, image) -> Optional[Dict[str, Any]]:
        """
        Полоса граф поля подшивки и графа 26 одной картинкой
        (DRAWING_MARGIN_COLUMNS) -> ответ модели как есть; разбирает его
        `margin_columns.parse`.
        """
        return self._ask_short(image, _careful(_MARGIN_COLUMNS_PROMPT),
                               settings.QWEN_TITLE_BLOCK_MAX_SIDE, max_tokens=320)

    def read_what_drawn(self, image, prompt: str) -> Optional[Dict[str, Any]]:
        """
        Лист целиком и пронумерованные величины (DRAWING_WHAT_DRAWN) ->
        ответ модели как есть; проверяет его `what_drawn.parse`. Один вызов,
        таймаут чтения не повторяется, как у прочих добавочных вызовов листа.
        """
        return self._ask_short(image, prompt, settings.QWEN_SHEET_MAX_SIDE,
                               max_tokens=settings.DRAWING_WHAT_DRAWN_MAX_TOKENS)

    def _ask_short(self, image, prompt: str, max_side: int, max_tokens: int) -> Optional[Dict[str, Any]]:
        """
        Короткий добавочный вызов листа (угол, графы поля подшивки). Бюджет
        листа резервирует под него один `VLM_TIMEOUT`, поэтому таймаут чтения
        не повторяется: второй такой же срок в резерв уже не входит. Место на
        видеокарте берётся, как у всех вызовов, в `_post_attempts`.
        """
        if not self.available:
            logger.error("QWEN_ENDPOINT не задан — разбор чертежа невозможен")
            return None
        answer = self._ask_text(image, prompt, max_side, max_tokens, read_timeout_retries=0)
        if answer is None:
            return None
        data = extract_json(answer[0])
        if data is None:
            logger.error("Модель вернула не-JSON (%d символов): %.200s", len(answer[0]), answer[0])
        return data

    def read_dimension_links(self, image, prompt: str, count: int) -> Optional[Dict[str, Any]]:
        """
        Лист с отмеченными величинами (DRAWING_DIMENSION_LINKS) -> ответ
        модели как есть; проверяет его `dimension_links.validate_vlm`.

        Ответ без списка `links` (на крышке 687000.001.001 модель вернула
        «{}») в кэш не пишется, а из кэша не берётся: иначе отказ модели
        замерзал бы, и переобработка листа повторяла бы его без вызова.
        """
        if not self.available:
            logger.error("QWEN_ENDPOINT не задан — разбор чертежа невозможен")
            return None
        answer = self._ask_text(image, prompt, settings.QWEN_SHEET_MAX_SIDE,
                                max_tokens=128 + 96 * count, accept=links_answer_accepted)
        if answer is None:
            return None
        data = extract_json(answer[0])
        if data is None:
            logger.error("Модель вернула не-JSON (%d символов): %.200s", len(answer[0]), answer[0])
        return data

    def verify_dimension_link(self, image, prompt: str) -> Optional[bool]:
        """
        Вырезка «надпись — предложенная цель» (DRAWING_DIMENSION_LINKS_VERIFY) ->
        True («да»), False («нет») или None (нет ответа или он не разобран).
        """
        if not self.available:
            return None
        answer = self._ask_text(image, prompt, settings.QWEN_REGION_MAX_SIDE, max_tokens=24)
        if answer is None:
            return None
        text = answer[0].lower()
        match = re.search(r'"answer"\s*:\s*"(да|нет)"', text)
        word = match.group(1) if match else ("да" if "да" in text and "нет" not in text
                                             else "нет" if "нет" in text and "да" not in text else None)
        return None if word is None else word == "да"

    def transcribe(self, image) -> Optional[List[str]]:
        """Весь текст листа строками: штамп, графы, примечания, таблицы."""
        data = self._ask(
            image, _transcribe_prompt(), settings.DRAWING_TRANSCRIBE_MAX_SIDE,
            max_tokens=settings.DRAWING_TRANSCRIBE_MAX_TOKENS,
            required=("lines",), salvage={"lists": ("lines",)},
        )
        if data is None:
            return None
        lines = data.get("lines")
        if not isinstance(lines, list):
            logger.warning("Модель вернула JSON без списка lines")
            return None
        return _clean_lines(lines)

    def transcribe_sheet(self, image, until: Optional[float] = None) -> Optional[Transcript]:
        """
        Весь текст листа с дочитыванием частями (DRAWING_TRANSCRIBE_TILES).

        Плотная схема не помещается в потолок ответа: JSON обрывается. Строки,
        которые модель успела вернуть, не выбрасываются, а лист читается
        заново частями с перекрытием; оборванная часть делится ещё раз.
        `None` — модель не ответила на лист вовсе. `until` — момент по часам
        `gpu_gate.budget_now()`, после которого части листа уже не читаются
        (бюджет листа DRAWING_TIME_BUDGET).
        """
        lines, cut = self._transcribe_piece(image)
        if lines is None:
            return None
        if not cut:
            return Transcript(lines=lines)
        logger.warning(
            "Текст листа не поместился в ответ (%d строк до обрыва): лист "
            "дочитывается частями", len(lines),
        )
        limit = threading.Semaphore(max(1, settings.DRAWING_TRANSCRIBE_TILE_PARALLEL))
        failed: List[Tuple[List[float], str]] = []
        parts, counted = self._read_tiles(image, [0.0, 0.0, 1.0, 1.0], 1, limit, failed, until)
        # Части идут первыми — они покрывают весь лист; строки оборванного
        # ответа добавляются, если их нет ни в одной части (строка на стыке,
        # которую обе части прочитали лишь кусками).
        merged = merge_lines(parts + [lines])
        logger.info(
            "Лист дочитан частями: частей %d, не прочитано %d, строк %d",
            counted, len(failed), len(merged),
        )
        return Transcript(lines=merged, tiles=counted, failed=failed)

    def read_regions(
        self, image, boxes: Sequence[Sequence[float]], until: Optional[float] = None,
    ) -> Tuple[List[List[str]], int]:
        """
        Строки каждой области листа (DRAWING_REGION_CROPS): вырезка читается
        тем же запросом, что и «весь текст листа». Область с пятым элементом
        `True` (строки стоят вертикально — размер вдоль вертикальной
        размерной линии, читается снизу вверх) поворачивается по часовой
        стрелке, чтобы текст встал ровно.
        Возвращает строки областей в порядке `boxes` и число непрочитанных
        областей (нет ответа или кончилось время листа `until` по часам
        `gpu_gate.budget_now()`).
        """
        limit = threading.Semaphore(max(1, settings.DRAWING_REGION_CROPS_PARALLEL))

        def read(box):
            with limit:
                left = deadline.remaining()
                if left is not None and left < settings.VLM_TIMEOUT:
                    return None
                if until is not None and gpu_gate.budget_now() > until:
                    return None
                part = crop_box(image, box[:4])
                if len(box) > 4 and box[4]:
                    part = part.rotate(-90, expand=True)
                lines, _cut = self._transcribe_piece(enlarge_small(part, 128))
                return lines

        if not boxes:
            return [], 0
        workers = max(1, min(len(boxes), settings.DRAWING_REGION_CROPS_PARALLEL))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(contextvars.copy_context().run, read, box) for box in boxes]
            answers = [future.result() for future in futures]
        return [lines for lines in answers if lines], sum(1 for lines in answers if lines is None)

    def _read_tiles(self, image, box, depth, limit, failed, until=None):
        """
        Часть листа `box` сеткой GRID x GRID. Возвращает списки строк частей
        в порядке чтения и число прочитанных частей. Оборванная часть
        делится дальше, пока не исчерпана глубина; на последнем уровне её
        строки сохраняются, а сама она записывается в `failed`.
        """
        boxes = tile_boxes(box, settings.DRAWING_TRANSCRIBE_TILE_GRID,
                           settings.DRAWING_TRANSCRIBE_TILE_OVERLAP)

        def read(part):
            # Срок проверяется после ожидания очереди: часть, дождавшаяся
            # места, не должна начинать вызов, на который времени уже нет.
            with limit:
                left = deadline.remaining()
                if left is not None and left < settings.VLM_TIMEOUT:
                    return None, TILE_NO_TIME
                if until is not None and gpu_gate.budget_now() > until:
                    return None, TILE_NO_TIME
                lines, cut = self._transcribe_piece(crop_box(image, part))
            if lines is None:
                return None, TILE_NOT_READ
            return lines, (TILE_CUT if cut else None)

        # Срок задачи хранится в contextvars: потоку нужна копия контекста.
        with ThreadPoolExecutor(max_workers=len(boxes)) as pool:
            futures = [pool.submit(contextvars.copy_context().run, read, part) for part in boxes]
            answers = [future.result() for future in futures]

        result: List[List[str]] = []
        counted = 0
        for part, (lines, problem) in zip(boxes, answers):
            counted += 1
            if problem == TILE_CUT and depth < settings.DRAWING_TRANSCRIBE_TILE_DEPTH:
                inner, inner_count = self._read_tiles(image, part, depth + 1, limit, failed, until)
                result.extend(inner)
                result.append(lines)
                counted += inner_count
                continue
            if problem is not None:
                failed.append(([round(value, 4) for value in part], problem))
            if lines:
                result.append(lines)
        return result, counted

    def _transcribe_piece(self, image) -> Tuple[Optional[List[str]], bool]:
        """
        Строки листа или его части и признак обрыва. Обрыв — ответ упёрся в
        потолок токенов или не разобрался как JSON; тогда возвращаются
        строки, которые модель успела закончить. `(None, False)` — ответа
        нет или он целый, но не того вида (без списка lines): делением листа
        такой ответ не исправить.
        """
        answer = self._ask_text(
            image, _transcribe_prompt(), settings.DRAWING_TRANSCRIBE_MAX_SIDE,
            max_tokens=settings.DRAWING_TRANSCRIBE_MAX_TOKENS, required=("lines",),
        )
        if answer is None:
            return None, False
        content, finish = answer
        data = extract_json(content)
        if data is not None and finish != "length":
            if not isinstance(data.get("lines"), list):
                logger.warning("Модель вернула JSON без списка lines")
                return None, False
            lines, cut = _clean_lines(data["lines"]), False
        else:
            lines, cut = salvage_lines(content), True
        # Целый ответ с длинным рядом номеров бывает и настоящим (ряд клемм
        # «X1:1» … «X1:48»): счётом он считается, только если ряд невероятно
        # длинный для листа; у оборванного ответа порог обычный.
        start = counting_run(lines, _COUNT_RUN if cut else _COUNT_RUN_WHOLE)
        if start is not None:
            # Модель сбилась на счёт («QF1», «QF2», … «QF1000»): хвост счёта —
            # выдумка, а не текст листа. Ответ считается оборванным на нём,
            # и часть листа дочитывается мельче.
            #
            # Сколько строк ряда оставить, решает его начало. Ряд, начавшийся со
            # своего начала, мог быть настоящим и сорваться на счёт по ходу: его
            # первые строки — скорее всего настоящие обозначения с листа, и они
            # остаются. Ряд, начавшийся с середины, выдуман целиком: проверено на
            # листе, где ряд шёл с «XT21» до «XT1131», а ни XT1, ни XT20 на листе
            # не было. Прежде и из такого ряда оставались первые тридцать строк,
            # и выдуманные обозначения попадали в текст чертежа, в индекс и в
            # цитаты: поиск по «XT34» приводил на лист, где его нет.
            keep = _COUNT_RUN if _run_starts_at_its_beginning(lines, start) else 0
            logger.warning("Модель сбилась на счёт с «%s»: %d строк отброшено",
                           lines[start], len(lines) - start - keep)
            return lines[:start + keep], True
        return lines, cut

    def health(self) -> bool:
        """Отвечает ли хост модели. Нужна для приёмки и для понятного лога."""
        if not self.available:
            return False
        try:
            response = self.session.get(f"{self._base()}/models", timeout=min(30, self.timeout))
            return response.status_code < 500
        except requests.RequestException as exc:
            logger.error("Qwen недоступен: %s", exc)
            return False

    # ----------------------------------------------------------- внутреннее
    def _ask(
        self, image, prompt: str, max_side: int, max_tokens: Optional[int] = None,
        required: Sequence[str] = (), salvage: Optional[Dict[str, Sequence[str]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Вызов, от которого ждут целый JSON-объект. Спасение оборванного
        списка живёт в `_read_sheet_piece`: оно нужно только проходу «лист
        целиком», и только там обрыв — это состояние, а не просто неудача.

        `required` — ключи, без которых ответ не пишется в кэш
        (VLM_CACHE_VALIDATE). `salvage` — что спасать из оборванного ответа
        (DRAWING_ASK_SALVAGE, `salvage_object`): спасённый ответ несёт
        `"cut": True`.
        """
        if not self.available:
            logger.error("QWEN_ENDPOINT не задан — разбор чертежа невозможен")
            return None
        accept = _non_empty if settings.DRAWING_VLM_STABLE else None
        answer = self._ask_text(image, prompt, max_side, max_tokens, accept=accept, required=required)
        if answer is not None and accept is not None and not accept(*answer):
            # Пустой объект «{}» — один токен, и на нём модель иногда
            # останавливается (карточка E): спросить ещё раз, один раз.
            # Тот же запрос при температуре 0 даёт тот же «{}»: переспрос —
            # с рассуждением, как читал прежний разбор.
            logger.warning("Модель ответила пустым объектом: вопрос задаётся ещё раз")
            answer = self._ask_text(image, prompt, max_side, max_tokens, accept=accept,
                                    required=required, think=True)
        if answer is None:
            return None
        content = answer[0]
        if settings.DRAWING_ASK_SALVAGE:
            return self._salvaged(answer, salvage or {})
        data = extract_json(content)
        if data is None:
            logger.error("Модель вернула не-JSON (%d символов): %.200s", len(content), content)
        return data

    @staticmethod
    def _salvaged(answer: Tuple[str, Optional[str]],
                  salvage: Dict[str, Sequence[str]]) -> Optional[Dict[str, Any]]:
        """
        Ответ с обрывом (DRAWING_ASK_SALVAGE, N-13): берётся только внешний
        объект; оборванный — дописанные элементы списков и пары словарей,
        с пометкой `"cut": True`. Вложенный объект за ответ не принимается.
        """
        content, finish = answer
        data = outer_json(content)
        if data is not None and finish != "length":
            return data
        salvaged = salvage_object(content, **salvage) if salvage else None
        if data is not None and finish == "length":
            # Объект закрыт, но ответ упёрся в потолок: он неполон.
            data = {**data, "cut": True}
        elif salvaged is not None:
            data = {**salvaged, "cut": True}
        if data is None:
            logger.error("Модель вернула не-JSON (%d символов, finish=%s): %.200s",
                         len(content), finish, content)
            return None
        logger.warning("Ответ модели оборван (finish=%s): спасено %s", finish,
                       ", ".join(f"{key} — {len(value)}" for key, value in data.items()
                                 if isinstance(value, (list, dict))) or "ничего")
        telemetry.add("parse.vlm_cut_salvaged", 1)
        return data

    def _ask_text(
        self, image, prompt: str, max_side: int, max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
        accept: Optional[Callable[[str, Optional[str]], bool]] = None,
        timeout: Optional[int] = None,
        read_timeout_retries: Optional[int] = None,
        keep_rejected: Optional[Callable[[str, Optional[str]], bool]] = None,
        required: Sequence[str] = (), sheet: bool = False, think: bool = False,
    ) -> Optional[Tuple[str, Optional[str]]]:
        """
        Текст ответа и finish_reason («length» — упёрся в потолок токенов).

        `think` — рассуждение модели не выключается и при DRAWING_VLM_STABLE:
        переспрос после пустого ответа (`_empty_answer`).

        С VLM_CACHE_VALIDATE в кэш пишется и из кэша берётся только ответ,
        прошедший `cache_check(required, sheet)`; отдаётся разбору ответ
        как и прежде.

        Только для ограждённого прохода листа (DRAWING_SHEET_GUARDED):
        `response_format` — схема ответа вместо свободного JSON; `accept` —
        проверка ответа: непринятый не пишется в кэш, а непринятый из кэша
        не берётся; `timeout` и `read_timeout_retries` — свой срок вызова и
        не больше стольких повторов таймаута чтения; `keep_rejected` —
        непринятый ответ, который повтор запроса воспроизведёт: с
        VLM_SAME_REQUEST_ONCE он откладывается и берётся вместо вызова.
        Без них вызов прежний.
        """
        if not self.available:
            logger.error("QWEN_ENDPOINT не задан — разбор чертежа невозможен")
            return None
        # Лист, чтение которого отменено (задача оборвалась, пока он шёл в
        # потоке), следующего вызова модели не делает.
        deadline.check_cancelled()
        encoded = encode_image(image, max_side)
        if not encoded:
            return None

        limit = max_tokens or settings.QWEN_MAX_TOKENS
        # Картинка встаёт в тело после подсчёта ключа: ключ берёт тело
        # целиком, а её байты — отдельно (см. cache_key).
        image_url: Dict[str, str] = {"url": ""}
        body = {
            "model": self.model,
            "temperature": settings.QWEN_TEMPERATURE,
            "max_tokens": limit,
            "response_format": response_format or {"type": "json_object"},
            **({} if think else _thinking_off()),
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": image_url},
                    {"type": "text", "text": prompt},
                ]},
            ],
        }
        key = cache_key(self._base(), body, encoded)
        image_url["url"] = encoded
        store = cache_check(required, sheet) if settings.VLM_CACHE_VALIDATE else None
        accept_cached = accept
        if store is not None:
            accept_cached = store if accept is None else (
                lambda content, finish: accept(content, finish) and store(content, finish))
        cached = cache_get(key)
        # Ключ прежней версии не знал формата ответа: под схемой (ограждённый
        # проход листа) старый ответ без схемы не берётся.
        # С DRAWING_VLM_STABLE рассуждение выключено, а записи прежней версии
        # сделаны с ним: под ключом нового запроса им не место.
        # С пространством имён (VLM_RESPONSE_CACHE_NAMESPACE) старые записи
        # не видны вовсе — и по ключу прежней версии тоже.
        if (cached is None and settings.VLM_CACHE_V1_FALLBACK and response_format is None
                and not settings.DRAWING_VLM_STABLE and not settings.VLM_RESPONSE_CACHE_NAMESPACE):
            # Временно (VLM_CACHE_V1_FALLBACK): промах по новому ключу
            # проверяется по ключу прежней версии. Тело запроса у неё было
            # из тех же полей, и все её записи сделаны одним сервером прода,
            # так что найденный ответ — ответ на этот же запрос. Он
            # переписывается под новый ключ и дальше берётся оттуда; старый
            # файл не трогается.
            cached = cache_get(cache_key_v1(self.model, limit, prompt, encoded))
            if cached is not None and (accept_cached is None or accept_cached(*cached)):
                cache_put(key, cached)
        if cached is not None and accept_cached is not None and not accept_cached(*cached):
            # Замороженный сбой прежнего разбора (пустой, зацикленный,
            # оборванный ответ): лист читается заново.
            logger.warning("Ответ модели из кэша (%s) отбракован: лист читается заново", key[:12])
            cached = None
        if cached is not None:
            return cached
        if not (settings.VLM_SAME_REQUEST_ONCE and settings.VLM_RESPONSE_CACHE):
            return self._answer(body, key, accept, keep_rejected, timeout, read_timeout_retries,
                                store)
        flight, first = _join_flight(key)
        if not first:
            # Такой же запрос уже в модели: ждать его ответа дешевле, чем
            # задать второй. Неудача первого не наследуется — спросить самим.
            flight.done.wait()
            deadline.check_cancelled()
            if flight.answer is not None:
                logger.info("Ответ модели взят у такого же запроса в полёте (%s)", key[:12])
                telemetry.add("parse.vlm_reused", 1)
                return flight.answer
            return self._answer(body, key, accept, keep_rejected, timeout, read_timeout_retries,
                                store)
        try:
            # Такой же запрос мог завершиться между чтением кэша и этой строкой.
            answer = cache_get(key)
            if answer is not None and accept_cached is not None and not accept_cached(*answer):
                answer = None
            if answer is None and keep_rejected is not None:
                answer = rejected_get(key)
                if answer is not None:
                    telemetry.add("parse.vlm_reused", 1)
            if answer is None:
                answer = self._answer(body, key, accept, keep_rejected, timeout, read_timeout_retries,
                                      store)
            flight.answer = answer
            return answer
        finally:
            _land_flight(key, flight)

    def _answer(
        self, body: Dict[str, Any], key: str,
        accept: Optional[Callable[[str, Optional[str]], bool]],
        keep_rejected: Optional[Callable[[str, Optional[str]], bool]],
        timeout: Optional[int], read_timeout_retries: Optional[int],
        store: Optional[Callable[[str, Optional[str]], bool]] = None,
    ) -> Optional[Tuple[str, Optional[str]]]:
        """
        Вызов модели и запись ответа: принятый — в кэш, отказ, который повтор
        воспроизведёт, — в сторону. `store` — проверка перед кэшем
        (VLM_CACHE_VALIDATE): не прошедший её ответ отдаётся, но не кэшируется.
        """
        extra: Dict[str, Any] = {}
        if timeout is not None:
            extra["timeout"] = timeout
        if read_timeout_retries is not None:
            extra["read_timeout_retries"] = read_timeout_retries
        payload = self._post(body, **extra)
        if payload is None:
            return None
        content = _content_of(payload)
        if content is None:
            return None
        answer = (content, _finish_of(payload))
        if accept is None or accept(*answer):
            if store is None or store(*answer):
                cache_put(key, answer)
            else:
                logger.warning("Ответ модели (%s, finish=%s) не прошёл проверку: в кэш не пишется",
                               key[:12], answer[1])
            return answer
        if keep_rejected is not None and keep_rejected(*answer):
            rejected_put(key, answer)
        if (settings.DRAWING_VLM_STABLE or settings.DRAWING_VLM_REJECTED_LOG
                or settings.DRAWING_VLM_REJECT_DETAILS):
            # Без флагов вызов прежний: отказ в лог не пишется.
            _log_rejected(key, answer)
        if settings.DRAWING_VLM_REJECT_DETAILS:
            self._note_rejected(key, answer)
        return answer

    # Не больше стольких отказов на клиента в payload: запись документа не раздувается.
    _REJECTED_KEEP = 20

    def _note_rejected(self, key: str, answer: Tuple[str, Optional[str]]) -> None:
        """
        Отказ — в список клиента (DRAWING_VLM_REJECT_DETAILS): клиент живёт
        один документ, и ветка чертежей кладёт список в payload
        (`core/sheet_text_route.attach_rejected`). Проходы листа идут в
        потоках — список под замком.
        """
        content, finish = answer
        with _rejected_lock:
            kept = self.__dict__.setdefault("rejected_answers", [])
            if len(kept) >= self._REJECTED_KEEP:
                return
            kept.append({"key": key[:12], "reason": reject_reason(content, finish),
                         "finish": finish, "length": len(content), "head": content[:500]})

    def _post(self, body: Dict[str, Any], **limits: Any) -> Optional[Dict[str, Any]]:
        """
        Один вызов модели вместе с повторами — и его учёт в таймингах
        документа: число вызовов, их суммарное время и число неудач. Без
        этого время ветки чертежей не делилось на ожидание модели и свою
        работу, и замер скорости шёл разбором логов. `limits` — свой срок
        вызова (`timeout`) и предел повторов таймаута чтения
        (`read_timeout_retries`) ограждённого прохода листа.
        """
        started = time.perf_counter()
        payload = self._post_attempts(body, **limits)
        telemetry.add("parse.vlm_calls", 1)
        telemetry.add("parse.vlm_call_ms_sum", (time.perf_counter() - started) * 1000)
        if payload is None:
            telemetry.add("parse.vlm_failed_calls", 1)
            return payload
        # Токены вызова (карточка T5): цена прохода меряется ими, а не
        # секундами — секунды зависят от соседей по видеокарте.
        usage = payload.get("usage")
        if isinstance(usage, dict):
            for name in ("prompt_tokens", "completion_tokens"):
                count = usage.get(name)
                if isinstance(count, (int, float)) and not isinstance(count, bool):
                    telemetry.add(f"parse.vlm_{name}", count)
        return payload

    def _post_attempts(
        self, body: Dict[str, Any], timeout: Optional[int] = None,
        read_timeout_retries: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Ответ модели текстом. Повторяется только то, что имеет смысл
        повторять: обрыв связи, таймаут и 5xx (vLLM отвечает так, пока
        грузит веса). Отказ 4xx — это неверный запрос или чужая модель,
        и повтор его не исправит.
        """
        _rejection.status = None
        timeout = timeout or self.timeout
        read_timeouts = 0
        if settings.DRAWING_ROBUST_PASSES:
            # Тот же запрос, не уложившийся в срок, повторяется не больше
            # одного раза (N-05): три попытки по 180 с не влезают в бюджет листа.
            read_timeout_retries = 1 if read_timeout_retries is None else min(1, read_timeout_retries)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self._base()}/chat/completions"
        priority = settings.QWEN_REQUEST_PRIORITY
        if settings.QWEN_REQUEST_PRIORITY_DEFERRED is not None and gpu_gate.is_deferred():
            # Вторая фаза чтения чертежей — свой приоритет (больше — позже).
            priority = settings.QWEN_REQUEST_PRIORITY_DEFERRED
        if priority is not None:
            # Ключ кэша уже посчитан (`_ask_text`): приоритет в него не входит,
            # и тело вызывающего не меняется.
            body = {**body, "priority": int(priority)}
        for attempt in range(self.retries + 1):
            last = attempt >= self.retries
            if attempt:
                deadline.check_cancelled()
            try:
                # Место на видеокарте — на одну попытку: пауза перед повтором
                # места не держит (GPU_GATE_ENABLED).
                # Срок — по остатку бюджета листа и срока задачи
                # (DRAWING_ROBUST_PASSES); без флага прежний.
                attempt_timeout = call_timeout(timeout)
                with gpu_gate.slot(gpu_gate.VLM, lease=attempt_timeout + 30):
                    response = self.session.post(
                        url, json=body, headers=headers, timeout=attempt_timeout
                    )
            except requests.RequestException as exc:
                if isinstance(exc, requests.ReadTimeout):
                    read_timeouts += 1
                    if read_timeout_retries is not None and read_timeouts > read_timeout_retries:
                        # Тот же запрос, дважды не уложившийся в срок от
                        # потолка токенов, третий раз не уложится тоже.
                        last = True
                self._log_attempt(exc, attempt, last)
                if last:
                    # Нет связи — отказ сервиса; таймаут чтения — свойство
                    # этого вызова (плотный лист), не сервиса
                    # (PARSE_REQUEUE_ON_OUTAGE).
                    if (isinstance(exc, requests.ConnectionError)
                            and not isinstance(exc, requests.ReadTimeout)):
                        outage.note_vlm(ok=False)
                    return None
                time.sleep(min(5.0, 1.0 * (attempt + 1)))
                continue

            if response.status_code >= 500:
                self._log_attempt(
                    f"{response.status_code} {response.text[:200]}", attempt, last
                )
                if last:
                    outage.note_vlm(ok=False)
                    return None
                time.sleep(min(5.0, 1.0 * (attempt + 1)))
                continue

            if response.status_code >= 400:
                logger.error(
                    "Qwen отклонил запрос: %d %s", response.status_code, response.text[:200]
                )
                _rejection.status = response.status_code
                return None

            try:
                payload = response.json()
            except ValueError as exc:
                logger.error("Qwen вернул не-JSON на уровне протокола: %s", exc)
                return None
            if not isinstance(payload, dict):
                logger.error("Qwen вернул ответ не того вида: %.200s", payload)
                return None
            outage.note_vlm(ok=True)
            return payload
        return None

    def _log_attempt(self, reason: Any, attempt: int, last: bool) -> None:
        logger.log(
            logging.ERROR if last else logging.WARNING,
            "Запрос к Qwen не удался (попытка %d из %d): %s",
            attempt + 1, self.retries + 1, reason,
        )

    def _base(self) -> str:
        """Адрес до /v1: в настройке допустимы обе записи."""
        if self.endpoint.endswith("/v1"):
            return self.endpoint
        return f"{self.endpoint}/v1"


# ===========================================================================
# Помощники
# ===========================================================================

# Марка стали или сварочной проволоки с молибденом на конце: «…Н11М3». Чертёжную
# тройку после «М» модель через раз пишет буквой «З» («Св-04Х19Н11МЗ») — по
# такой записи марку не найти.
_GRADE_M3 = re.compile(r"(\d{2}[ХXхx]\d{1,2}[НHнh]\d{1,2}[А-ЯA-Z0-9]*[МM])З(?![А-Яа-яA-Za-z0-9])")


# Что спасать из оборванного ответа штампа и таблицы (DRAWING_ASK_SALVAGE).
_STAMP_SALVAGE: Dict[str, Sequence[str]] = {"objects": ("fields",), "lists": ("handwritten", "rows")}
_TABLE_SALVAGE: Dict[str, Sequence[str]] = {"strings": ("title",), "lists": ("headers", "rows")}

# Строки промпта штампа про ту же таблицу построчно (DRAWING_STAMP_SINGLE_FORM).
_ROWS_SCHEMA = ',\n "rows": [["<ячейка>", "..."]]}'
_ROWS_RULE = "- rows — та же таблица построчно, как она нарисована.\n"


def _single_form(prompt: str) -> str:
    """
    Промпт штампа без второй формы ответа (DRAWING_STAMP_SINGLE_FORM, N-27):
    графы штампа просятся один раз, словарём `fields`, без `rows`.
    """
    if not settings.DRAWING_STAMP_SINGLE_FORM:
        return prompt
    return prompt.replace(_ROWS_SCHEMA, "}").replace(_ROWS_RULE, "")


def _with_cut(parsed: Optional[Dict[str, Any]], data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Пометка оборванного ответа (DRAWING_ASK_SALVAGE) — в разобранный штамп."""
    if parsed is not None and data.get("cut") is True:
        parsed = {**parsed, "cut": True}
    return parsed


def sheet_schema() -> Dict[str, Any]:
    """
    Схема ответа прохода «лист целиком» (DRAWING_SHEET_SCHEMA): категории
    списком, предел числа надписей и длины надписи. Свободный JSON допускал
    и пустой объект, и бесконечный список.
    """
    return {"type": "json_schema", "json_schema": {"name": "sheet", "schema": {
        "type": "object",
        "properties": {
            "sheet_type": {"type": "string", "enum": ["detail", "assembly", "scheme", "unknown"]},
            "annotations": {
                "type": "array",
                "maxItems": int(settings.DRAWING_SHEET_MAX_ITEMS),
                "items": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string", "enum": list(CATEGORIES)},
                        "value": {"type": "string",
                                  "maxLength": int(settings.DRAWING_SHEET_VALUE_MAX_CHARS)},
                        "bbox": {"type": "array", "items": {"type": "number"},
                                 "minItems": 4, "maxItems": 4},
                    },
                    "required": ["category", "value", "bbox"],
                },
            },
        },
        "required": ["sheet_type", "annotations"],
    }}}


def _item_value(item: Any) -> str:
    """Текст надписи из элемента ответа любого вида (объект, сжатый массив, строка)."""
    if isinstance(item, dict):
        value = item.get("value")
    elif isinstance(item, (list, tuple)) and len(item) > 1:
        value = item[1]
    else:
        value = item
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def sheet_verdict(finish: Optional[str], annotations: Sequence[Any]) -> Optional[str]:
    """
    Причина отбраковать ответ прохода «лист целиком» или None. Пустой ответ
    здесь не отбраковывается: пустым бывает и чистый лист, решает текст
    листа (`drawing_processor`, GUARD_MIN_TEXT_LINES).
    """
    if finish == "length":
        return REJECT_CUT
    values = [value for value in map(_item_value, annotations) if value]
    if len(values) >= _LOOP_MIN_ITEMS:
        top = max(values.count(value) for value in set(values))
        if top > _LOOP_SHARE * len(values):
            return REJECT_LOOP
    return None


def sheet_answer_accepted(content: str, finish: Optional[str]) -> bool:
    """
    Пишется ли ответ листа в кэш и берётся ли из кэша: не оборван, не
    зациклен и не пуст. Пустой ответ стоит десяток токенов, а замороженный в
    кэше пустой лист теряется при каждом следующем разборе.
    """
    annotations = _sheet_items(content)
    if not annotations:
        return False
    return sheet_verdict(finish, annotations) is None


def sheet_answer_repeats(content: str, finish: Optional[str]) -> bool:
    """
    Отказ по ответу листа, который повтор того же запроса воспроизведёт
    (температура 0): оборванный потолком токенов или зациклившийся. Пустой
    сюда не входит: он стоит десяток токенов, а повтор бывает непустым.
    """
    if finish == "length":
        return True
    annotations = _sheet_items(content)
    return bool(annotations) and sheet_verdict(finish, annotations) is not None


def _sheet_items(content: str) -> List[Any]:
    data = extract_json(content)
    annotations = data.get("annotations") if isinstance(data, dict) else None
    if not isinstance(annotations, list):
        annotations = salvage_list(content, "annotations")
    return annotations


def _first_of_each(annotations: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Хвост зацикленного ответа отбрасывается: у значения, которое занимает
    больше _LOOP_SHARE списка, убираются повторы на том же месте (та же
    рамка или рамка по умолчанию — места у повтора нет). Тот же текст в
    другом месте листа остаётся: «⌀6» стоит у каждого отверстия.
    """
    values = [_item_value(annotation) for annotation in annotations]
    looping = {value for value in set(values) if values.count(value) > _LOOP_SHARE * len(values)}
    seen, kept = set(), []
    for annotation, value in zip(annotations, values):
        if value in looping:
            box = annotation.get("bbox") if isinstance(annotation, dict) else None
            place = tuple(box) if isinstance(box, (list, tuple)) and len(box) == 4 else None
            if place == (0.0, 0.0, 1.0, 1.0):
                place = None
            if (value, place) in seen or (place is None and any(v == value for v, _ in seen)):
                continue
            seen.add((value, place))
        kept.append(annotation)
    return kept


def _with_fixed_grade(annotation: Dict[str, Any]) -> Dict[str, Any]:
    value = annotation.get("value")
    if isinstance(value, str) and settings.DRAWING_SMALL_PRINT_CARE:
        return {**annotation, "value": fix_grade(value)}
    return annotation


def fix_grade(text: str) -> str:
    """«04Х19Н11МЗ» -> «04Х19Н11М3» (DRAWING_SMALL_PRINT_CARE); прочий текст не меняется."""
    return _GRADE_M3.sub(r"\g<1>3", text) if settings.DRAWING_SMALL_PRINT_CARE else text


def _careful(prompt: str) -> str:
    """
    Запрос по штампу с правилом про путающиеся буквы
    (`DRAWING_DIMENSION_FIDELITY`). Нужен и отдельному проходу по штампу
    (`DRAWING_TITLE_BLOCK_PASS`), и колонке у левого поля: фамилии и
    обозначение шва путаются в обоих запросах одинаково.
    """
    if not settings.DRAWING_DIMENSION_FIDELITY:
        return prompt
    return prompt + _CAREFUL_LETTERS_RULE


def _transcribe_prompt() -> str:
    """Запрос «перепиши весь текст листа»; с DRAWING_SMALL_PRINT_CARE — с правилом про дроби."""
    return (
        _TRANSCRIBE_PROMPT
        + (_SIGN_RULE + _CAREFUL_LETTERS_RULE
           if settings.DRAWING_DIMENSION_FIDELITY else "")
        + (_SMALL_PRINT_RULE if settings.DRAWING_SMALL_PRINT_CARE else "")
    )


def enlarge_small(image, small_side: int):
    """Небольшая картинка увеличивается вдвое: мелкие индексы и запятые читаются увереннее."""
    try:
        if not small_side or max(image.size) >= small_side:
            return image
        from PIL import Image
        return image.resize((image.width * 2, image.height * 2), Image.LANCZOS)
    except Exception as exc:  # noqa: BLE001 — битая картинка не должна ронять разбор
        logger.error("Не удалось увеличить картинку для модели: %s", exc)
        return image


def encode_image(image, max_side: int) -> str:
    """PIL-картинка -> data-URL с PNG. Пустая строка, если не вышло."""
    try:
        prepared = image.convert("RGB")
        if max_side and max(prepared.size) > max_side:
            prepared = prepared.copy()
            prepared.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        prepared.save(buffer, format="PNG", optimize=True)
    except Exception as exc:  # noqa: BLE001 — битая картинка не должна ронять разбор
        logger.error("Не удалось подготовить картинку для модели: %s", exc)
        return ""
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def extract_json(content: str) -> Optional[Dict[str, Any]]:
    """
    Первый сбалансированный объект из ответа. Модель любит обернуть JSON в
    ```json и добавить фразу до или после — на разбор это влиять не должно.
    """
    if not content:
        return None
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0]
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except ValueError:
        pass

    start = text.find("{")
    while start != -1:
        depth, in_string, escaped = 0, False, False
        for index in range(start, len(text)):
            character = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    in_string = False
                continue
            if character == '"':
                in_string = True
            elif character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(text[start:index + 1])
                    except ValueError:
                        break
                    return data if isinstance(data, dict) else None
        start = text.find("{", start + 1)
    return None


def salvage_list(content: str, key: str) -> List[Any]:
    """
    Целые элементы списка `key` из оборванного ответа. Модель упёрлась в
    потолок токенов посреди списка: всё, что она успела дописать целиком,
    прочитано верно и пропадать не должно.
    """
    marker = content.find(f'"{key}"')
    if marker == -1:
        return []
    index = content.find("[", marker)
    if index == -1:
        return []
    decoder = json.JSONDecoder()
    items: List[Any] = []
    index += 1
    while index < len(content):
        while index < len(content) and (content[index].isspace() or content[index] == ","):
            index += 1
        if index >= len(content) or content[index] == "]":
            break
        try:
            item, index = decoder.raw_decode(content, index)
        except ValueError:
            break
        items.append(item)
    return items


# Слова самой схемы ответа: имена категорий и значения `sheet_type`. Когда
# модель бросает обёртку объекта, она перечисляет поля схемы по порядку
# («size», «D80», [bbox], «note», «Stal 3»), и имя категории приходит
# отдельной строкой наравне со прочтением.
_SCHEMA_WORDS = frozenset(CATEGORIES) | {"detail", "assembly", "scheme", "unknown"}
# Одинокое латинское слово строчными буквами без цифр — тоже слово схемы
# («dimension», которого в CATEGORIES нет вовсе: модель придумала его сама).
# На чертеже по ЕСКД прочтение — это русский текст, число, обозначение ГОСТ
# или символ; «Ra», «M20», «H7», «IP65», «УХЛ4» под правило не попадают,
# потому что в них есть цифры или заглавные буквы.
_SCHEMA_LIKE = re.compile(r"^[a-z][a-z_]{2,19}$")


def _is_schema_word(text: str) -> bool:
    """Строка — слово схемы ответа, а не прочтение листа."""
    return text.casefold() in _SCHEMA_WORDS or bool(_SCHEMA_LIKE.match(text))


# Доля из bbox, пришедшая строкой: «0.1» в кавычках обходила отказ от чисел.
# Дробь с точкой в пределах 0..1 — это координата: на чертеже по ЕСКД
# десятичный разделитель запятая («0,32», «0,12» — настоящие прочтения с
# листа-паспорта), поэтому запятая под правило не попадает, а целые числа
# («110», «1») не попадают из-за требования точки.
def _is_bbox_fraction(text: str) -> bool:
    if "." not in text:
        return False
    try:
        value = float(text)
    except ValueError:
        return False
    return 0.0 <= value <= 1.0


def compact_annotation(item: Any) -> Optional[Dict[str, Any]]:
    """
    Надпись сжатого вида `[код, надпись, x1, y1, x2, y2]` -> объект
    `{category, value, bbox}`; не тот вид — None. Рамка в тысячных долях
    делится на 1000; рамка, пришедшая дробями до 1, остаётся как есть.
    Неизвестный код остаётся категорией как есть: дальше его разбирают
    правила, как любую выдуманную моделью категорию.
    """
    if not isinstance(item, (list, tuple)) or len(item) != 6:
        return None
    code, value, *box = item
    if not isinstance(code, str) or isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in box):
        return None
    whole = all(float(v).is_integer() for v in box)
    scale = 1000.0 if whole or max(box) > 1.0 else 1.0
    return {
        "category": _COMPACT_CODES.get(code.strip(), code.strip()),
        "value": value if isinstance(value, str) else str(value),
        "bbox": [round(float(v) / scale, 4) for v in box],
    }


def links_answer_accepted(content: str, finish: Optional[str] = None) -> bool:
    """Ответ о связях размеров годен в кэш: объект со списком `links` (пустой — тоже ответ)."""
    data = extract_json(content)
    return isinstance(data, dict) and isinstance(data.get("links"), list)


def _box_from_thousandths(annotation: Dict[str, Any]) -> Dict[str, Any]:
    """
    Рамка надписи-объекта в тысячных долях (0–1000) -> в доли листа.

    Запрос просит доли от 0 до 1, но Qwen-VL по своей привычке нередко
    отвечает тысячными: на ГЧ 302182.001 все 57 надписей листа пришли так
    ([539, 798, 853, 828] — обозначение в штампе), разбор принял их за
    пиксели, и поля легли рамкой всего листа. Пикселей больше 1000 (лист
    уходит модели до 2000 по стороне) по-прежнему не переводим — такой
    bbox дальше отбрасывается, как раньше.
    """
    box = annotation.get("bbox")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return annotation
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in box):
        return annotation
    if max(box) <= 1.5 or min(box) < 0 or max(box) > 1000:
        return annotation
    return {**annotation, "bbox": [round(float(v) / 1000.0, 4) for v in box]}


def _time_for_call(until: Optional[float]) -> bool:
    """Хватает ли бюджета листа и срока задачи на ещё один вызов модели."""
    if until is not None and gpu_gate.budget_now() + settings.VLM_TIMEOUT > until:
        return False
    left = deadline.remaining()
    return left is None or left >= settings.VLM_TIMEOUT


def content_schema() -> Dict[str, Any]:
    """Схема ответа содержания листа: оба ключа обязательны, надпись — пара строк."""
    return {"type": "json_schema", "json_schema": {"name": "sheet_content", "schema": {
        "type": "object",
        "properties": {
            "sheet_type": {"type": "string", "enum": ["detail", "assembly", "scheme", "unknown"]},
            "annotations": {"type": "array", "items": {
                "type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2}},
        },
        "required": ["sheet_type", "annotations"],
    }}}


def content_items(items: Any) -> List[Dict[str, Any]]:
    """
    Ответ содержания листа -> надписи `{category, value}` без рамки. Код —
    из `_COMPACT_CODES` (или полное имя категории); неизвестный код —
    примечание: текст на листе есть, а категорию решат правила.
    """
    found: List[Dict[str, Any]] = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        code, value = str(item[0]).strip(), " ".join(str(item[1]).split())
        if not value:
            continue
        category = _COMPACT_CODES.get(code.lower(), code if code in CATEGORIES else "note")
        found.append({"category": category, "value": value})
    return found


def _content_key(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).casefold().replace(",", ".")


def merge_content(content: "SheetReading", located: Optional["SheetReading"]) -> "SheetReading":
    """
    Содержание листа (без рамок) и проход с рамками в одно чтение.

    Надпись содержания получает рамку надписи прохода с той же записью (по
    порядку: повторы — по очереди); без пары — без рамки (разбор поставит
    рамку по умолчанию). Надписи прохода с рамками, которых в содержании
    нет, добавляются: содержание полнее, но не всегда. С
    DRAWING_UNPLACED_CLEANUP пара ищется и по записи без знаков и похожих
    букв, пара выходит надписью прохода с рамками (запись и категория
    прочитаны на месте), а надпись без пары, которая не надпись листа (голая подпись графы,
    смешение алфавитов), отбрасывается — см. `unplaced_cleanup`.
    """
    from core.providers import unplaced_cleanup

    cleanup = settings.DRAWING_UNPLACED_CLEANUP
    boxed = list(located.annotations if located is not None else [])
    used = [False] * len(boxed)
    pool: Dict[str, List[int]] = {}
    by_loose: Dict[str, List[int]] = {}
    for n, item in enumerate(boxed):
        pool.setdefault(_content_key(item.get("value")), []).append(n)
        if cleanup:
            by_loose.setdefault(unplaced_cleanup.loose(item.get("value")), []).append(n)

    def take(indexes: Sequence[int]) -> Optional[Dict[str, Any]]:
        for n in indexes:
            if not used[n]:
                used[n] = True
                return boxed[n]
        return None

    merged: List[Dict[str, Any]] = []
    for item in content.annotations:
        twin = take(pool.get(_content_key(item["value"]), ()))
        if twin is None and cleanup:
            # DRAWING_UNPLACED_CLEANUP: пара и при разнице в точке, пробеле
            # или похожей букве («ТАДУ 421451.003» и «ТАДУ 421451003»).
            key = unplaced_cleanup.loose(item["value"])
            twin = take(by_loose.get(key, ())) if key else None
        if twin is not None:
            # С DRAWING_UNPLACED_CLEANUP пара — это надпись прохода с рамками
            # как есть: её запись и категория прочитаны на месте. Иначе
            # «Ra 6,3 (√)» содержания заменяла «Ra 6,3» листа, а код «c» —
            # категорию допуска «30°±2°». Содержание добавляет только то,
            # чего у прохода с рамками нет.
            merged.append(dict(twin) if cleanup else {**item, "bbox": twin.get("bbox")})
            continue
        reason = unplaced_cleanup.noise(item["value"]) if cleanup else None
        if reason:
            logger.debug("Надпись содержания без места отброшена (%s): %r", reason, item["value"])
            continue
        merged.append(dict(item))
    for indexes in pool.values():
        merged.extend(boxed[n] for n in indexes if not used[n])
    base = located if located is not None else SheetReading()
    sheet_type = content.sheet_type if content.sheet_type != "unknown" else base.sheet_type
    return SheetReading(sheet_type=sheet_type, annotations=merged, raw=base.raw, cut=base.cut,
                        tiles=base.tiles, failed=base.failed, lost=base.lost, rejected=base.rejected)


def with_tiles(tiles: Any, located: Optional["SheetReading"]) -> "SheetReading":
    """
    Плитки листа (`native_tiles.TileReading`) и проход с рамками в одно
    чтение. Надписи прохода с рамками остаются как есть: запись, категория и
    место прочитаны на месте и побеждают. Надписи плиток без пары
    (`native_tiles.unpaired`) добавляются после них без рамки, как надписи
    содержания листа (`merge_content`): место плитки — половина листа и
    больше, рамкой надписи оно было бы враньём; разбор ставит рамку по
    умолчанию.
    """
    from core.providers import native_tiles

    base = located if located is not None else SheetReading()
    sheet_type = base.sheet_type if base.sheet_type != "unknown" else tiles.sheet_type
    added = [
        {"category": item.get("category") or "note", "value": item.get("value")}
        for item in native_tiles.unpaired(tiles.items, base.annotations)
    ]
    stats = {**tiles.stats, "added": len(added)}
    return SheetReading(sheet_type=sheet_type, annotations=list(base.annotations) + added, raw=base.raw,
                        cut=base.cut, tiles=base.tiles, failed=base.failed, lost=base.lost,
                        rejected=base.rejected, native_tiles=stats)


def as_annotations(
    items: Sequence[Any], compact: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Элементы списка `annotations` в надписи. Возвращает надписи и счётчик
    видов, которые надписью стать не смогли.

    Раньше здесь стоял `isinstance(a, dict)`, и всё, что не объект,
    выбрасывалось молча: на листе-паспорте из 108 спасённых элементов до
    разбора дошли 24, а 83 прочтения исчезли без следа — ровно та потеря,
    которую мы и ищем. Виды элементов перечислены не наугад: `salvage_list`
    отдаёт то, что возвращает `json.JSONDecoder.raw_decode`, то есть объект,
    массив, строку, число, `true`/`false`/`null` — других не бывает.

    * объект — надпись, как и прежде; рамку в тысячных долях переводит
      `_box_from_thousandths`;
    * строка — надпись без места: модель бросила обёртку объекта и
      перечисляет значения подряд. Текст на листе есть, и терять его
      незачем; места нет, поэтому разбор поставит ему рамку всего листа, а
      категорию определят правила ГОСТ (уверенность ниже, чем у надписи с
      категорией от модели, — так и должно быть);
    * массив — либо надписи вложенным списком, либо строка таблицы
      («Термометр», «2 шт.»): объекты из него разбираются как надписи,
      строки — как строки;
    * число, `true`/`false`/`null` — надписью не становятся. Отдельное
      число в ответе — это почти всегда доля из `bbox`, а не прочтение, и
      превращать «0.52» в надпись листа значит сорить в индексе.

    Надписью не становятся и две разновидности строк, иначе в индекс
    попадает мусор от той же поломки, которую мы и чиним:

    * слово самой схемы ответа. Поля схемы идут по порядку
      `{category, value, bbox}`, и, бросив обёртку, модель перечисляет их
      все: «size», «D80», [bbox], «note», «Stal 3». «size» и «note» —
      разметка, а не прочтение, но `looks_like_text` их пропускает, и они
      доходили до индекса полями;
    * доля из `bbox`, пришедшая строкой: «0.1» в кавычках обходила отказ
      от чисел.

    Обе разновидности считаются потерянными, а не выбрасываются: счётчик
    виден в логе и в payload, поэтому если правило начнёт отказывать
    настоящим прочтениям, это будет заметно по числу, а не по тишине.

    `compact` — запрос был сжатого вида (DRAWING_SHEET_COMPACT_JSON):
    массив `[код, надпись, x1, y1, x2, y2]` — это надпись, а не вложенный
    список; код в одиночку — слово схемы. Объекты принимаются и тогда.
    """
    annotations: List[Dict[str, Any]] = []
    lost: Dict[str, int] = {}

    def take(item: Any, depth: int = 0) -> None:
        if isinstance(item, dict):
            annotations.append(_box_from_thousandths(item))
            return
        if compact:
            unpacked = compact_annotation(item)
            if unpacked is not None:
                annotations.append(unpacked)
                return
            if isinstance(item, str) and item.strip() in _COMPACT_CODES:
                lost["слово схемы"] = lost.get("слово схемы", 0) + 1
                return
        if isinstance(item, str):
            text = item.strip()
            if not text:
                lost["пустая строка"] = lost.get("пустая строка", 0) + 1
            elif _is_schema_word(text):
                lost["слово схемы"] = lost.get("слово схемы", 0) + 1
            elif _is_bbox_fraction(text):
                lost["доля bbox строкой"] = lost.get("доля bbox строкой", 0) + 1
            else:
                annotations.append({"category": "", "value": text})
            return
        # Вложенность глубже пары уровней — это уже не разметка листа.
        if isinstance(item, (list, tuple)) and depth < 2:
            if not item:
                lost["пустой массив"] = lost.get("пустой массив", 0) + 1
                return
            for inner in item:
                take(inner, depth + 1)
            return
        name = "массив" if isinstance(item, (list, tuple)) else type(item).__name__
        lost[name] = lost.get(name, 0) + 1

    for item in items:
        take(item)
    return annotations, lost


def _content_of(payload: Dict[str, Any]) -> Optional[str]:
    choices = payload.get("choices") or []
    if not choices:
        logger.error("Ответ модели без choices: %.200s", payload)
        return None
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):      # некоторые сборки vLLM отдают частями
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not content:
        logger.error("Ответ модели пуст")
        return None
    return str(content)


def _finish_of(payload: Dict[str, Any]) -> Optional[str]:
    choices = payload.get("choices") or []
    first = choices[0] if choices and isinstance(choices[0], dict) else {}
    reason = first.get("finish_reason")
    return str(reason) if reason else None


def _clean_lines(lines: Sequence[Any]) -> List[str]:
    return [fix_grade(str(line).strip()) for line in lines
            if isinstance(line, (str, int, float)) and str(line).strip()]


def salvage_lines(content: str) -> List[str]:
    """
    Законченные элементы `lines` из оборванного ответа
    `{"lines": ["…", "…", "незаконч`. Строка, на которой ответ оборвался,
    отбрасывается: её дочитает часть листа.
    """
    return _collapse_runs(_clean_lines(salvage_list(content or "", "lines")))


# Подряд столько строк «префикс + число» с шагом 1 — модель сбилась на
# счёт. На схеме ряд клемм бывает длинным, но в одной части листа столько
# подписей подряд не стоит; настоящие строки дочитает часть меньше.
_COUNT_RUN = 30
_COUNT_RUN_WHOLE = 200
_NUMBERED = re.compile(r"^(.*?)(\d+)$")


def _run_starts_at_its_beginning(lines: Sequence[str], start: int) -> bool:
    """Начинается ли ряд с начала своей серии, а не с середины.

    Да — только если первый его номер первый в серии. Нет — ряд возник из
    ниоткуда: «XT21», которому ни XT1, ни XT20 на листе не предшествуют. От
    этого зависит, сохранять ли голову ряда. Настоящий ряд, сорвавшийся на счёт
    по ходу, начинается с единицы, и первые его строки настоящие. Ряд,
    появившийся с середины, выдуман целиком, включая голову: проверено на листе,
    где он шёл с «XT21» до «XT1131».

    Искать предыдущий номер отдельной строкой выше бессмысленно: если он на
    листе есть, `counting_run` включит его в тот же ряд, и ряд начнётся с него.
    """
    match = _NUMBERED.match(lines[start])
    return bool(match) and int(match.group(2)) <= 1


def counting_run(lines: Sequence[str], limit: int = _COUNT_RUN) -> Optional[int]:
    """Начало счёта длиной больше `limit` строк или None."""
    start, length, previous = 0, 0, None
    for index, line in enumerate(lines):
        match = _NUMBERED.match(line)
        current = (match.group(1), int(match.group(2))) if match else None
        if (current and previous and current[0] == previous[0]
                and current[1] == previous[1] + 1):
            length += 1
        else:
            start, length = index, 1 if current else 0
        if length > limit:
            return start
        previous = current
    return None


# Ответ часто упирается в потолок оттого, что модель зациклилась на одной
# строке: подряд больше стольких одинаковых строк — повтор, а не текст листа.
_MAX_RUN = 3


def _collapse_runs(lines: List[str]) -> List[str]:
    result: List[str] = []
    run = 0
    for line in lines:
        run = run + 1 if result and result[-1] == line else 1
        if run <= _MAX_RUN:
            result.append(line)
    return result


def tile_boxes(box: Sequence[float], grid: int, overlap: float) -> List[List[float]]:
    """
    Сетка grid x grid внутри `box` (доли листа) в порядке чтения: сверху
    вниз, слева направо. Соседние части перекрываются на `overlap` доли
    стороны всего листа, чтобы строка на стыке целиком попала хотя бы в одну.
    """
    grid = max(2, int(grid))
    x1, y1, x2, y2 = (float(value) for value in box)
    step_x, step_y = (x2 - x1) / grid, (y2 - y1) / grid
    half = max(0.0, float(overlap)) / 2
    boxes = []
    for row in range(grid):
        for column in range(grid):
            boxes.append([
                max(x1, x1 + column * step_x - half),
                max(y1, y1 + row * step_y - half),
                min(x2, x1 + (column + 1) * step_x + half),
                min(y2, y1 + (row + 1) * step_y + half),
            ])
    return boxes


def crop_box(image, box: Sequence[float]):
    """Часть картинки по долям стороны, в исходном разрешении."""
    width, height = image.size
    left, top = int(box[0] * width), int(box[1] * height)
    right = max(left + 1, int(round(box[2] * width)))
    bottom = max(top + 1, int(round(box[3] * height)))
    return image.crop((left, top, right, bottom))


def _line_key(line: str) -> str:
    return " ".join(line.split()).casefold()


def place_in_sheet(annotation: Dict[str, Any], box: Sequence[float]) -> Dict[str, Any]:
    """
    bbox надписи из долей части листа в доли всего листа. Модель отвечает в
    долях присланной картинки, а прислана ей была часть: без переноса все
    надписи частей легли бы на лист как попало, и место надписи врало бы.

    Ответ в пикселях (координаты заметно больше 1) не переносится: такой
    bbox всё равно отбрасывается при разборе, и домножать его не на что.
    """
    bbox = annotation.get("bbox")
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
        return annotation
    try:
        coords = [float(value) for value in bbox]
    except (TypeError, ValueError):
        return annotation
    if max(coords) > 1.5:
        return annotation
    left, top, right, bottom = (float(value) for value in box)
    width, height = right - left, bottom - top
    x1, y1, x2, y2 = coords
    return {**annotation, "bbox": [
        round(left + x1 * width, 4), round(top + y1 * height, 4),
        round(left + x2 * width, 4), round(top + y2 * height, 4),
    ]}


def _centre(bbox: Any) -> Tuple[float, float]:
    """Середина bbox в долях листа. Нет координат — середина листа."""
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            x1, y1, x2, y2 = (float(value) for value in bbox)
        except (TypeError, ValueError):
            return 0.5, 0.5
        if max(x1, y1, x2, y2) <= 1.5:
            return (x1 + x2) / 2, (y1 + y2) / 2
    return 0.5, 0.5


def merge_annotations(
    parts: Sequence[Sequence[Dict[str, Any]]], near: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Надписи частей листа в один список без повторов из перекрытия.

    Повтор — это та же надпись, прочитанная двумя перекрывшимися частями:
    тот же текст и то же место. Поэтому ключ — текст плюс место, а не один
    текст: «⌀8» стоит у каждого отверстия, и восемь таких надписей на листе
    — восемь размеров, а не один. Надпись считается той же, если её
    середина ближе `near` доли стороны листа к уже добавленной: координаты
    от модели приблизительны, и точного совпадения у двух частей не бывает.

    Осторожно на будущее. Порог `near` может схлопнуть и две настоящие
    надписи с одним текстом, стоящие ближе этой доли друг к другу (по
    умолчанию 0.05 стороны). Сегодня это не теряет данных: ниже по конвейеру
    `_deduplicate` в core/drawing_processor.py сводит поля по паре
    («категория», «значение») вообще без координат, и такие надписи
    схлопнулись бы всё равно — разница видна только в счётчиках лога. Но
    если `_deduplicate` когда-нибудь станет учитывать место, это окно
    превратится в настоящую потерю, и притом без счётчика: здесь надпись
    отбрасывается молча, а не попадает в `lost`. Тогда порог нужно
    пересмотреть вместе с тем изменением.
    """
    if near is None:
        near = settings.DRAWING_SHEET_TILE_NEAR
    near = max(0.0, float(near))
    emitted: Dict[str, List[Tuple[float, float]]] = {}
    merged: List[Dict[str, Any]] = []
    for part in parts:
        for annotation in part:
            if not isinstance(annotation, dict):
                continue
            text = _line_key(str(annotation.get("value") or ""))
            spot = _centre(annotation.get("bbox"))
            seen = emitted.setdefault(text, [])
            if any(abs(spot[0] - x) <= near and abs(spot[1] - y) <= near for x, y in seen):
                continue
            seen.append(spot)
            merged.append(annotation)
    return merged


def merge_lines(parts: Sequence[Sequence[str]]) -> List[str]:
    """
    Слияние строк частей листа без повторов из перекрытия. Строка части
    добавляется, если в этой части она встречается чаще, чем уже добавлено:
    повтор внутри одной части (две клеммы «XT1» на схеме) сохраняется, а
    та же строка из соседней части, видевшей перекрытие, — нет. Цена: одна
    и та же короткая надпись в разных частях вне перекрытия («PE», «N»)
    остаётся одной строкой — её текст в листе есть, теряется лишь повтор.
    """
    emitted: Dict[str, int] = {}
    merged: List[str] = []
    for part in parts:
        seen: Dict[str, int] = {}
        for line in part:
            key = _line_key(line)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] > emitted.get(key, 0):
                emitted[key] = seen[key]
                merged.append(line)
    return merged


def _string_rows(rows: Any) -> List[List[str]]:
    if not isinstance(rows, list):
        return []
    result: List[List[str]] = []
    for row in rows:
        if isinstance(row, list):
            result.append([("" if cell is None else str(cell)) for cell in row])
        elif isinstance(row, dict):
            result.append([("" if value is None else str(value)) for value in row.values()])
    return result
