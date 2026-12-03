"""
Celery-задача обработки одного документа.

Конвейер: поиск файла по s3_fileid -> парсинг -> нормализация ->
обработка чертежей -> сохранение в БД -> публикация результата в состояние
запроса. Когда готов последний документ пакета, срабатывает опциональная
push-доставка.

Идемпотентность: doc_id детерминированно выводится из s3_fileid, строка
документа блокируется через SELECT ... FOR UPDATE, а при operation=create
уже проиндексированный документ отдаётся из БД без повторной обработки.
"""

import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import unquote

from celery.exceptions import SoftTimeLimitExceeded

from core import filetypes, telemetry
from core.celery_app import app
from core import deadline, outage
from core import build_fingerprint, document_delete, document_parts
from core.config import settings
from core.processing_contract import PROCESSING_PROFILE_VERSION
from core.drawing_quality import document_quality
from core.contract_finalize import finalize_fragments, normalized_content_hash
from core.db.session import SessionLocal
from core.drawing_processor import DrawingProcessor
from core.ladder import drawing_route, result_cache
from core.ladder.drawing_route import FAST_PHASE
from core.mappers import document_to_metadata, fragment_to_row, row_to_fragment
from core.models.contract import (
    DocumentMetadata,
    DocumentResult,
    Fragment,
    ParseResponse,
    ParserError,
    ResultsResponse,
)
from core.models.parse_result import ParseResult
from core.providers.mineru_parser import page_ranges
from core.normalizer import TextNormalizer
from core.providers.document_parser import ParserFailed, ParserUnavailable
from core.providers.document_parser_factory import DocumentParserFactory
from core.providers.file_locator import FileLocator, LocatedFile, SourceFileNotFound
from core.providers.office_convert import ConversionFailed, ConversionUnavailable
from core.providers.storage import StorageProviderFactory
from core.providers import gpu_gate
from core.repositories import ChunkRepository, DocumentRepository
from core.result_aggregator import (
    claim_publication,
    get_client,
    get_request_state,
    mark_handed_off,
    mark_started,
    parse_stale_after_seconds,
    put_document_result,
)
from core.result_publisher import publish_result

logger = logging.getLogger(__name__)

# Пауза между проверками, пока тот же файл разбирает другая задача.
PEER_WAIT_SECONDS = 60
PAGE_COVERAGE_VERSION = 1

# Префикс ключа снимка, который RAG создаёт под разбор: имя в ключе
# транслитерировано, настоящее — в метаданных объекта.
SNAPSHOT_PREFIX = "rag-parser-snapshots/"
# Имя метаданных, в которое RAG кладёт исходное имя файла (percent-encoded).
_SNAPSHOT_FILENAME_META = "filename"


# ===========================================================================
# Вспомогательные функции
# ===========================================================================

class _Tombstoned(Exception):
    """Документ удалён после начала разбора: сохранение отменяется."""


def generate_doc_id(s3_fileid: str) -> str:
    """Стабильный идентификатор документа: один и тот же файл — один doc_id."""
    digest = hashlib.sha256(s3_fileid.encode("utf-8")).hexdigest()
    return f"doc-{digest[:32]}"


def _snapshot_meta_name(storage, uri: str) -> str:
    """
    Исходное имя снимка из метаданных объекта: `filename`, percent-encoded.

    Ровно один `head_object` на документ. Сбой хранилища тут не ошибка
    задачи: имя в логе всего лишь уедет к ключу снимка, поэтому сбой
    уходит в debug, а не в error, и наружу не поднимается.

    Мягкий лимит Celery — исключение: он не сбой хранилища, а приказ
    закончиться. Проглоти его здесь — и задача пойдёт дальше вместо
    аккуратного завершения по ошибке, до жёсткого убийства.
    """
    try:
        meta = storage.metadata(uri) or {}
    except SoftTimeLimitExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 — имя в логе не стоит падения разбора
        logger.debug("Метаданные снимка %s не получены: %s", uri, exc)
        return ""
    raw = {str(key).lower(): value for key, value in meta.items()}.get(
        _SNAPSHOT_FILENAME_META
    )
    return unquote(str(raw or "")).strip()


def original_name(s3_fileid: str, storage=None, uri: str = "") -> str:
    """
    Читаемое имя загруженного файла для лога.

    Снимок для разбора (`rag-parser-snapshots/<хеш>/<имя>`) RAG создаёт с
    транслитерированным именем в самом ключе, поэтому по ключу в логе
    стояло бы «_____421451.003-01__4__.1_____._34_.jpg». Настоящее имя RAG
    кладёт в метаданные объекта — ключ `filename`, percent-encoded, чтобы
    кириллица пережила HTTP-заголовок. Для снимков имя берётся оттуда.

    Запас на всё остальное — имя из самого `s3_fileid` («<кластер>/<имя
    файла>», кластер в логе не нужен). К нему же откат, когда метаданных
    нет или они пустые: у снимков, сделанных до правки RAG, их нет вовсе,
    а пустое и слишком длинное имя RAG не записывает сознательно. Файлы,
    которые приходят реальным путём, метаданные вообще не трогают — для
    них ничего не меняется и `head_object` не делается.

    Вложение чата — голый uuid без расширения: имени у него нет, и выдавать
    uuid за имя файла нечестно (пустая строка, в логе «неизвестно»).
    """
    fileid = str(s3_fileid or "")
    if storage is not None and uri and fileid.strip().lstrip("/").startswith(SNAPSHOT_PREFIX):
        from_meta = _snapshot_meta_name(storage, uri)
        if from_meta:
            return from_meta
    name = unquote(fileid).replace("\\", "/").rstrip("/").split("/")[-1].strip()
    return name if os.path.splitext(name)[1] else ""


def compute_file_hash(storage, uri: str) -> Optional[str]:
    """SHA-256 содержимого. Для S3 пропускаем — это лишняя полная выкачка."""
    if uri.startswith("s3://"):
        return None
    try:
        digest = hashlib.sha256()
        with storage.get_stream(uri) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Не удалось посчитать хеш %s: %s", uri, exc)
        return None


# Исключение -> код причины и признак «повторять ли». Сообщение остаётся
# исходным: код нужен машине, текст — человеку.
_UNSUPPORTED_MARKERS = ("не поддерж", "unsupported", "неизвестный формат")


def classify_error(exc: BaseException, attempt: int = 1) -> ParserError:
    """
    Структурированная ошибка вместо строки.

    Потребителю важно одно: повторять запрос или отправлять файл человеку.
    По строке «Parser failed» этот вопрос не решается.
    """
    message = str(exc)
    lowered = message.lower()

    if isinstance(exc, SoftTimeLimitExceeded):
        return ParserError(reason_code="PARSER_TIMEOUT", message=message or "processing timeout",
                           retryable=True, attempt=attempt)
    if isinstance(exc, SourceFileNotFound) or isinstance(exc, FileNotFoundError):
        return ParserError(reason_code="SOURCE_NOT_FOUND", message=message,
                           retryable=False, attempt=attempt)
    if any(marker in lowered for marker in _UNSUPPORTED_MARKERS):
        return ParserError(reason_code="UNSUPPORTED_FORMAT", message=message,
                           retryable=False, attempt=attempt)
    if isinstance(exc, (ConversionUnavailable, ParserUnavailable)):
        return ParserError(reason_code="EXTRACTION_FAILED", message=message,
                           retryable=True, attempt=attempt)
    if isinstance(exc, (ConversionFailed, ParserFailed)):
        return ParserError(reason_code="EXTRACTION_FAILED", message=message,
                           retryable=False, attempt=attempt)
    if isinstance(exc, OSError):
        return ParserError(reason_code="SOURCE_READ_ERROR", message=message,
                           retryable=True, attempt=attempt)
    return ParserError(reason_code="INTERNAL_ERROR", message=message,
                       retryable=True, attempt=attempt)


def build_error_document(
    s3_fileid: str,
    doc_id: str,
    source_path: str,
    error: Any,
    attempt: int = 1,
) -> Dict[str, Any]:
    """Документ с ошибкой. `error` принимает и исключение, и готовый объект."""
    if isinstance(error, BaseException):
        parser_error = classify_error(error, attempt)
    else:
        parser_error = ParserError.coerce(error)
    return DocumentResult(
        s3_fileid=s3_fileid,
        status="error",
        processing_profile_version=PROCESSING_PROFILE_VERSION,
        document_metadata=DocumentMetadata(
            doc_id=doc_id,
            language=settings.DEFAULT_LANGUAGE,
            source_path=source_path,
            updated_at=datetime.now(timezone.utc),
            status="error",
        ),
        fragments=[],
        error=parser_error,
    ).model_dump(mode="json")


def page_report(parse_result: ParseResult) -> Dict[str, Any]:
    """
    Страницы, которые разобрались, и страницы, которые нет.

    Без этого списка потребитель по статусу `partial` знает только то, что
    что-то потерялось, но не знает — что именно.
    """
    references = set(parse_result.pages()) | set(parse_result.failed_pages) | set(parse_result.confirmed_blank_pages)
    failed = {page for page in parse_result.failed_pages if page > 0}
    seen = {page for page in parse_result.pages() if page > 0}
    blank = {page for page in parse_result.confirmed_blank_pages if page > 0}
    total = parse_result.source_page_count or 0
    expected = set(range(1, total + 1)) if total > 0 else set()
    processed = (seen | blank) - failed
    unknown = sorted(expected - processed - failed)
    warnings = [f"PAGE_COVERAGE_UNKNOWN: page {page}" for page in unknown]
    mismatch = any(page <= 0 or (total > 0 and page > total) for page in references)
    if total <= 0:
        warnings.append("PAGE_COUNT_UNKNOWN")
    if mismatch:
        warnings.append("PAGE_COUNT_MISMATCH")
    return {"pages": total if total > 0 and not mismatch else None,
            "processed_pages": sorted(processed), "failed_pages": sorted(failed),
            "unknown_pages": unknown, "coverage_unknown": bool(unknown) or total <= 0 or mismatch,
            "coverage_warnings": warnings}


def keep_raw_parse(parse_result: ParseResult, review_required: bool, failed_pages: List[int]) -> bool:
    """Сохранять ли сырой ответ парсера (RAW_PARSE_STORE_MODE).

    «degraded» оставляет только то, что потом разбирают руками: деградацию
    уровня, отправку на проверку, упавшие страницы. Неизвестное значение —
    как «always»: лишний файл дешевле потерянной диагностики.
    """
    mode = (settings.RAW_PARSE_STORE_MODE or "always").strip().lower()
    if mode == "never":
        return False
    if mode == "degraded":
        return bool(parse_result.degraded or review_required or failed_pages)
    return True


def build_warnings(parse_result: ParseResult, failed_pages: List[int]) -> List[str]:
    """Деградации разбора и непрочитанные страницы — одним списком."""
    warnings = list(parse_result.degraded)
    warnings += [f"PAGE_NOT_PARSED: page {page}" for page in failed_pages]
    if parse_result.unread_text_pages:
        warnings.append(f"TEXT_NOT_READ: pages {page_ranges(parse_result.unread_text_pages)}")
    warnings += page_report(parse_result)["coverage_warnings"]
    return warnings


def mark_unread_pages(fragments, pages: List[int]) -> int:
    """
    Страницы, текст которых не прочитан, — в `missing_regions` фрагментов.

    Блоки MinerU на такой странице есть, и по покрытию страниц документ
    выглядит полным; единственное место, где потеря видна человеку, —
    область страницы, помеченная непрочитанной. Пометка ставится только
    нечертёжным фрагментам: `missing_regions` чертежа отправляет документ
    на проверку человеку, а качество разбора поводом для этого не является
    — непрочитанные страницы система дочитывает сама.
    """
    if not pages:
        return 0
    unread = set(pages)
    marked = 0
    seen: set = set()
    for fragment in fragments:
        page = getattr(fragment.position, "page", None) if fragment.position else None
        if page not in unread or fragment.type == "drawing" or page in seen:
            continue
        fragment.missing_regions = list(fragment.missing_regions) + [
            {"kind": "page_text", "bbox": [0.0, 0.0, 1.0, 1.0], "page": page,
             "reason": "ocr_pages_not_read"}
        ]
        seen.add(page)
        marked += 1
    return marked


SHEETS_SKIPPED_PREFIX = "DRAWING_SHEETS_SKIPPED:"


def skipped_sheet_pages(fragments) -> List[int]:
    """
    Страницы-чертежи, которые ветка чертежей не читала: предел
    `DRAWING_MAX_SHEETS` или остаток срока задачи.

    Номера страниц уже есть — внутри пометки `DRAWING_SHEETS_SKIPPED:7,8`,
    списком через запятую, а не числом. Но строка предупреждения не
    машиночитаема дальше первой попытки её разобрать, и в `extra_data`
    документа её нет вовсе: чтобы ответить «какие листы не прочитаны»,
    приходилось читать текст пометки глазами.
    """
    pages: List[int] = []
    for fragment in fragments:
        for warning in fragment.warnings:
            if not warning.startswith(SHEETS_SKIPPED_PREFIX):
                continue
            for part in warning[len(SHEETS_SKIPPED_PREFIX):].split(","):
                part = part.strip()
                if part.isdigit():
                    pages.append(int(part))
    return sorted(set(pages))


def mark_unread_sheets(fragments, pages: List[int]) -> int:
    """
    Непрочитанные листы — в `missing_regions` фрагментов этих страниц.

    Пометка ставится только нечертёжным фрагментам: `missing_regions`
    чертежа ведёт документ на проверку человеком
    (`core/drawing_quality.py`), а качество разбора поводом для этого не
    является — непрочитанный лист дочитывает система, а не оператор.
    """
    if not pages:
        return 0
    unread = set(pages)
    marked, seen = 0, set()
    for fragment in fragments:
        page = getattr(fragment.position, "page", None) if fragment.position else None
        if page not in unread or fragment.type == "drawing" or page in seen:
            continue
        fragment.missing_regions = list(fragment.missing_regions) + [
            {"kind": "sheet", "bbox": [0.0, 0.0, 1.0, 1.0], "page": page,
             "reason": "sheet_not_read"}
        ]
        seen.add(page)
        marked += 1
    return marked


# Ключи extra_data, которые пишет разбор (шаг 4 `process_document`), включая
# необязательные. С NORMALIZER_FINGERPRINT_REPARSE переразбор заменяет
# только их; прочие ключи (решения админки, приёма, карантина, пометки
# проверки — их пишет не разбор) сохраняются. Новый ключ разбора нужно
# внести сюда — тест сверяет список с записью.
PARSE_EXTRA_KEYS = frozenset({
    "build_fingerprint", "mime_type", "document_status", "pages_reported", "processed_pages",
    "failed_pages", "unknown_pages", "unread_text_pages", "unread_sheet_pages",
    "page_coverage_version", "warnings", "processing_profile_version", "review_required",
    "text_incomplete", "quality_reprocess", "normalized_content_hash", "parsed_pages_count",
    "total_fragments", "parser", "source_kind", "is_fallback", "needs_review", "raw_parse_uri",
    "last_operation", "chosen_level", "chosen_strategy", "ladder_attempts", "fallback_won",
    "drawing_route", "degraded", "text_layer_stats", "timings_ms", "drawing_reading",
})


def _same_build(doc_id: str, extra: Dict[str, Any]) -> bool:
    """
    Сохранённый разбор сделан этой же сборкой (NORMALIZER_FINGERPRINT_REPARSE):
    тот же SHA выпуска и те же настройки разбора. Без флага — всегда да.
    """
    if not settings.NORMALIZER_FINGERPRINT_REPARSE:
        return True
    if build_fingerprint.matches(extra.get("build_fingerprint")):
        return True
    logger.info("Документ %s разобран другой сборкой (%s): разбирается заново",
                doc_id, extra.get("build_fingerprint") or "без отпечатка")
    return False


def _same_bytes(doc_id: str, document, current_hash: Optional[str]) -> bool:
    """
    Сохранённый разбор сделан по этим же байтам (NORMALIZER_IDEMPOTENT_BY_HASH,
    BUG-01). Хеш файла неизвестен или не записан у документа — не доказано,
    разбирается заново. Без флага — всегда да.
    """
    if not settings.NORMALIZER_IDEMPOTENT_BY_HASH:
        return True
    if current_hash and document.file_hash == current_hash:
        return True
    logger.info("Документ %s: по тому же пути другой файл или хеш неизвестен "
                "(было %s, стало %s) — разбирается заново",
                doc_id, (document.file_hash or "нет")[:12], (current_hash or "нет")[:12])
    return False


def build_document_result(
    s3_fileid: str,
    document,
    fragments: List[Fragment],
    extra: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Документ контракта из строки БД — для повторной выдачи без разбора.

    Поля контракта, которых нет отдельными колонками, лежат в `extra_data`
    именно ради этого случая: уже разобранный файл обязан отдаваться тем же
    набором полей, что и только что разобранный.
    """
    status = extra.get("document_status")
    if status not in ("completed", "partial", "error"):
        status = "error" if document.status == "error" else "completed"
    return DocumentResult(
        s3_fileid=s3_fileid,
        status=status,
        content_hash=f"sha256:{document.file_hash}" if document.file_hash else None,
        normalized_content_hash=extra.get("normalized_content_hash"),
        mime_type=extra.get("mime_type"),
        pages=(extra.get("pages_reported") if extra.get("page_coverage_version") == PAGE_COVERAGE_VERSION
               else extra.get("pages_reported") or extra.get("parsed_pages_count") or None),
        processed_pages=list(extra.get("processed_pages") or []),
        failed_pages=list(extra.get("failed_pages") or []),
        unknown_pages=list(extra.get("unknown_pages") or []),
        document_metadata=document_to_metadata(document),
        fragments=fragments,
        warnings=list(extra.get("warnings") or []),
        processing_profile_version=extra.get("processing_profile_version"),
        review_required=bool(extra.get("review_required", False)),
        # Повторная выдача обязана называть полноту так же, как свежий разбор.
        text_incomplete=extra.get("text_incomplete"),
        unread_text_pages=list(extra.get("unread_text_pages") or []),
        build_fingerprint=(extra.get("build_fingerprint")
                           if settings.NORMALIZER_FINGERPRINT_REPARSE else None),
        # Двухфазное чтение чертежей: повторная выдача называет фазу так же,
        # как свежий разбор. У прежних записей ключа нет — и в ответе нет.
        drawing_reading=extra.get("drawing_reading"),
    ).model_dump(mode="json")


def finalize(
    request_id: str,
    s3_fileid: str,
    document: Dict[str, Any],
    dialog_id: str = "",
    event_id: str = "",
) -> None:
    """Кладёт документ в состояние запроса и, если пакет готов, публикует его."""
    processed = put_document_result(request_id, s3_fileid, document)
    state = get_request_state(request_id)
    if not state:
        logger.warning("Состояние запроса %s не найдено (истёк TTL?)", request_id)
        return
    if not (state["total"] > 0 and processed >= state["total"]):
        return
    # Задачи пакета заканчиваются параллельно, и «обработаны все» могут
    # увидеть сразу несколько. Публикует та, что первой заняла флаг.
    if not claim_publication(request_id):
        logger.info("Результат запроса %s уже опубликован — повтор пропущен", request_id)
        return

    logger.info(
        "Запрос %s завершён: %d/%d, статус %s",
        request_id, state["processed"], state["total"], state["status"],
    )
    documents = [DocumentResult(**d) for d in state["documents"]]
    resolved_event = event_id or state.get("event_id", "")
    resolved_dialog = dialog_id or state.get("dialog_id", "")

    # Синхронный разбор отдаёт свой envelope с `dialog_id`, фоновый —
    # envelope контракта с `event_id`. Одного на оба случая быть не может:
    # именно этим отличаются два контракта.
    if resolved_event or not resolved_dialog:
        response = ResultsResponse(
            request_id=request_id,
            event_id=resolved_event,
            operation=state.get("operation"),
            status=state["status"],
            documents=documents,
            error=_batch_error(documents) if state["status"] in ("error", "partial") else None,
        )
    else:
        response = ParseResponse(
            request_id=request_id, dialog_id=resolved_dialog, documents=documents,
        )
    publish_result(response)


def _batch_error(documents: List[DocumentResult]) -> Optional[ParserError]:
    """Первая ошибка пакета: по ней потребитель решает, что делать дальше."""
    for document in documents:
        if document.error is not None:
            return document.error
    return None


# ===========================================================================
# Задача
# ===========================================================================

@app.task(
    bind=True,
    name="ingest.tasks.process_document",
    queue=settings.CELERY_ML_QUEUE,
    max_retries=settings.CELERY_TASK_MAX_RETRIES,
    default_retry_delay=60,
    acks_late=True,
    soft_time_limit=settings.PARSE_TASK_SOFT_TIME_LIMIT,
    time_limit=settings.PARSE_TASK_TIME_LIMIT,
)
def process_document(
    self,
    request_id: str,
    s3_fileid: str,
    operation: str = "create",
    dialog_id: str = "",
    event_id: str = "",
    outage_since: float = 0.0,
    drawing_phase: str = "",
    hold_count: int = 0,
) -> Dict[str, Any]:
    """
    Обрабатывает один файл пакета. Возвращает краткий статус для логов.

    `drawing_phase` — двухфазное чтение чертежей (DRAWING_TWO_PHASE):
    "partial" — первая фаза (лист — текст лестницы и штамп), "full" —
    запрошенное полное чтение (вторая фаза). Пусто — разбор как прежде.
    `hold_count` — сколько раз задача второй фазы переставила себя к концу
    рабочих часов (DEFERRED_DAY_HOLD); свой счётчик, не max_retries.

    `event_id` — идентификатор lifecycle-события, по которому результат
    сопоставляется с исходным событием; в синхронном разборе его нет, там
    есть `dialog_id`. Один вместо другого не подставляется.

    `outage_since` — когда документ впервые застал отказ MinerU или
    Qwen-VL (PARSE_REQUEUE_ON_OUTAGE); 0 — не заставал.
    """
    mark_started(request_id, s3_fileid)
    deferred = drawing_phase == "full" and settings.DRAWING_TWO_PHASE
    if deferred and _hold_for_night(self, request_id, s3_fileid, operation, dialog_id,
                                    event_id, outage_since, drawing_phase, hold_count):
        return {"status": "held_until_night", "doc_id": generate_doc_id(s3_fileid)}
    task_started = time.time()
    doc_id = generate_doc_id(s3_fileid)
    storage = StorageProviderFactory.default()
    session = SessionLocal()
    located: Optional[LocatedFile] = None
    # Документ в БД наш (мы перевели его в pending). Чужой документ —
    # его разбирает другая задача — ошибкой не помечаем.
    owns_document = False
    # Область сбора таймингов: все замеры внутри складываются сюда, и
    # словарь уезжает в extra_data документа. Без него на вопрос «почему
    # этот файл обрабатывался семь минут» отвечать нечем.
    timings_scope = telemetry.collect()
    timings = timings_scope.__enter__()
    # Один срок на все уровни лестницы: запас оставлен на сохранение
    # результата и запись ошибки до мягкого лимита Celery.
    deadline_scope = deadline.scope(
        settings.PARSE_TASK_SOFT_TIME_LIMIT - settings.PARSE_DEADLINE_RESERVE
    )
    deadline_scope.__enter__()
    outage_scope = outage.scope(outage_since)
    outage_scope.__enter__()
    # Вторая фаза чтения чертежей: вызовы модели — через подпул мест
    # (GPU_GATE_DEFERRED_VLM_SLOTS_*) и со своим приоритетом.
    deferred_scope = gpu_gate.deferred_scope(deferred)
    deferred_state = deferred_scope.__enter__()

    try:
        # ------------------------------------------------------ 1. Поиск файла
        try:
            with telemetry.measure("parse.locate", s3_fileid=s3_fileid):
                located = FileLocator(storage).locate(s3_fileid)
        except SourceFileNotFound as exc:
            logger.error("Файл не найден: %s", exc)
            finalize(
                request_id, s3_fileid,
                build_error_document(s3_fileid, doc_id, "", exc, self.request.retries + 1),
                dialog_id, event_id,
            )
            return {"status": "error", "doc_id": doc_id, "reason": "source_not_found"}

        source_name = original_name(s3_fileid, storage, located.uri)
        logger.info(
            "Документ %s: снимок %s, исходное имя «%s», тип .%s",
            doc_id, s3_fileid, source_name or "неизвестно",
            located.file_type or "?",
        )

        # ------------------------------- 2. Идемпотентность и запись документа
        # Хеш байтов файла до проверки идемпотентности (NORMALIZER_IDEMPOTENT_BY_HASH):
        # doc_id — хеш пути, и другой файл по тому же пути иначе получал
        # прежний разбор. Считается до транзакции, чтобы не держать строку
        # документа под замком на время чтения файла. Без флага не считается.
        current_hash: Optional[str] = None
        if settings.NORMALIZER_IDEMPOTENT_BY_HASH and operation != "update":
            with telemetry.measure("parse.file_hash"):
                current_hash = result_cache.content_sha256(storage, located.uri)
        with session.begin():
            doc_repo = DocumentRepository(session)
            document = doc_repo.get(doc_id, for_update=True)

            if (document is not None and document.status == "indexed" and operation != "update"
                    and (document.extra_data or {}).get("processing_profile_version") == PROCESSING_PROFILE_VERSION
                    and (document.extra_data or {}).get("page_coverage_version") == PAGE_COVERAGE_VERSION
                    and _same_build(doc_id, document.extra_data or {})
                    and _same_bytes(doc_id, document, current_hash)):
                logger.info("Документ %s уже проиндексирован, отдаём из БД", doc_id)
                fragments = [row_to_fragment(r) for r in ChunkRepository(session).get_by_doc_id(doc_id)]
                cached = build_document_result(
                    s3_fileid, document, fragments, dict(document.extra_data or {})
                )
                finalize(request_id, s3_fileid, cached, dialog_id, event_id)
                return {"status": "already_processed", "doc_id": doc_id}

            # Повтор после отказа сервиса находит документ в pending, который
            # оставила ему прошлая задача этого же файла: это не чужой разбор.
            if document is not None and document.status == "pending" and not outage_since:
                # Порог — жёсткий лимит разбора с запасом, а не таймаут
                # синхронного ответа (900 с): иначе живой часовой разбор
                # считается зависшим и запускается второй раз.
                if doc_repo.is_stale(document, parse_stale_after_seconds()):
                    logger.warning("Документ %s завис в pending, перезапускаем", doc_id)
                else:
                    # Файл сейчас разбирает другая задача (повторная доставка
                    # брокером или другой запрос с тем же файлом). Второй
                    # разбор — двойной OCR на общем GPU. Ждём первый и отдаём
                    # его результат из БД; если он умрёт, документ станет
                    # «зависшим», и следующая попытка начнёт заново.
                    logger.warning(
                        "Документ %s уже разбирается другой задачей — ждём %d с",
                        doc_id, PEER_WAIT_SECONDS,
                    )
                    # Новая задача, а не self.retry: ожидание не должно
                    # тратить бюджет повторов на настоящие ошибки.
                    process_document.apply_async(
                        kwargs={
                            "request_id": request_id, "s3_fileid": s3_fileid,
                            "operation": operation, "dialog_id": dialog_id,
                            "event_id": event_id, **_phase_kwargs(drawing_phase),
                        },
                        countdown=PEER_WAIT_SECONDS,
                        queue=(self.request.delivery_info or {}).get("routing_key")
                        or settings.CELERY_ML_QUEUE,
                    )
                    mark_handed_off(request_id, s3_fileid)
                    return {"status": "waiting_for_peer", "doc_id": doc_id}

            # Прошлый разбор записал фазу чтения чертежей: новый разбор обязан
            # её перезаписать, иначе в extra_data остался бы чужой "partial".
            had_drawing_reading = document is not None and "drawing_reading" in (document.extra_data or {})
            if document is None:
                doc_repo.create({
                    "id": doc_id,
                    "s3_fileid": s3_fileid,
                    "source_path": located.uri,
                    "language": settings.DEFAULT_LANGUAGE,
                    "status": "pending",
                    "extra_data": {},
                })
            else:
                doc_repo.update_metadata(
                    doc_id, status="pending", source_path=located.uri, s3_fileid=s3_fileid
                )

        # Транзакция закрылась без ошибки — документ теперь наш.
        owns_document = True

        # ------------------------------------- 3. Долгие операции (без сессии)
        metadata: Dict[str, Any] = {
            "doc_id": doc_id,
            "s3_fileid": s3_fileid,
            "source_path": located.uri,
            "file_type": located.file_type,
            "language": settings.DEFAULT_LANGUAGE,
            "asset_prefix": f"{settings.ASSETS_PREFIX.rstrip('/')}/{doc_id}/",
        }

        # Хеш байтов до лестницы — ключ кэша её результата
        # (LADDER_RESULT_CACHE). Без флага хеш считается после, как раньше.
        cache_hash: Optional[str] = None
        if settings.LADDER_RESULT_CACHE:
            with telemetry.measure("parse.file_hash"):
                cache_hash = result_cache.content_sha256(storage, located.uri)

        parser = DocumentParserFactory.get_parser(storage)
        # Первая фаза чтения чертежей: лестница не пропускает распознавание
        # растрового чертежа (drawing_route.phase1_keeps_ocr). Пометка — в
        # копии, только для разбора; без фазы — прежний словарь.
        # Быстрый проход (фаза "fast" — явный `drawing_reading="partial"`
        # первого приёма ревизии, LADDER_FAST_PASS): та же первая фаза плюс
        # пометка `fast_pass` — лестница режется до уровня 4.
        phase1_requested = drawing_phase in ("partial", FAST_PHASE) and settings.DRAWING_TWO_PHASE
        # Режим без модели (DRAWING_DEFER_VLM): разбор по запросу RAG (с событием), и полный
        # тоже, — первая фаза без вызовов модели; документ уходит "partial", и RAG ставит его
        # в очередь полного чтения. Без события второй фазы никто не закажет (`ingest/api.py`):
        # такой разбор идёт как прежде.
        if settings.DRAWING_DEFER_VLM and event_id:
            phase1_requested = True
        fast_requested = bool(phase1_requested and drawing_phase == FAST_PHASE and settings.LADDER_FAST_PASS)
        parse_metadata = (
            {**metadata, "drawing_phase": "partial", **({"fast_pass": True} if fast_requested else {})}
            if phase1_requested else metadata
        )
        with telemetry.measure(
            "parse.document", doc_id=doc_id, file_type=located.file_type
        ) as span:
            parse_result = result_cache.parse(
                parser, storage, located.uri, located.file_type, parse_metadata, cache_hash
            )
            span["pages"] = parse_result.page_count or len(parse_result.pages())
            span["parser"] = parse_result.parser_name
        metadata["source_kind"] = parse_result.source_kind
        # Классификация до разбора нужна обработчику чертежей: по ней он
        # понимает, что сам документ — растровый лист, а не текст с
        # картинками. Без этого скан чертежа проходил мимо ветки чертежей.
        metadata["classification"] = (parse_result.ladder or {}).get("classification") or {}

        normalizer = TextNormalizer()
        with telemetry.measure("parse.normalize", doc_id=doc_id) as span:
            fragments, flags = normalizer.normalize_with_flags(parse_result, metadata)
            span["fragments"] = len(fragments)
        # Пометки привязываются к фрагменту по его идентификатору, а не по
        # месту в списке: обработчик чертежей вставляет разбор листа целиком
        # в начало, и позиционное сопоставление уезжает на один фрагмент.
        flags_by_id = {
            fragment.fragment_id: extra for fragment, extra in zip(fragments, flags)
        }

        with telemetry.measure("parse.drawings", doc_id=doc_id):
            processor = DrawingProcessor(storage)
            fragments = processor.enrich_fragments(
                fragments, metadata,
                **({"phase": FAST_PHASE if fast_requested else "partial"} if phase1_requested else {})
            )
            # Крупные листы быстрого прохода, которые Tesseract не читал: со
            # штампом страница учтена, без штампа — дочитывается распознаванием.
            fragments, recovered_flags = _fast_pass_skipped_pages(
                parse_result, fragments, metadata, normalizer, storage, located,
            )
            flags_by_id.update(recovered_flags)
            # Первая фаза что-то отложила (листы прочитаны штампом, вырезки
            # не читались): документ — "partial", сверки с распознаванием нет.
            phase1 = bool(phase1_requested and getattr(processor, "phase1_deferred", False))
            # Лист, отданный чертёжной ветке авансом (LADDER_DRAWING_OVER_OCR):
            # теперь он прочитан, и объём сверяется с распознаванием заново.
            fragments, restored_flags = drawing_route.settle(
                fragments, parse_result, metadata, normalizer, **({"phase1": True} if phase1 else {})
            )
            flags_by_id.update(restored_flags)
        # Быстрый проход (LADDER_FAST_PASS): лестница срезала уровни выше 4 —
        # документ, а не только лист-чертёж, ждёт полного чтения. Поле
        # `drawing_reading` здесь — общая фаза чтения: RAG ставит по нему
        # очередь полного чтения и замену. Офис (без уровней выше 4) не
        # режется и не помечается.
        fast_cut = bool(phase1_requested and ((parse_result.ladder or {}).get("fast_pass") or {}).get("cut_levels"))
        drawing_reading = "partial" if (phase1 or fast_cut) else ("full" if drawing_phase == "full" else None)
        if deferred_state is not None and deferred_state["starved"]:
            # Часть вызовов второй фазы не дождалась места до срока: чтение
            # не полное, RAG попросит его следующей ночью.
            drawing_reading = "partial"

        # Ярлык и его значения — один фрагмент (DOCUMENT_PARTS_MARKUP, по
        # умолчанию выключено). До выдачи идентификаторов и фактов: иначе
        # факты считались бы по фрагменту, которого в контракте уже нет.
        fragments = document_parts.apply(fragments)

        # Идентификаторы, происхождение и факты — после ветки чертежей:
        # она заменяет фрагменты и вставляет разбор листа целиком, и только
        # теперь состав документа окончателен.
        with telemetry.measure("parse.facts", doc_id=doc_id) as span:
            fragments, id_map = finalize_fragments(
                fragments, doc_id, s3_fileid, source_name=source_name,
            )
            span["facts"] = sum(len(f.extracted_facts) for f in fragments)
        flags_by_id = {
            id_map.get(fragment_id, fragment_id): extra
            for fragment_id, extra in flags_by_id.items()
        }

        # ----------------------------------------- 4. Сохранение (транзакция)
        if cache_hash and not located.uri.startswith("s3://"):
            # Тот же sha256, что дал бы compute_file_hash; для S3 поле, как
            # и прежде, пустое.
            file_hash = cache_hash
        elif current_hash:
            # Уже посчитан для проверки идемпотентности, в том числе у S3:
            # без записанного хеша следующая проверка не докажет тот же файл.
            file_hash = current_hash
        else:
            with telemetry.measure("parse.file_hash"):
                file_hash = compute_file_hash(storage, located.uri)
        raw_uri = f"{settings.RAW_PARSE_S3_PREFIX.rstrip('/')}/{doc_id}.json"

        report = page_report(parse_result)
        warnings = build_warnings(parse_result, report["failed_pages"])
        review_required, drawing_warnings = document_quality(fragments)
        if (metadata["classification"].get("genre") == "drawing" and not phase1
                and not any(f.type == "drawing" for f in fragments)):
            # Первая фаза без прочитанного штампа — лист ждёт полного чтения.
            review_required = True
            drawing_warnings.append("DRAWING_NOT_RECOGNIZED")
        if drawing_route.lost(parse_result):
            # Бедный разбор листа не выдаётся за полный: документ на проверку.
            review_required = True
            drawing_warnings.append(drawing_route.WARNING_THIN)
        elif drawing_route.thinner_kept(parse_result):
            # Недостача в пределах допуска: разбор оставлен, но лист всё
            # равно прочитан короче распознавания — тоже на проверку.
            review_required = True
            drawing_warnings.append(drawing_route.WARNING_THIN_KEPT)
        # Победа фоллбэка сама по себе проверки не требует. Наружу уходит
        # результат, у которого текста и подтверждённых страниц не меньше,
        # чем у проигравшего уровня: лестница отдаёт старшинство фоллбэку
        # ровно тогда, когда структурный уровень потерял текст или страницу.
        # Доказать по этим данным, что в выбранном результате чего-то не
        # хватает, нельзя, а звать человека к документу, о котором нечего
        # сказать, — платить за проверку впустую. Деградация остаётся в
        # `degraded`, `fallback_won` и в логе уровня ERROR.
        warnings = list(dict.fromkeys(warnings + drawing_warnings))
        # Сырой ответ парсера (RAW_PARSE_STORE_MODE): не сохранённый — и не
        # упомянутый в extra_data, чтобы ссылка не вела в пустоту.
        if not keep_raw_parse(parse_result, review_required, report["failed_pages"]):
            raw_uri = None
        # Непрочитанные страницы не повод звать человека — дочитать их
        # может только система, — но и документ с ними не разобран целиком:
        # статус остаётся partial, а страницы названы по номерам.
        unread_marked = mark_unread_pages(fragments, parse_result.unread_text_pages)
        if parse_result.unread_text_pages:
            logger.warning(
                "Документ %s: текст не прочитан на страницах %s — помечено фрагментов %d",
                doc_id, parse_result.unread_text_pages, unread_marked,
            )
        # Листы, которые ветка чертежей не читала, — по номерам страниц, а
        # не только внутри текста пометки. Статуса это не меняет: документ
        # с такой пометкой и так partial.
        unread_sheets = skipped_sheet_pages(fragments)
        if unread_sheets:
            marked = mark_unread_sheets(fragments, unread_sheets)
            logger.warning(
                "Документ %s: листы %s не прочитаны моделью — помечено фрагментов %d",
                doc_id, ", ".join(str(page) for page in unread_sheets), marked,
            )
        # Неполнота документа и вызов человека — разные вещи, и до сих пор
        # они были одним флагом. Непрочитанные страницы входят в неполноту:
        # статус partial они ставят, человека не зовут.
        text_incomplete = bool(
            review_required or report["failed_pages"] or report["coverage_unknown"]
            or parse_result.unread_text_pages
        )
        reprocess = drawing_route.reprocess_candidate(warnings, parse_result)
        if settings.LADDER_STRUCTURE_OVER_LENGTH:
            # Качество разбора человека не касается. К человеку документ идёт
            # за решением, которое может принять только он: куда документ
            # относится, как он называется, какая редакция старше. Насколько
            # хорошо прочитан лист — забота системы: это лечится повторным
            # чтением, а не чужими глазами, и платить за проверку каждого
            # недочитанного листа незачем. Всё, из чего складывался этот
            # флаг здесь, — признаки качества разбора (`document_quality`,
            # `drawing_route`), поэтому он снимается целиком.
            #
            # Неполнота при этом не замалчивается: статус остаётся `partial`,
            # предупреждения и `degraded` на месте, пометки отдельных
            # фрагментов (`needs_review`) тоже — по ним качество считают.
            review_required = False
        document_status = "partial" if text_incomplete else "completed"
        mime_type = filetypes.mime_for(located.file_type)
        normalized_hash = normalized_content_hash(fragments)

        # Документ удалили, пока он разбирался или ждал в очереди: результат
        # не сохраняется (надгробие — core/document_delete.py). Проверка — под
        # блокировкой строки: удаление, начатое позже, дождётся сохранения и
        # снимет его само.
        # Без NORMALIZER_DELETE_ENABLED надгробий нет и сохранение прежнее.
        guard_deleted = settings.NORMALIZER_DELETE_ENABLED
        started_at = (document_delete.parse_started_at(get_client(), request_id, task_started)
                      if guard_deleted else task_started)
        try:
            with telemetry.measure("parse.save", doc_id=doc_id), session.begin():
                chunk_repo = ChunkRepository(session)
                doc_repo = DocumentRepository(session)
                if guard_deleted:
                    doc_repo.get(doc_id, for_update=True)
                    if document_delete.tombstoned(get_client(), doc_id, started_at):
                        raise _Tombstoned()

                chunk_repo.delete_by_doc_id(doc_id)
                rows = [
                    fragment_to_row(fragment, doc_id, flags_by_id.get(fragment.fragment_id, {}))
                    for fragment in fragments
                ]
                if rows:
                    chunk_repo.create_chunks_bulk(rows)

                doc_repo.update_metadata(
                    doc_id,
                    status="indexed",
                    file_hash=file_hash,
                    language=metadata["language"],
                )
                ladder = parse_result.ladder or {}
                # С NORMALIZER_FINGERPRINT_REPARSE новый разбор заменяет extra_data
                # целиком: ключи прежнего разбора (`drawing_route` и прочие
                # необязательные) не переживают переразбор, и рядом лежит
                # отпечаток сборки. Без флага — слияние, как прежде.
                fingerprint = build_fingerprint.current() if settings.NORMALIZER_FINGERPRINT_REPARSE else None
                write_extra = (
                    (lambda doc, extra: doc_repo.replace_extra(doc, extra, owned=PARSE_EXTRA_KEYS))
                    if fingerprint is not None else doc_repo.update_extra
                )
                write_extra(doc_id, {
                    **({"build_fingerprint": fingerprint} if fingerprint is not None else {}),
                    # Поля контракта, которые нужно отдать и при повторной
                    # выдаче из БД, без нового разбора.
                    "mime_type": mime_type,
                    "document_status": document_status,
                    "pages_reported": report["pages"],
                    "processed_pages": report["processed_pages"],
                    "failed_pages": report["failed_pages"],
                    "unknown_pages": report["unknown_pages"],
                    # Страницы с блоками, но без прочитанного текста. Отдельно
                    # от unknown_pages: покрытие страниц у них полное.
                    "unread_text_pages": parse_result.unread_text_pages,
                    # Страницы-чертежи, которые модель не читала (предел
                    # DRAWING_MAX_SHEETS или остаток срока задачи).
                    "unread_sheet_pages": unread_sheets,
                    "page_coverage_version": PAGE_COVERAGE_VERSION,
                    "warnings": warnings,
                    "processing_profile_version": PROCESSING_PROFILE_VERSION,
                    "review_required": review_required,
                    # Текст документа неполон — независимо от того, зовут ли
                    # человека. По этому полю считают качество разбора, а не
                    # загрузку людей, и оно же отбирает документы на повторное
                    # чтение (`quality_reprocess` называет причины).
                    "text_incomplete": text_incomplete,
                    "quality_reprocess": reprocess,
                    "normalized_content_hash": normalized_hash,
                    "parsed_pages_count": parse_result.page_count or len(parse_result.pages()),
                    "total_fragments": len(fragments),
                    "parser": parse_result.parser_name,
                    "source_kind": parse_result.source_kind,
                    "is_fallback": parse_result.is_fallback,
                    "needs_review": sum(1 for f in fragments if f.review_required),
                    "raw_parse_uri": raw_uri,
                    "last_operation": operation,
                    # Как выбирался уровень — рядом с документом, а не только в
                    # логе воркера и в сыром JSON. Без этого на вопрос «почему в
                    # ответе OCR, а не разбор» нельзя ответить, не имея доступа
                    # к хранилищу.
                    "chosen_level": ladder.get("chosen_level"),
                    "chosen_strategy": ladder.get("chosen_strategy"),
                    "ladder_attempts": ladder.get("attempts") or [],
                    "fallback_won": bool(ladder.get("fallback_won")),
                    # Итог сверки чертёжного разбора с распознаванием — только
                    # у листов, где она была (LADDER_DRAWING_OVER_OCR).
                    **({"drawing_route": ladder["drawing_route"]}
                       if ladder.get("drawing_route") else {}),
                    "degraded": list(parse_result.degraded),
                    "text_layer_stats": parse_result.text_layer_stats or {},
                    # Время каждой операции рядом с документом: по нему видно,
                    # где именно он провёл время, без похода в логи воркера.
                    "timings_ms": dict(timings),
                    # Фаза чтения чертежей (DRAWING_TWO_PHASE). Ключ пишется,
                    # когда фаза есть или была у прошлого разбора (тогда — None).
                    **({"drawing_reading": drawing_reading}
                       if drawing_reading or had_drawing_reading else {}),
                })
                document = doc_repo.get(doc_id)
                doc_metadata = document_to_metadata(document)
        except _Tombstoned:
            logger.warning("Документ %s удалён во время разбора — результат отброшен", doc_id)
            document_delete.discard_tombstoned(
                s3_fileid, doc_id, storage=storage, session_factory=SessionLocal)
            finalize(request_id, s3_fileid,
                     document_delete.deleted_document(s3_fileid, doc_id), dialog_id, event_id)
            return {"status": "discarded_deleted", "doc_id": doc_id}

        # ------------------------------------------ 5. Сырой результат парсера
        try:
            if raw_uri is not None:
                storage.write_file(
                    raw_uri,
                    json.dumps(parse_result.model_dump(mode="json"), ensure_ascii=False).encode("utf-8"),
                )
        except Exception as exc:  # noqa: BLE001 — не повод терять обработанный документ
            logger.warning("Не удалось сохранить сырой результат %s: %s", raw_uri, exc)

        # -------------------------------------------------- 6. Ответ по файлу
        result = DocumentResult(
            s3_fileid=s3_fileid,
            status=document_status,
            content_hash=f"sha256:{file_hash}" if file_hash else None,
            normalized_content_hash=normalized_hash,
            mime_type=mime_type,
            pages=report["pages"],
            processed_pages=report["processed_pages"],
            failed_pages=report["failed_pages"],
            unknown_pages=report["unknown_pages"],
            document_metadata=doc_metadata,
            fragments=fragments,
            warnings=warnings,
            processing_profile_version=PROCESSING_PROFILE_VERSION,
            review_required=review_required,
            text_incomplete=text_incomplete,
            unread_text_pages=parse_result.unread_text_pages,
            build_fingerprint=fingerprint,
            drawing_reading=drawing_reading,
        ).model_dump(mode="json")
        finalize(request_id, s3_fileid, result, dialog_id, event_id)
        # Удаление прошло между сохранением и публикацией: его чистка Redis
        # могла опередить эту запись — результат заменяется пустым.
        if guard_deleted and document_delete.tombstoned(get_client(), doc_id, started_at):
            put_document_result(
                request_id, s3_fileid, document_delete.deleted_document(s3_fileid, doc_id))

        if parse_result.degraded:
            logger.error(
                "Документ %s разобран с деградацией: %s",
                doc_id, "; ".join(parse_result.degraded),
            )
        logger.info("Документ %s обработан: %d фрагментов", doc_id, len(fragments))
        return {"status": "success", "doc_id": doc_id, "fragments": len(fragments)}

    except outage.ServiceOutage as exc:
        # Сервис разбора лежит (PARSE_REQUEUE_ON_OUTAGE): документ ставится
        # в очередь заново новой задачей — повторы CELERY_TASK_MAX_RETRIES не
        # тратятся, результат не пишется, и RAG видит файл «в обработке».
        # Документ остаётся pending: следующая задача узнаёт его по outage_since.
        since = outage_since or time.time()
        logger.warning(
            "Документ %s: %s — повтор через %d с (отказ длится %.0f с)",
            doc_id, exc, settings.PARSE_OUTAGE_RETRY_SECONDS, time.time() - since,
        )
        try:
            process_document.apply_async(
                kwargs={
                    "request_id": request_id, "s3_fileid": s3_fileid,
                    "operation": operation, "dialog_id": dialog_id,
                    "event_id": event_id, "outage_since": since,
                    **_phase_kwargs(drawing_phase),
                },
                countdown=settings.PARSE_OUTAGE_RETRY_SECONDS,
                queue=(self.request.delivery_info or {}).get("routing_key")
                or settings.CELERY_ML_QUEUE,
            )
        except Exception as requeue_error:  # noqa: BLE001 — брокер лежит: файл не теряется
            logger.error("Повтор %s не поставлен: %s", s3_fileid, requeue_error)
            if owns_document:
                _mark_error(session, doc_id)
            finalize(request_id, s3_fileid, build_error_document(
                s3_fileid, doc_id, located.uri if located else "",
                ParserUnavailable(str(exc)), self.request.retries + 1,
            ), dialog_id, event_id)
            return {"status": "error", "doc_id": doc_id, "reason": "outage"}
        mark_handed_off(request_id, s3_fileid)
        return {"status": "requeued_on_outage", "doc_id": doc_id}

    except SoftTimeLimitExceeded as exc:
        logger.error("Мягкий таймаут на документе %s", doc_id)
        if owns_document:
            _mark_error(session, doc_id)
        finalize(request_id, s3_fileid, build_error_document(
            s3_fileid, doc_id, located.uri if located else "", exc,
            self.request.retries + 1,
        ), dialog_id, event_id)
        return {"status": "error", "doc_id": doc_id, "reason": "timeout"}

    except Exception as exc:  # noqa: BLE001
        logger.error("Обработка %s не удалась: %s", s3_fileid, exc, exc_info=True)
        if owns_document:
            _mark_error(session, doc_id)

        if self.request.retries < self.max_retries:
            countdown = 60 * (self.request.retries + 1)
            logger.info("Повтор %s через %d с", s3_fileid, countdown)
            # Пока повтор ждёт в очереди, файл не «пропавший».
            mark_handed_off(request_id, s3_fileid)
            raise self.retry(exc=exc, countdown=countdown)

        logger.critical("Документ %s окончательно не обработан", doc_id)
        finalize(request_id, s3_fileid, build_error_document(
            s3_fileid, doc_id, located.uri if located else "", exc,
            self.request.retries + 1,
        ), dialog_id, event_id)
        return {"status": "error", "doc_id": doc_id, "reason": str(exc)}

    finally:
        deferred_scope.__exit__(None, None, None)
        outage_scope.__exit__(None, None, None)
        deadline_scope.__exit__(None, None, None)
        timings_scope.__exit__(None, None, None)
        session.close()


def _hold_for_night(task, request_id, s3_fileid, operation, dialog_id, event_id,
                    outage_since, drawing_phase, hold_count) -> bool:
    """
    DEFERRED_DAY_HOLD: задача второй фазы, начавшаяся в рабочие часы,
    ставит себя заново к их концу (шаг не больше 30 мин) — воркер не стоит
    весь день в ожидании места. Счётчик свой (`hold_count`), после
    DEFERRED_DAY_HOLD_MAX задача идёт как есть. True — задача переставлена.
    """
    if not settings.DEFERRED_DAY_HOLD or hold_count >= settings.DEFERRED_DAY_HOLD_MAX:
        return False
    wait = gpu_gate.seconds_until_free()
    if wait <= 0:
        return False
    countdown = int(min(1800, max(1, wait)))
    try:
        process_document.apply_async(
            kwargs={
                "request_id": request_id, "s3_fileid": s3_fileid,
                "operation": operation, "dialog_id": dialog_id, "event_id": event_id,
                **({"outage_since": outage_since} if outage_since else {}),
                "drawing_phase": drawing_phase, "hold_count": hold_count + 1,
            },
            countdown=countdown,
            queue=(task.request.delivery_info or {}).get("routing_key")
            or settings.CELERY_DEFERRED_QUEUE or settings.CELERY_ML_QUEUE,
        )
    except Exception as exc:  # noqa: BLE001 — брокер лежит: читаем сейчас
        logger.error("Вторая фаза %s не отложена до ночи: %s", s3_fileid, exc)
        return False
    logger.info("Вторая фаза %s: рабочие часы — повтор через %d с (отложено %d раз)",
                s3_fileid, countdown, hold_count + 1)
    mark_handed_off(request_id, s3_fileid)
    return True


def _fast_pass_skipped_pages(
    parse_result: ParseResult, fragments: List[Fragment], metadata: Dict[str, Any],
    normalizer, storage, located: LocatedFile,
):
    """
    Листы, которые быстрый проход не отдал Tesseract (FAST_PASS_DRAWING_OCR_MAX_PIXELS).

    Лист с прочитанным штампом (фрагмент `drawing` на его странице) учтён:
    страница идёт в `confirmed_blank_pages`, до полного чтения её содержание —
    карточка штампа. Лист без штампа (модель не ответила, геометрия выключена)
    дочитывается распознаванием здесь же: потолок — рычаг скорости, а не
    повод терять текст. Страница, которую не прочитало и распознавание,
    остаётся неучтённой — документ честно неполный.
    """
    report = (parse_result.ladder or {}).get("fast_pass") or {}
    skipped = [int(page) for page in report.get("ocr_skipped_pages") or []]
    if not skipped:
        return fragments, {}
    stamped = {
        int(fragment.position.page) for fragment in fragments
        if fragment.type == "drawing" and fragment.position is not None
    }
    blank = [page for page in skipped if page in stamped]
    missing = [page for page in skipped if page not in stamped]
    parse_result.confirmed_blank_pages = sorted(set(parse_result.confirmed_blank_pages) | set(blank))
    if not missing:
        return fragments, {}
    from core.providers.tesseract_fallback import TesseractFallbackProvider

    provider = TesseractFallbackProvider(storage=storage)
    blocks = []
    for page in missing:
        try:
            # По странице: диапазон рендера не тянет за собой весь PDF.
            blocks.extend(provider.parse_pages(located.uri, [page], located.file_type))
        except (SoftTimeLimitExceeded, deadline.Cancelled):
            raise
        except Exception as exc:  # noqa: BLE001 — страница остаётся неучтённой
            logger.error("Быстрый проход: лист %s стр. %d не дочитан: %s", located.uri, page, exc)
    report["ocr_recovered_pages"] = missing
    if not blocks:
        return fragments, {}
    for block in blocks:
        block.is_fallback = True
        block.method = block.method or "tesseract"
    recovered = ParseResult(
        blocks=blocks, is_fallback=True, parser_name="plain_ocr",
        source_kind=parse_result.source_kind, page_count=len({block.page for block in blocks}),
    )
    # Страницы дочитанного листа видны покрытию страниц документа.
    parse_result.blocks = list(parse_result.blocks) + list(blocks)
    new_fragments, flags = normalizer.normalize_with_flags(recovered, metadata)
    known = {fragment.fragment_id for fragment in fragments}
    extra: Dict[str, Dict[str, Any]] = {}
    for fragment, flag in zip(new_fragments, flags):
        # Нормализатор нумерует с начала: свой суффикс, иначе номер совпадёт.
        fragment_id = f"{fragment.fragment_id}-ocr"
        while fragment_id in known:
            fragment_id += "x"
        fragment.fragment_id = fragment_id
        known.add(fragment_id)
        fragments.append(fragment)
        extra[fragment_id] = flag
    logger.info("Быстрый проход %s: листы %s без штампа дочитаны распознаванием, фрагментов %d",
                located.uri, missing, len(extra))
    return fragments, extra


def _phase_kwargs(drawing_phase: str) -> Dict[str, Any]:
    """Фаза чтения чертежей в повторе задачи — только если она есть: без неё
    сообщение задачи прежнее."""
    return {"drawing_phase": drawing_phase} if drawing_phase else {}


def _mark_error(session, doc_id: str) -> None:
    try:
        session.rollback()
        with session.begin():
            DocumentRepository(session).update_status(doc_id, "error")
    except Exception as exc:  # noqa: BLE001
        logger.error("Не удалось выставить статус error для %s: %s", doc_id, exc)
