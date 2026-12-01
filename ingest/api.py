"""
HTTP-интерфейс Parser по контракту RAG <-> Parser.

    POST /internal/v1/parse                      синхронная обработка
    POST /internal/v1/parse/background           фоновая обработка (202)
    GET  /internal/v1/parse/results/{request_id} готовность и результат
    GET  /health, GET /metrics

Ручки рассчитаны на внутреннюю сеть контейнеров. При
NORMALIZER_REQUIRE_TOKEN=true все ручки, кроме /health и /metrics, требуют
`Authorization: Bearer <NORMALIZER_API_TOKEN>` (core/api_auth.py). Наружу
порты публиковать не следует.

    DELETE /internal/v1/documents/{s3_fileid}    удаление документа отовсюду
                                                 (NORMALIZER_DELETE_ENABLED)

Сторона RAG. Фоновый разбор (события жизненного цикла, `event_id`) уходит в
очередь `CELERY_ML_QUEUE`, синхронный (вложения чата, `dialog_id`) — в
`CELERY_INTERACTIVE_QUEUE`, если она задана (`parse_queue`). По задаче на
файл: `ingest.tasks.process_document`. Состояние запроса лежит в Redis
(`core.result_aggregator`, срок `RESULT_TTL_SECONDS`), статусы запроса —
`queued`, `processing`, `completed`, `partial`, `error`
(`core.models.contract.RequestStatus`). Синхронная ручка ждёт итог не дольше
`PROCESSING_TIMEOUT_SECONDS`, затем отвечает 504 с текущим состоянием.

Штатно RAG забирает результат опросом GET results. Push-доставка
(`RESULT_DELIVERY_TYPE`, для HTTP — `RESULT_CALLBACK_URL` на
`POST /internal/v1/parser/results` RAG) выключена по умолчанию, см.
`core.result_delivery`. Изменения контракта — `docs/PARSER-CONTRACT-CHANGES.md`.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from core import api_auth, logging_setup, telemetry
from core.config import settings
from core.models.api import BackgroundParseRequest, HealthResponse, ParseRequest
from core.models.intake import IntakeFile
from core.models.contract import (
    BackgroundAcceptedResponse,
    DocumentResult,
    ParseResponse,
    ParserError,
    ResultsResponse,
    SyncPendingResponse,
)
from core.result_aggregator import get_request_state, init_request_state
from core.workspace import configure_process_tempdir

# Временные файлы процесса — в том сервиса, а не на слой контейнера.
configure_process_tempdir()
logging_setup.configure("parser")

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Parser API",
    description="Нормализация документов: текст, таблицы, формулы, чертежи",
    version="1.0.0",
)
telemetry.install_metrics_endpoint(app)
app.add_event_handler("startup", api_auth.ensure_configured)
api_auth.protect_docs(app)
# Все ручки, кроме проб /health и /metrics, — под общим токеном (core/api_auth.py).
PROTECTED = [Depends(api_auth.require_api_token)]

SYNC_POLL_INTERVAL = 0.5
ACTIVE_STATUSES = ("queued", "processing")


# ===========================================================================
# Вспомогательное
# ===========================================================================

def parse_queue(interactive: bool) -> str:
    """
    Очередь Celery для разбора.

    Синхронный разбор (вложение в чате, пользователь ждёт) идёт в
    CELERY_INTERACTIVE_QUEUE, если она задана: её слушает отдельный воркер,
    и пакетная переобработка его не занимает. Фоновый и пакетный разбор —
    всегда в CELERY_ML_QUEUE.
    """
    if interactive and settings.CELERY_INTERACTIVE_QUEUE:
        return settings.CELERY_INTERACTIVE_QUEUE
    return settings.CELERY_ML_QUEUE


def drawing_phase(request: BackgroundParseRequest) -> str:
    """
    Фаза чтения чертежей фонового запроса (DRAWING_TWO_PHASE).

    "full" — запрошено полное чтение (вторая фаза от RAG); называется в
    ответе всегда, чтобы RAG закрыл отложенный лист и после отката флага.
    "partial" — первая фаза: только с флагом и только у запроса RAG с
    событием жизненного цикла. У цепочки приёма (Data Gateway -> Quality
    Gate -> Parser) события нет, и первой фазой она не читается: второй
    фазы для неё никто не закажет. Пусто — разбор как прежде.
    """
    if request.drawing_reading == "full":
        return "full"
    if settings.DRAWING_TWO_PHASE and request.event_id:
        # Быстрый проход — только по явному `drawing_reading="partial"`: его
        # RAG ставит лишь первому приёму новой ревизии актива. Переобработка,
        # update Backend той же ревизии и повтор модератором приходят без
        # поля и быстрым проходом не бывают — по самому запросу их не отличить.
        if request.drawing_reading == "partial" and fast_pass_enabled():
            return FAST_PHASE
        return "partial"
    return ""



# Фаза задачи «быстрый проход» — та же строка, что
# `core.ladder.drawing_route.FAST_PHASE` (лестница здесь не импортируется).
FAST_PHASE = "fast"


def fast_pass_enabled() -> bool:
    """LADDER_FAST_PASS действует только вместе с DRAWING_TWO_PHASE."""
    return bool(settings.LADDER_FAST_PASS and settings.DRAWING_TWO_PHASE)


def background_queue(phase: str) -> str:
    """
    Очередь фонового разбора: полное чтение чертежей — в CELERY_DEFERRED_QUEUE
    (только с DRAWING_TWO_PHASE и заданной очередью), чтобы свежий приём на
    ml_gpu не ждал за ночным дочитыванием. Иначе — как прежде.
    """
    if phase == "full" and settings.DRAWING_TWO_PHASE and settings.CELERY_DEFERRED_QUEUE:
        return settings.CELERY_DEFERRED_QUEUE
    return parse_queue(interactive=False)


def _dispatch(
    request_id: str,
    items: List[IntakeFile],
    dialog_id: str = "",
    event_id: str = "",
    *,
    queue: str,
    drawing_phase: str = "",
) -> None:
    """
    Ставит по задаче на каждый файл пакета — со своей операцией.

    В фоне задача несёт `event_id` события жизненного цикла, в синхронном
    разборе — `dialog_id`. Технического `dialog_id=event_id` больше нет.
    Очередь задаётся явно (см. parse_queue): явная очередь при постановке
    сильнее и `queue=` в декораторе задачи, и task_routes. Повтор задачи
    (self.retry) остаётся в той же очереди.
    """
    from ingest.tasks import process_document

    for item in items:
        task = process_document.apply_async(
            kwargs={
                "request_id": request_id,
                "s3_fileid": item.s3_fileid,
                "operation": item.operation,
                "dialog_id": dialog_id,
                "event_id": event_id,
                # Фаза чтения чертежей — только если она есть: без флага
                # сообщение задачи прежнее.
                **({"drawing_phase": drawing_phase} if drawing_phase else {}),
            },
            queue=queue,
        )
        logger.info(
            "Задача %s поставлена для файла %s (%s) в очередь %s",
            task.id, item.s3_fileid, item.operation, queue,
        )


def _existing_request(
    request_id: str,
    operations: Dict[str, str],
    event_id: str = "",
    dialog_id: str = "",
    drawing_reading: str = "",
) -> Optional[Dict[str, Any]]:
    """
    Состояние уже известного запроса, если повтор POST относится к нему же.

    Повтор POST с request_id уже готового запроса не инициализирует
    состояние заново: иначе результат стирается, и файл разбирается ещё
    раз (на GPU — повторный OCR). Поэтому:

    - запроса нет или он закончился ошибкой — None, запуск заново
      (повтор после ошибки — это и есть ретрай RAG с тем же request_id);
    - запрос ещё идёт — 409 по контракту;
    - запрос готов (completed/partial), те же файлы с теми же операциями и
      те же event_id/dialog_id — возвращается его состояние, разбор не ставится;
    - готовый запрос с другим содержимым — 409: это чужой запрос.
    """
    state = get_request_state(request_id)
    if state is None or state["status"] == "error":
        return None
    if state["status"] in ACTIVE_STATUSES:
        raise HTTPException(
            status_code=409,
            detail=f"Запрос {request_id} уже выполняется. Используйте новый request_id.",
        )
    stored_ops = state.get("operations") or {
        fileid: state.get("operation") for fileid in state.get("s3_fileids") or []
    }
    same = (
        stored_ops == operations
        and (state.get("event_id") or "") == (event_id or "")
        and (state.get("dialog_id") or "") == (dialog_id or "")
        # Тот же id с другим запросом чтения чертежей — чужой запрос.
        and (state.get("drawing_reading") or "") == (drawing_reading or "")
    )
    if not same:
        raise HTTPException(
            status_code=409,
            detail=f"Запрос {request_id} уже существует с другим содержимым. "
                   "Используйте новый request_id.",
        )
    logger.info(
        "Повтор запроса %s (статус %s) — отдаём текущее состояние без нового разбора",
        request_id, state["status"],
    )
    return state


def _documents(state: Dict[str, Any]) -> List[DocumentResult]:
    documents: List[DocumentResult] = []
    for raw in state.get("documents", []):
        try:
            documents.append(DocumentResult(**raw))
        except Exception as exc:  # noqa: BLE001
            logger.error("Документ в состоянии запроса не проходит валидацию: %s", exc)
    return documents


# ===========================================================================
# Ручки контракта
# ===========================================================================

@app.post("/internal/v1/parse", response_model=ParseResponse, dependencies=PROTECTED)
async def parse_sync(request: ParseRequest):
    """
    Синхронная обработка: ответ отдаётся, когда готовы все файлы пакета.
    Если обработка не уложилась в PROCESSING_TIMEOUT_SECONDS, возвращается
    504 с текущим состоянием — результат при этом никуда не пропадает и
    остаётся доступен через /internal/v1/parse/results/{request_id}.
    """
    existing = await asyncio.to_thread(
        _existing_request, request.request_id,
        {fileid: "create" for fileid in request.s3_fileid},
        dialog_id=request.dialog_id,
    )
    if existing is None:
        items = [IntakeFile(s3_fileid=fileid) for fileid in request.s3_fileid]
        await asyncio.to_thread(
            init_request_state,
            request.request_id, request.s3_fileid, "create",
            dialog_id=request.dialog_id,
        )
        await asyncio.to_thread(
            _dispatch, request.request_id, items, request.dialog_id, "",
            queue=parse_queue(interactive=True),
        )

    deadline = asyncio.get_event_loop().time() + settings.PROCESSING_TIMEOUT_SECONDS
    while True:
        state = await asyncio.to_thread(get_request_state, request.request_id)
        if state and state["status"] not in ACTIVE_STATUSES:
            return ParseResponse(
                request_id=request.request_id,
                dialog_id=request.dialog_id,
                documents=_documents(state),
            )
        if asyncio.get_event_loop().time() >= deadline:
            logger.warning("Синхронный запрос %s не уложился в таймаут", request.request_id)
            partial = SyncPendingResponse(
                request_id=request.request_id,
                dialog_id=request.dialog_id,
                status="processing",
                documents=_documents(state) if state else [],
                error=ParserError(
                    reason_code="PARSER_TIMEOUT",
                    message="Обработка не завершилась в отведённое время, "
                            "результат доступен через "
                            "/internal/v1/parse/results/{request_id}",
                    retryable=True,
                ),
            )
            return JSONResponse(status_code=504, content=partial.model_dump(mode="json"))
        await asyncio.sleep(SYNC_POLL_INTERVAL)


@app.post(
    "/internal/v1/parse/background",
    response_model=BackgroundAcceptedResponse,
    status_code=202,
    dependencies=PROTECTED,
)
async def parse_background(request: BackgroundParseRequest):
    """Фоновая обработка: сразу 202, результат забирается поллингом."""
    items = request.items
    operations = {item.s3_fileid: item.operation for item in items}
    # Операция пакета осталась в контракте одним полем: когда файлы просят
    # разное, общей операции у пакета нет, и выдумывать её нельзя.
    common = next(iter(set(operations.values()))) if len(set(operations.values())) == 1 else None

    existing = await asyncio.to_thread(
        _existing_request, request.request_id, operations,
        event_id=request.event_id,
        **({"drawing_reading": "full"} if request.drawing_reading == "full" else {}),
    )
    # Повтор готового запроса — тот же 202 без нового разбора. Статус в
    # подтверждении остаётся "queued": клиент RAG принимает в нём только
    # это значение, а настоящее состояние отдаёт GET results.
    if existing is None:
        await asyncio.to_thread(
            init_request_state,
            request.request_id, [item.s3_fileid for item in items], common,
            operations=operations, event_id=request.event_id,
            **({"drawing_reading": "full"} if request.drawing_reading == "full" else {}),
        )
        phase = drawing_phase(request)
        await asyncio.to_thread(
            _dispatch, request.request_id, items, "", request.event_id,
            queue=background_queue(phase),
            **({"drawing_phase": phase} if phase else {}),
        )

    return BackgroundAcceptedResponse(
        request_id=request.request_id,
        event_id=request.event_id,
        operation=common,
        accepted=True,
        status="queued",
    )


@app.get(
    "/internal/v1/parse/results/{request_id}",
    response_model=ResultsResponse,
    dependencies=PROTECTED,
)
async def parse_results(request_id: str):
    """Статус и результат фоновой задачи."""
    state = await asyncio.to_thread(get_request_state, request_id)
    if state is None:
        raise HTTPException(
            status_code=404,
            detail=f"Запрос {request_id} не найден: он не создавался или истёк срок хранения.",
        )

    return ResultsResponse(
        request_id=state["request_id"],
        event_id=state.get("event_id", ""),
        operation=state.get("operation"),
        status=state["status"],
        documents=_documents(state),
        error=_first_error(state) if state["status"] in ("error", "partial") else None,
    )


@app.delete("/internal/v1/documents/{s3_fileid:path}", dependencies=PROTECTED)
async def delete_document(s3_fileid: str):
    """
    Удаление документа отовсюду: строки БД, решения приёма, копии в Redis,
    картинки MinerU, запись кэша лестницы (core/document_delete.py).

    Идемпотентно: уже удалённое — 200 со статусом `absent`. Сбой части
    хранилищ — 500 с отчётом (`partial`), повтор безопасен. Флаг
    NORMALIZER_DELETE_ENABLED выключен — 501.
    """
    if not settings.NORMALIZER_DELETE_ENABLED:
        raise HTTPException(
            status_code=501,
            detail="Удаление документов выключено (NORMALIZER_DELETE_ENABLED=false).",
        )
    fileid = s3_fileid.strip()
    if not fileid:
        raise HTTPException(status_code=422, detail="Пустой s3_fileid")

    from core.db.session import SessionLocal
    from core.document_delete import delete_document as drop
    from core.providers.storage import StorageProviderFactory
    from core.result_aggregator import get_client

    report = await asyncio.to_thread(
        drop, fileid,
        session_factory=SessionLocal,
        redis_client=get_client(),
        storage=StorageProviderFactory.default(),
    )
    body = report.as_dict()
    return JSONResponse(status_code=500 if report.errors else 200, content=body)


def _first_error(state: Dict[str, Any]) -> ParserError:
    """
    Ошибка пакета — объект, а не строка: по коду причины потребитель
    решает, повторять запрос или отправлять файл человеку.
    """
    for raw in state.get("documents", []):
        if raw.get("error"):
            return ParserError.coerce(raw["error"])
        metadata = raw.get("document_metadata") or {}
        if metadata.get("status") == "error":
            return ParserError(
                reason_code="INTERNAL_ERROR",
                message=f"Документ {metadata.get('doc_id')} обработан с ошибкой",
            )
    return ParserError(
        reason_code="EXTRACTION_FAILED",
        message="Часть документов обработана не полностью",
    )


# ===========================================================================
# Служебное
# ===========================================================================

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Проверяет зависимости, а не только то, что процесс жив."""
    def _probe() -> Dict[str, bool]:
        checks = {"redis": False, "database": False}
        try:
            from core.result_aggregator import get_client
            get_client().ping()
            checks["redis"] = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Redis недоступен: %s", exc)
        try:
            from sqlalchemy import text
            from core.db.session import engine
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            checks["database"] = True
        except Exception as exc:  # noqa: BLE001
            logger.warning("БД недоступна: %s", exc)
        return checks

    dependencies = await asyncio.to_thread(_probe)
    status = "ok" if all(dependencies.values()) else "degraded"
    return HealthResponse(status=status, service="parser", dependencies=dependencies)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # errors() кладёт в ctx само исключение, а json.dumps его не умеет:
    # без jsonable_encoder любая ошибка своего валидатора превращала
    # честные 422 в 500.
    errors = jsonable_encoder(exc.errors())
    logger.warning("Ошибка валидации %s: %s", request.url.path, errors)
    return JSONResponse(
        status_code=422,
        content={"detail": "Validation error", "errors": errors},
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error("Необработанная ошибка на %s: %s", request.url.path, exc, exc_info=True)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("ingest.api:app", host="0.0.0.0", port=settings.API_PORT, reload=True)
