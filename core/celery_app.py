"""
Приложение Celery: очереди, маршрутизация, таймауты.

Брокер и хранилище результатов — Redis (`CELERY_BROKER_URL`,
`CELERY_RESULT_BACKEND`). Один модуль обслуживает три роли воркеров,
различаются они очередью в `-Q`:

* `celery_worker` — очередь `CELERY_ML_QUEUE` (ml_gpu), фоновый и пакетный
  разбор `ingest.tasks.process_document`: MinerU, OCR, чертежи через Qwen-VL.
  Одна задача за раз (`--concurrency=1`).
* `interactive_worker` — очередь `CELERY_INTERACTIVE_QUEUE` (interactive),
  та же задача разбора, но для синхронной ручки `/internal/v1/parse`
  (вложения чата). Поднимается override-файлом
  `docker-compose.interactive*.yml`; без него `CELERY_INTERACTIVE_QUEUE`
  пуста и синхронный разбор идёт в ml_gpu.
* `intake_worker` — очередь `CELERY_INTAKE_QUEUE` (intake), приём файла
  `core.intake.tasks.process_intake_file`: Data Gateway и Quality Gate,
  `INTAKE_WORKER_CONCURRENCY` задач параллельно.

Задачи ставят HTTP-сервисы: `ingest_api` (`ingest.api._dispatch`) и
`data_gateway` (`core.intake.tasks.dispatch`).
"""

import logging

from celery import Celery
from celery.signals import worker_process_shutdown, worker_ready
from kombu import Queue

from core.config import settings
from core.workspace import configure_process_tempdir

# Воркер — главный производитель временных файлов (выкачанные из S3
# исходники, растры страниц), поэтому каталог задаётся до старта задач.
configure_process_tempdir()


def broker_visibility_timeout() -> int:
    """Срок возврата неподтверждённой задачи брокером, с.

    Не меньше 2 × PARSE_TASK_TIME_LIMIT: задача с запасом успевает
    завершиться (или быть убитой по лимиту) раньше, чем брокер отдаст её
    второму воркеру, а повторная доставка видит документ уже зависшим.
    """
    floor = 2 * settings.PARSE_TASK_TIME_LIMIT
    return max(settings.CELERY_VISIBILITY_TIMEOUT or floor, floor)

app = Celery(
    "normalizer",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone=settings.TZ,
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,          # GPU-задачи не копим в воркере
    task_time_limit=settings.CELERY_TASK_TIME_LIMIT,
    task_soft_time_limit=settings.CELERY_TASK_SOFT_TIME_LIMIT,
    result_expires=settings.RESULT_TTL_SECONDS,
    # С acks_late Redis возвращает неподтверждённую задачу в очередь через
    # visibility_timeout (по умолчанию 3600 с). Разбор живёт до
    # PARSE_TASK_TIME_LIMIT (3900 с), и долгий скан получил бы второго
    # исполнителя — двойной OCR на занятом GPU. Срок берётся с запасом.
    broker_transport_options={"visibility_timeout": broker_visibility_timeout()},
)

# Очереди объявляются здесь, иначе `celery worker -Q ml_gpu` слушает
# очередь, в которую никто не пишет.
#
# Приём и разбор живут в разных очередях намеренно. Приём — это чтение,
# открытие формата и быстрый OCR двух страниц: работа лёгкая, её можно
# вести в несколько потоков. Разбор занимает GPU и идёт по одному
# документу. В общей очереди пачка сканов на приёме встаёт за чертежом,
# который модель читает семь минут, — и приём, который сам по себе быстр,
# ждёт вместе с ней.
app.conf.task_default_queue = "default"
app.conf.task_queues = (
    Queue("default", routing_key="default"),
    Queue(settings.CELERY_ML_QUEUE, routing_key=settings.CELERY_ML_QUEUE),
    Queue(settings.CELERY_INTAKE_QUEUE, routing_key=settings.CELERY_INTAKE_QUEUE),
)
# Синхронный разбор (вложения чата) — своя очередь и свой воркер. Иначе
# вложение, которое без нагрузки разбирается за полсекунды, встаёт в
# ml_gpu за пакетной переобработкой чертежей (минуты на задачу), и RAG
# перестаёт его ждать. Маршрут задаётся не здесь, а явной очередью при
# постановке (ingest.api._dispatch): задача одна и та же, различается
# только вызвавшая её ручка.
if settings.CELERY_INTERACTIVE_QUEUE:
    app.conf.task_queues += (
        Queue(settings.CELERY_INTERACTIVE_QUEUE,
              routing_key=settings.CELERY_INTERACTIVE_QUEUE),
    )
# Очередь полного чтения чертежей (вторая фаза, DRAWING_TWO_PHASE): маршрут
# — явной очередью при постановке (ingest.api.background_queue), здесь только
# объявление, чтобы её слушал свой воркер.
if settings.DRAWING_TWO_PHASE and settings.CELERY_DEFERRED_QUEUE:
    app.conf.task_queues += (
        Queue(settings.CELERY_DEFERRED_QUEUE, routing_key=settings.CELERY_DEFERRED_QUEUE),
    )
app.conf.task_routes = {
    "ingest.tasks.process_document": {"queue": settings.CELERY_ML_QUEUE},
    "core.intake.tasks.process_intake_file": {"queue": settings.CELERY_INTAKE_QUEUE},
}

app.autodiscover_tasks(["ingest", "core.intake"])

# Задачи живут в пакете ingest — импорт нужен, чтобы они зарегистрировались
# при запуске воркера как `celery -A core.celery_app`.
for _module in ("ingest.tasks", "core.intake.tasks"):  # pragma: no cover
    try:
        __import__(_module)
    except Exception as _exc:  # noqa: BLE001
        # API-контейнеру задачи при импорте не нужны, но молчать нельзя:
        # ровно так когда-то и потерялась регистрация process_document.
        logging.getLogger(__name__).warning(
            "Задачи %s не импортировались: %s", _module, _exc
        )


@worker_ready.connect
def _start_metrics(**_kwargs):  # pragma: no cover — сигнал Celery
    """
    Метрики воркера. У сервисов FastAPI их отдаёт ручка /metrics, а у
    воркера своего веб-сервера нет — поднимаем отдельный порт.
    """
    from core import telemetry

    telemetry.start_metrics_server(settings.METRICS_WORKER_PORT)
    fast_pass_startup_note()


def fast_pass_startup_note() -> str:
    """
    Строка в лог при старте воркера с LADDER_FAST_PASS: быстрый разбор
    помечается `partial`, и полным он станет, только если RAG поставит его в
    очередь полного чтения и заменит. Без двух флагов RAG документ навсегда
    остаётся с быстрым разбором. Пусто — флаг выключен.
    """
    if not settings.LADDER_FAST_PASS:
        return ""
    if not settings.DRAWING_TWO_PHASE:
        note = "LADDER_FAST_PASS включён без DRAWING_TWO_PHASE — быстрый проход не действует"
    else:
        note = ("LADDER_FAST_PASS включён: быстрый разбор (drawing_reading=partial) станет полным, только если "
                "в RAG включены ingestion.drawing_full_read_backlog и ingestion.drawing_full_read_replace, "
                "а первый приём ревизии RAG присылает с drawing_reading=\"partial\"; иначе документы "
                "остаются partial навсегда")
    logging.getLogger(__name__).warning(note)
    return note


@worker_process_shutdown.connect
def _close_http_pools(**_kwargs):  # pragma: no cover — сигнал Celery
    """
    Закрыть пул соединений к модели чертежей вместе с процессом. Сессия
    общая на процесс и живёт между задачами намеренно; остаётся закрыть её
    один раз, когда закрывать уже есть кому.
    """
    from core.providers.qwen_client import close_shared_session

    close_shared_session()


# Псевдоним: часть кода исторически ожидает имя celery_app.
celery_app = app

