"""
Разбор чертежа: разметка листа зрением плюс чтение внешней моделью Qwen3-VL.

Как устроена ветка и почему именно так.

1. **Зрение размечает, модель читает.** Геометрия (`drawing_vision`) выправляет
   наклон, находит рамку формата, штамп и таблицы; модель читает лист целиком
   и каждую найденную область отдельно. Прогон шести способов на настоящем
   листе показал, почему нужны оба: сплошное чтение листа теряет таблицу
   целиком (спецификация — ноль строк из пяти), а нарезка по найденной сетке
   поднимает её до полного восстановления структуры.

2. **Модель внешняя.** Веса живут на отдельном хосте с GPU; конвейер ходит
   туда по HTTP. Если адрес не задан или хост молчит, чертёж остаётся
   неразобранным, и это видно: фрагмент не превращается в `drawing`, в логе
   стоит причина. Подменять разбор сплошным OCR по листу больше нечем —
   на живом листе он давал 24% попаданий при 85% мусора.

3. **Правила проверяют модель.** Категорию, допуск, единицу и характер
   размера определяют те же правила ГОСТ, что и для векторного чертежа
   (`vector_drawing`). Совпала категория модели с правилом — уверенность
   высокая; разошлись — поле остаётся, но уверенность честно ниже.

4. **Детектор YOLO и Florence в ветке больше не участвуют.** Стоковые веса
   DOTA не знают категорий чертежа и возвращали ноль областей, из-за чего лист
   доезжал до сплошного распознавания. Их код из проекта удалён; появятся
   веса под машиностроительный чертёж — детектор можно вернуть из истории
   git как источник областей вместо геометрии.

5. **Таблица составных частей не помещается в контракт.** Полей вида
   «строка спецификации» в нём нет, поэтому таблицы уходят в
   `structured_payload.tables` целиком, а в поля — только то, для чего
   категория предусмотрена.

Связи. Вызывается из `ingest.tasks` после нормализации:
`DrawingProcessor.enrich_fragments` заменяет фрагменты `image` на `drawing`
и, если документ — скан или фото чертежа, разбирает листы целиком
(страницы из `raster_drawing_pages` или `drawing_pages` в
`classification.signals`, не больше `DRAWING_MAX_SHEETS`). Векторный чертёж
приходит сюда уже готовым фрагментом `drawing` из текстового слоя
(`vector_drawing`) и не трогается. Лист, который `vector_drawing` признал
текстом в рамке ЕСКД (`text_in_frame`, флаг `DRAWING_TEXT_IN_FRAME_ENABLED`),
чертёжным не считается и полей чертежа не получает.

Вызовы модели (`QwenVisionClient`, `QWEN_ENDPOINT`): `read_sheet` — лист
целиком, затем по области, найденной геометрией (всего не больше
`DRAWING_MAX_REGIONS`): `read_title_block` для штампа, `read_table` для
остальных таблиц. Время на лист ограничено `DRAWING_TIME_BUDGET`. Если до
срока задачи не укладывается даже один вызов (`VLM_TIMEOUT`), фрагмент
остаётся с пометкой `DRAWING_SKIPPED_NO_TIME`, а неразобранные листы скана —
с `DRAWING_SHEETS_SKIPPED`: документ сохраняется, а не теряется целиком.

На листе, весь текст которого переписан моделью, записи распознавания того же
листа правятся её текстом (`core/drawing_transcript.py`,
`DRAWING_TRANSCRIPT_FIXES_OCR`), а повторы и шум распознавания убираются
(`core/drawing_stale_sources.py`, `DRAWING_SUPPRESS_STALE_ON_FULL_READ`).
"""

import contextvars
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core import filetypes
from celery.exceptions import SoftTimeLimitExceeded

from core import deadline, outage
from core.config import settings
from core.models.contract import Content, DrawingField, Fragment, Position, Provenance
from core.providers import (
    block_cleanup, dimension_fidelity, disputed_reread, drawing_text, drawing_vision, field_placement, gpu_gate,
    native_tiles, raster_drawing, reading_reconcile, sense_rules, text_regions, title_block,
    unplaced_cleanup,
    vector_drawing,
)
from core.providers.qwen_client import (
    CATEGORIES, GUARD_MIN_TEXT_LINES, REJECT_EMPTY, QwenVisionClient,
)
from core.providers import qwen_client
from core.providers.storage import StorageProvider, StorageProviderFactory
from core.providers.vector_drawing import structure_ratio
from core.drawing_quality import apply_drawing_quality
from core.drawing_stale_sources import suppress_stale_sources
from core.drawing_transcript import apply_transcripts
from core.scan_text_rescan import CONFIDENCE_UNKNOWN, poor_pages
from core import sheet_text_route

logger = logging.getLogger(__name__)

# Жанр и источник из классификации лестницы (core.ladder.context). Строками,
# чтобы не тянуть сюда модуль лестницы ради двух констант.
GENRE_DRAWING = "drawing"
SOURCE_RASTER = "raster_only"

MODE_VISION_VLM = "vision_vlm"   # разметка зрением + чтение моделью
MODE_SHEET_ONLY = "sheet_only"   # только чтение листа целиком
MODE_NONE = "none"               # разобрать не удалось

# Способ получения полей -> (метод в контракте, уровень лестницы).
# Внешняя мультимодальная модель — это уровень 7 по определению лестницы.
_PROVENANCE_BY_MODE = {
    MODE_VISION_VLM: ("vision_plus_vlm", 7),
    MODE_SHEET_ONLY: ("vlm_full_page", 7),
}

# Уверенность в поле складывается из согласия модели с правилами ГОСТ.
_AGREED = 0.9            # модель и правило назвали одну категорию
_MODEL_ONLY = 0.75       # правило не знает такой категории (позиция, штамп)
_DISAGREED = 0.6         # разошлись: поле остаётся, но доверия меньше
_FROM_REGION = 0.85      # прочитано в области, найденной геометрией
_HANDWRITTEN = 0.5       # дописано от руки: проверить правилами нечем

# Классификатор «чертёж или текст» (DRAWING_PAGE_CLASSIFIER_ENABLED). В
# текстовом документе картинка меньше этой доли листа — логотип, печать,
# подпись, гриф «Утверждаю», QR-код. Qwen-VL делает из них «основную надпись»
# чертежа («Ген», «202д», «НТА-прибор»). Вид или схема в ТЗ и ПМ занимают
# десятую часть листа и больше и разбираются как чертёж.
_TEXT_DOC_MIN_FIGURE_AREA = 0.06
# Документ текстовый, если в среднем на страницу у него столько символов
# текста и таблиц. Скан сборочного чертежа, который растровый детектор не
# узнал, — это штамп и пара подписей: до порога он не дотягивает.
_TEXT_DOC_MIN_CHARS_PER_PAGE = 300

# Лист не читается: до срока задачи вызов модели не уложится
# (`DrawingProcessor._read_sheets`).
_NO_TIME = object()

# Вырезка MinerU не ушла в модель: исчерпан потолок вырезок документа
# (DRAWING_CROP_GATE, DRAWING_CROP_MAX_PER_DOC).
_CROP_CAPPED = "DRAWING_CROP_SKIPPED_CAP"
# Картинка-«страница текста» с таким числом длинных линий — таблица или
# перечень, и в модель она уходит (DRAWING_CROP_GATE).
_CROP_TABLE_RULES = 3

# MuPDF не поддерживает работу из нескольких потоков одновременно, даже с
# разными документами, а листы одного документа могут читаться параллельно
# (VLM_SHEET_CONCURRENCY). Рендер страницы — доли секунды против десятков
# секунд модели, поэтому он просто идёт по очереди.
_PDF_RENDER_LOCK = threading.Lock()
# Кэш байтов документа (DRAWING_SOURCE_CACHE): листы читаются из потоков.
_SOURCE_CACHE_LOCK = threading.Lock()
# Пометка закрытого кэша документа: в нём больше ничего не ищется и не хранится.
_CACHE_CLOSED = "\0closed"


class _Either:
    """Отмена, если поставлено любое из событий (`deadline.check_cancelled`)."""

    def __init__(self, *events: Optional[threading.Event]):
        self.events = [event for event in events if event is not None]

    def is_set(self) -> bool:
        return any(event.is_set() for event in self.events)


class _Deferred:
    """Проход, который выполняется там, где берётся его результат."""

    def __init__(self, function):
        self.function = function

    def result(self):
        return self.function()


class _Passes:
    """
    Проходы одного листа (DRAWING_PASSES_PARALLEL). При 1 проход
    выполняется в момент `result()`, то есть в прежнем порядке. Больше 1 —
    проходы стартуют сразу в пуле этого размера, а результаты всё равно
    берутся по одному в фиксированном порядке.

    Отмена: проход в потоке не делает следующего вызова модели, если
    отменена работа листа снаружи (`_read_sheets`) или сам лист закончился
    (`close`) — например, лист оказался пустым и остальные проходы уже не
    нужны, или задача оборвалась, пока лист ждал ответов.
    """

    def __init__(self, workers: int):
        self.abort = threading.Event()
        self.pool: Optional[ThreadPoolExecutor] = None
        if workers > 1:
            self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="drawing-pass")
            # Отмена снаружи хранится в контексте потока листа; проходам
            # нужна и она, и своя.
            self.cancel = _Either(deadline._cancel.get(), self.abort)

    def add(self, function):
        if self.pool is None:
            return _Deferred(function)
        if settings.DRAWING_ROBUST_PASSES or settings.VLM_CACHE_VALIDATE:
            # Срок задачи, часы бюджета листа и строки слоя живут в
            # contextvars: проходу в потоке нужна их копия, иначе он не
            # видит ни срока, ни бюджета (N-05).
            return self.pool.submit(contextvars.copy_context().run, self._run, function)
        # Срок задачи, часы бюджета листа и сборщик таймингов живут в
        # contextvars: потоку нужна копия контекста.
        return self.pool.submit(contextvars.copy_context().run, self._run, function)

    def _run(self, function):
        with deadline.cancel_on(self.cancel):
            deadline.check_cancelled()
            return function()

    def wait(self) -> None:
        """Дождаться начатых и стоящих в очереди проходов."""
        if self.pool is not None:
            self.pool.shutdown(wait=True)

    def close(self) -> None:
        """Лист закончен: проходы из очереди не начинаются, начатые не зовут модель."""
        self.abort.set()
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)


class DrawingProcessor:
    """Изображение чертежа -> структурированные поля -> фрагмент `drawing`."""

    # Вырезки для дочитывания после сведения D3 (`enrich_fragments`); вне
    # документа — None, и лист дочитывается сам.
    _reread_crops: Optional[Dict[Any, Any]] = None
    # Листы для «Что изображено» (DRAWING_WHAT_DRAWN); живут только на время документа.
    _what_drawn_sheets: Optional[Dict[Any, Dict[str, Any]]] = None
    # Байты файлов и открытые PDF документа (DRAWING_SOURCE_CACHE); вне
    # документа — None, и каждый вызов читает хранилище сам.
    _source_cache: Optional[Dict[str, bytes]] = None
    _pdf_cache: Optional[Dict[str, Any]] = None
    _source_uri: str = ""
    # Первая фаза двухфазного чтения (DRAWING_TWO_PHASE): только на время
    # документа. `phase1_deferred` — итог для задачи: часть чтения моделью
    # отложена до второй фазы (листы прочитаны штампом, вырезки не читались).
    _phase1: bool = False
    _defer_vlm: bool = False
    _fast_pass: bool = False
    phase1_deferred: bool = False

    def __init__(
        self,
        storage: Optional[StorageProvider] = None,
        qwen: Optional[QwenVisionClient] = None,
    ):
        self.storage = storage or StorageProviderFactory.default()
        self.qwen = qwen or QwenVisionClient()
        self.vision_enabled = settings.DRAWING_VISION_ENABLED
        # Таблицы MinerU по страницам: (bbox, строк). Только для строки учёта
        # прохода по таблице (`_log_table_pass`), на разбор не влияет.
        self._mineru_tables: Dict[int, List[Tuple[List[float], int]]] = {}
        # Строк слоя распознавания по страницам: по ним ограждённый проход
        # листа отличает пустой лист от пустого ответа (DRAWING_SHEET_GUARDED).
        self._layer_lines: Dict[int, int] = {}

    # ------------------------------------------------------------- публичное
    def process(
        self, image_ref: str, metadata: Dict[str, Any], page: int = 1,
        transcribe: bool = False, log_page: Optional[int] = None,
        text_only: bool = False, page_fields: Optional[List[Dict[str, Any]]] = None,
        crop_lines: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Возвращает:
        {'detected_count', 'parsed_fields', 'avg_confidence', 'completeness',
         'mode', 'payload'}

        `log_page` — номер страницы только для лога: у вырезки MinerU номер
        страницы живёт во фрагменте, а не в `page` (там всегда 1, потому что
        вырезка — отдельная картинка). На разбор не влияет.

        `page_fields` — список прочтений ТОЙ ЖЕ страницы листа, накопленный
        прежними вызовами этого метода: страница и нарезанные с неё вырезки
        видов разбираются разными вызовами, а надпись у них одна. Список
        сквозной и пополняется здесь же — прочтения вырезок доходят до
        прохода по странице (`dimension_fidelity.adopt_page_signs`). Без
        него (None) сведение остаётся в точности прежним, внутри вызова.

        `crop_lines` — текст страницы внутри вырезки MinerU
        (DRAWING_FIELDS_FROM_TEXT_WIDE): у вырезки нет «всего текста листа»,
        и поля из текста берутся из него.
        """
        # Бюджет листа меряется часами без ожидания мест на видеокарте
        # (GPU_GATE_ENABLED); у каждого листа свои часы.
        with gpu_gate.budget_clock():
            tokens = self._sheet_context(page, log_page)
            try:
                return self._process(image_ref, metadata, page, transcribe, log_page,
                                     text_only, page_fields, crop_lines)
            finally:
                for reset, token in reversed(tokens):
                    reset(token)

    def _sheet_context(self, page: int, log_page: Optional[int]) -> List[Tuple[Any, Any]]:
        """
        Контекст вызовов модели одного листа. С DRAWING_ROBUST_PASSES — момент,
        после которого вызов уже не нужен (бюджет листа DRAWING_TIME_BUDGET):
        HTTP-срок урезается до него. С VLM_CACHE_VALIDATE — строки слоя
        распознавания страницы: бедный ответ листа не пишется в кэш. Только
        лист целиком: у вырезки вида `page` всегда 1. Без флагов пусто.
        """
        tokens: List[Tuple[Any, Any]] = []
        budget = settings.DRAWING_TIME_BUDGET
        if settings.DRAWING_ROBUST_PASSES and budget:
            tokens.append((qwen_client.reset_call_until,
                           qwen_client.set_call_until(time.monotonic() + budget)))
        if settings.VLM_CACHE_VALIDATE and log_page is None:
            tokens.append((qwen_client.reset_expected_text_lines,
                           qwen_client.set_expected_text_lines(self._layer_lines.get(int(page), 0))))
        return tokens

    def _process(
        self, image_ref: str, metadata: Dict[str, Any], page: int,
        transcribe: bool, log_page: Optional[int], text_only: bool,
        page_fields: Optional[List[Dict[str, Any]]],
        crop_lines: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not self.qwen.available:
            logger.error(
                "QWEN_ENDPOINT не задан — чертёж %s не разобран. Ветка чертежей "
                "работает только с внешней моделью.", image_ref,
            )
            return _empty(MODE_NONE)

        image = self._open(image_ref, page)
        if image is None:
            return _empty(MODE_NONE)

        started = time.monotonic()
        # Начало бюджета листа: без ожидания мест на видеокарте.
        budget_started = gpu_gate.budget_now()
        sheet = page if log_page is None else log_page
        layout = (
            drawing_vision.analyse(image) if self.vision_enabled
            else drawing_vision.plain(image)
        )

        fields: List[Dict[str, Any]] = []
        payload: Dict[str, Any] = {"layout": layout.as_dict(), "tables": []}
        payload["coordinate_reference"] = "deskewed_page"
        # Лист в родном разрешении (DRAWING_NATIVE_TILES): плитки мелкого или
        # плотного листа и вырезка штампа. Рендер — лениво, только если нужен.
        native = None if text_only else self._native_sheet(image_ref, page, image, layout)
        if settings.DRAWING_FIELD_PLACEMENT_V2:
            # Размер картинки до выправления: по нему обратный наклон
            # переводит рамки полей в доли исходной картинки (field_placement).
            payload["layout"]["source_size"] = [int(image.size[0]), int(image.size[1])]
        missing_regions: List[Dict[str, Any]] = []

        # Перечитывание плохого скана (DRAWING_RESCAN_POOR_OCR_PAGES) просит
        # у модели только текст страницы: надписи по категориям, штамп и
        # таблицы на такой странице уже прочитаны своей ветвью, и второй раз
        # платить за них временем незачем.
        #
        # Штамп важнее прочих таблиц: если времени хватит не на все области,
        # прочитан будет он.
        regions = [] if text_only else sorted(
            layout.regions,
            key=lambda r: r.kind != drawing_vision.KIND_TITLE_BLOCK,
        )
        if ((settings.DRAWING_STAMP_FALLBACK or settings.DRAWING_NATIVE_TILES)
                and not text_only and log_page is None):
            # Рамка и сетка штампа не нашлись: штамп — по месту по ГОСТ.
            # С DRAWING_NATIVE_TILES — всегда: вырезка в родном разрешении.
            fallback = self._fallback_title_region(layout, image)
            if fallback is not None:
                regions.insert(0, fallback)
                payload["title_block_fallback"] = True
        gated = self._gate_table_regions(regions, page, sheet, whole_page=log_page is None)
        if gated:
            regions = [region for region in regions if not any(region is g for g in gated)]
            payload["regions_gated"] = len(gated)

        def sheet_pass():
            pass_started = time.monotonic()
            budget = settings.DRAWING_TIME_BUDGET
            # Срок передаётся только когда лист и правда может читаться частями:
            # с выключенным флагом вызов прохода остаётся в точности прежним.
            #
            # Из бюджета вычитается запас на проходы после чтения листа. Иначе
            # дочитывание частями съедает бюджет, частям прохода «весь текст
            # листа» времени не остаётся, и документ уходит человеку из-за
            # transcript_tile — хотя человеку качество чтения листа не адресовано.
            deadline_kwargs = (
                {"until": budget_started + budget - settings.DRAWING_SHEET_TILE_RESERVE}
                if (settings.DRAWING_SHEET_TILES or native is not None) and budget else {}
            )
            # Плитки в родном разрешении (DRAWING_NATIVE_TILES) — только у
            # первого чтения: без флага вызов в точности прежний.
            native_kwargs = {"native": native} if native is not None else {}
            reading = self.qwen.read_sheet(
                layout.image, hint=layout.hint(), **deadline_kwargs, **native_kwargs,
            )
            reads = int(settings.DRAWING_CONSENSUS_READS or 1)
            if reading is not None and reads > 1:
                # Режим приёмки (D4): лист читается ещё reads−1 раз, надписи
                # сводятся по значению и месту с пометкой согласия.
                runs = [reading.annotations]
                budget = settings.DRAWING_TIME_BUDGET
                for run in range(2, reads + 1):
                    if budget and gpu_gate.budget_now() + settings.VLM_TIMEOUT > budget_started + budget:
                        break
                    # Номер чтения в подсказке: иначе при нулевой температуре
                    # и кэше ответов повтор — тот же ответ, и сведение
                    # пометило бы согласием всё подряд.
                    # Содержание листа без рамок (DRAWING_SHEET_CONTENT_PASS)
                    # уже прочитано первым чтением: повтор — только с рамками.
                    once = {"with_content": False} if settings.DRAWING_SHEET_CONTENT_PASS else {}
                    more = self.qwen.read_sheet(
                        layout.image, hint=f"{layout.hint()} (чтение {run} из {reads})".strip(),
                        **deadline_kwargs, **once,
                    )
                    if more is not None:
                        runs.append(more.annotations)
                reading.annotations = disputed_reread.consensus(runs)
                reading.raw = {**reading.raw, "consensus_reads": len(runs)}
            self._log_pass(
                sheet, "лист целиком", pass_started,
                self._sheet_produced(reading) if reading is not None
                else "лист не прочитан",
            )
            return reading

        # Весь текст листа отдельным проходом (DRAWING_IMAGE_FULL_READ):
        # разметка надписей по категориям теряет штамп, графы, номер листа
        # и примечания, а без них лист нельзя найти ни по обозначению, ни
        # по требованиям.
        def transcribe_pass():
            pass_started = time.monotonic()
            own_payload: Dict[str, Any] = {}
            own_missing: List[Dict[str, Any]] = []
            lines = self._transcribe(layout.image, own_payload, own_missing, budget_started)
            tiles = int(own_payload.get("transcript_tiles") or 0)
            self._log_pass(
                sheet, "весь текст листа", pass_started,
                ("строк текста %d%s" % (len(lines), ", частей %d" % tiles if tiles else ""))
                if lines else "текст не прочитан",
            )
            return lines, own_payload, own_missing

        def crops_pass():
            # Проход по областям надписей (DRAWING_REGION_CROPS): строки
            # вырезок, число областей и непрочитанных. Идёт параллельно с
            # «весь текст листа», сливается с ним после.
            return self._read_regions(layout.image, sheet, budget_started)

        def region_pass(region):
            # Срок проверяется, когда проход начинается, а не когда встал в
            # очередь: как и в цикле по очереди.
            if self._out_of_time(budget_started):
                return None
            pass_started = time.monotonic()
            own_fields: List[Dict[str, Any]] = []
            own_payload: Dict[str, Any] = {"tables": []}
            if region.kind == drawing_vision.KIND_TITLE_BLOCK:
                read = self._read_title_block(layout, region, own_fields, own_payload, native=native)
                with_side = bool((own_payload.get("side_column") or {}).get("read"))
                self._log_pass(
                    sheet, "штамп", pass_started,
                    ("граф %d%s" % (len(own_fields),
                                    ", с боковой колонкой" if with_side else ""))
                    if read else "штамп не прочитан",
                )
            else:
                piece = drawing_vision.crop(layout.image, region.bbox)
                read = self._read_table(piece, region, own_payload, int(sheet or 1))
                self._log_pass(
                    sheet, "таблица", pass_started,
                    ("строк %d" % len(own_payload["tables"][-1]["rows"])) if read
                    else "таблица не прочитана",
                )
                self._log_table_pass(sheet, page, region, own_payload if read else None,
                                     pass_started)
            return read, own_fields, own_payload

        # Проходы листа друг от друга не зависят: каждый читает свою вырезку
        # и пишет в своё. С DRAWING_PASSES_PARALLEL > 1 они идут разом, а
        # результаты сводятся ниже в прежнем порядке, поэтому запись листа
        # та же, что и по очереди. С 1 проход выполняется ровно там, где
        # берётся его результат, — порядок и сроки прежние.
        passes = _Passes(int(settings.DRAWING_PASSES_PARALLEL))
        try:
            sheet_job = None if text_only else passes.add(sheet_pass)
            transcribe_job = passes.add(transcribe_pass) if transcribe else None
            # Только целый лист: вырезки видов MinerU и картинки идут через
            # process без transcribe, и проход по ним множил бы вызовы модели.
            crops_job = (
                passes.add(crops_pass)
                if settings.DRAWING_REGION_CROPS and transcribe and not text_only else None
            )
            region_jobs = [passes.add(lambda region=region: region_pass(region)) for region in regions]

            reading = None
            if sheet_job is not None:
                reading = sheet_job.result()
                if reading is not None:
                    self._sheet_record(reading, payload)
            lines = None
            if transcribe_job is not None:
                lines, own_payload, own_missing = transcribe_job.result()
                payload.update(own_payload)
                missing_regions.extend(own_missing)
            if crops_job is not None:
                lines = self._merge_regions(lines, crops_job.result(), payload)
            if lines:
                payload["transcript_lines"] = lines
            if reading is not None and settings.DRAWING_SHEET_GUARDED:
                # Слой распознавания — только у листа целиком: у вырезки вида
                # `page` всегда 1, и чужая страница решала бы за неё.
                layer = self._layer_lines.get(int(page), 0) if log_page is None else 0
                guarded = self._guard_empty_sheet(
                    layout, reading, max(len(lines or []), layer), budget_started,
                )
                if guarded is not reading:
                    reading = guarded
                    self._sheet_record(reading, payload)
                guard = _guard_note(reading)
                if guard:
                    payload["sheet_guard"] = guard
                    self._sheet_record(reading, payload)
            if reading is not None and settings.DRAWING_COLLAPSE_REREAD:
                layer = self._layer_lines.get(int(page), 0) if log_page is None else 0
                collapsed = self._guard_collapsed_sheet(
                    layout, reading, max(len(lines or []), layer), budget_started, payload,
                )
                if collapsed is not reading:
                    reading = collapsed
                    self._sheet_record(reading, payload)
            if reading is None and not lines:
                if not settings.DRAWING_ROBUST_PASSES:
                    logger.error("Модель не прочитала лист %s", image_ref)
                    self._log_sheet(image_ref, sheet, MODE_NONE, 0, 0, 0, 0, started)
                    return _empty(MODE_NONE)
                # Один неудачный вызов листа не отменяет штамп и таблицы
                # (N-03): их вырезки мелкие и читаются отдельно. Лист пуст,
                # только если пусто всё (проверка ниже, перед записью листа).
                logger.error("Модель не прочитала лист %s: дочитываются штамп и таблицы", image_ref)
                if sheet_job is not None:
                    missing_regions.append({"kind": "sheet", "bbox": [0.0, 0.0, 1.0, 1.0],
                                            "reason": "sheet_not_read"})
            if reading is not None:
                payload["sheet_type"] = reading.sheet_type
                fields.extend(self._fields_from_annotations(reading.annotations))

            regions_read, skipped = 0, 0
            for region, job in zip(regions, region_jobs):
                outcome = job.result()
                if outcome is None:
                    skipped += 1
                    missing_regions.append({"kind": region.kind, "bbox": region.bbox, "reason": "time_budget"})
                    continue
                read, own_fields, own_payload = outcome
                fields.extend(own_fields)
                for key, value in own_payload.items():
                    if key == "tables":
                        payload["tables"].extend(value)
                    else:
                        payload[key] = value
                regions_read += int(read)
                if not read:
                    missing_regions.append({"kind": region.kind, "bbox": region.bbox, "reason": "region_not_read"})
        except (SoftTimeLimitExceeded, deadline.Cancelled):
            # Обрыв задачи или отмена листа: соседей не ждать (`close`).
            raise
        except Exception:
            # Отказ одного прохода не обрывает соседние: они доходят до конца,
            # и лист падает так же, как упал бы при чтении по очереди.
            passes.wait()
            raise
        finally:
            passes.close()
        if skipped:
            logger.warning(
                "На %d областей листа %s не хватило бюджета времени (%d с)",
                skipped, image_ref, settings.DRAWING_TIME_BUDGET,
            )
            payload["regions_skipped"] = skipped

        fields = _deduplicate(fields)
        if settings.DRAWING_BLOCK_CLEANUP:
            # Подписи граф штампа («Лит.», «Масса») без значения — не поля.
            fields = block_cleanup.drop_caption_fields(fields)
        if settings.DRAWING_DIMENSION_FIDELITY:
            # Один размер, прочитанный и на листе целиком, и на вырезке вида:
            # остаётся прочтение со знаком «±» и со справочной звёздочкой.
            fields = dimension_fidelity.merge_readings(fields)
            if _category_strict():
                # Тот же размер, прочитанный проходом по надписям и
                # транскрипцией листа: «±» теряется в одном проходе и
                # остаётся в другом («1087±3» против «1087+3»), а
                # merge_readings сравнивает только поля между собой.
                dimension_fidelity.adopt_transcript_signs(
                    fields, payload.get("transcript_lines")
                )
        whole_sheet = log_page is None or image_ref in getattr(self, "_whole_images", ())
        if (settings.DRAWING_CORNER_ROUGHNESS and whole_sheet and not text_only
                and reading is not None
                and (reading.sheet_type == "detail" or _sheet_by_geometry(layout, reading))):
            # Знак общей шероховатости в углу листа: проход листа его не видит.
            # Только лист целиком (у вырезки вида угла листа нет) и только
            # чертёж детали: общий знак ставится там, а на листе неизвестного
            # рода (текст, схема без штампа) лишний вызов искал бы знак зря.
            fields.extend(self._corner_roughness(layout, fields, payload, budget_started))
        if (settings.DRAWING_MARGIN_COLUMNS and whole_sheet and not text_only
                and reading is not None
                and (reading.sheet_type in ("detail", "assembly")
                     or _sheet_by_geometry(layout, reading))):
            # Графы поля подшивки и графа 26: повёрнутые надписи, которых проход
            # листа не читает. Только лист целиком (у вырезки вида поля
            # подшивки нет) и только чертёж детали или сборки — у них рамка
            # формы 1 с полем подшивки. Поля правятся на месте
            # (`margin_columns.merge`).
            self._margin_columns(layout, fields, payload, budget_started)
        crops = self._reread_crops
        if settings.DRAWING_DISPUTED_REREAD and fields and crops is not None:
            # Сведение D3 (DRAWING_READINGS_RECONCILED) идёт по всему документу
            # после листов и само решает, какие поля спорные: дочитывание —
            # после него (`_reread_reconciled`). Здесь — только рамки полей,
            # как открыть лист заново и сколько осталось от бюджета листа:
            # рендер в памяти до конца документа не держится.
            budget = settings.DRAWING_TIME_BUDGET
            crops[(image_ref, sheet)] = {
                "image_ref": image_ref, "page": page,
                "angle": layout.angle, "turn": layout.turn,
                "boxes": disputed_reread.boxes(fields),
                "left": budget_started + budget - gpu_gate.budget_now() if budget else None,
            }
        elif settings.DRAWING_DISPUTED_REREAD and fields:
            # Третье свидетельство по спорным числам (D4): вырезки в родном
            # разрешении. Здесь — после сведения прочтений листа и до того,
            # как поля уйдут соседним фрагментам страницы и привязке к виду.
            fields = self._reread_disputed(layout.image, fields, payload, budget_started)
        if settings.DRAWING_FIELDS_FROM_TEXT or settings.DRAWING_FIELDS_FROM_TEXT_WIDE:
            # Строки текста листа и таблиц, которых нет в полях (RC2). Место —
            # после всех проходов, дающих поля, и после выбора спорных рамок:
            # у новых полей рамка «весь лист», дочитывать их нечем, и вызовов
            # модели они не добавляют.
            text_lines = payload.get("transcript_lines")
            if not text_lines and settings.DRAWING_FIELDS_FROM_TEXT_WIDE:
                # Вырезка MinerU «всего текста листа» не имеет: текст страницы
                # внутри вырезки (N-04).
                text_lines = crop_lines
            extra = _fields_from_text(fields, text_lines, payload.get("tables"))
            if extra:
                fields.extend(extra)
                payload["fields_from_text"] = len(extra)
        if settings.DRAWING_CONSENSUS_READS > 1:
            # Согласие N чтений листа нужно только выбору спорных полей выше;
            # в контракт поля оно не выходит (у D3 там свои значения).
            for item in fields:
                item.pop("agreement", None)
        if settings.DRAWING_DIMENSION_FIDELITY:
            if page_fields is not None:
                # Тот же размер, прочитанный в другом вызове `process()` по
                # той же странице: лист целиком и вырезка вида с него — это
                # два фрагмента, и merge_readings их не сводит. Список
                # сквозной, поэтому пополняется уже сведёнными полями.
                dimension_fidelity.adopt_page_signs(fields, page_fields)
                page_fields.extend(fields)
        # Связь величины с видом: заголовок из уже прочитанных надписей,
        # область — из геометрии листа. Поля не меняются, модель не
        # вызывается; выключенный флаг не добавляет ничего. Место важно:
        # `fields` к этой точке уже сведены и слиты по знакам, а привязка
        # ссылается на них по номеру.
        value_links = self._value_links(layout, fields)
        if value_links is not None:
            payload["value_links"] = value_links
        if _dimension_links() and fields and not text_only:
            # Связь размера с тем, что он измеряет: ключ `link` у поля. Место
            # то же, что у привязки к виду, — поля уже сведены.
            payload["dimension_links"] = self._dimension_links(
                image_ref, page, layout, fields, value_links, budget_started,
            )
        if settings.DRAWING_DIMENSION_GEOMETRY and fields and not text_only:
            # Размерные линии на растре (N-G1): после связи моделью — она
            # снимает прежние `link`, а геометрия векторную связь не трогает
            # и подпись модели оставляет.
            payload["dimension_geometry"] = self._dimension_geometry(image_ref, layout, fields)
        if (settings.DRAWING_WHAT_DRAWN and self._what_drawn_sheets is not None and whole_sheet
                and not text_only and fields
                and reading is not None
                and (reading.sheet_type in ("detail", "assembly")
                     or _sheet_by_geometry(layout, reading))):
            # «Что изображено» — после сведения, дочитывания и правил здравого
            # смысла документа (`_what_drawn_pass`), чтобы величины были
            # окончательными. Здесь — как открыть лист заново и сколько
            # осталось от бюджета листа: рендер до конца документа не держится.
            # Срок — по общим часам: время дочитывания D4 и прочих листов
            # между записью и вызовом идёт в счёт бюджета этого листа.
            budget = settings.DRAWING_TIME_BUDGET
            self._what_drawn_sheets[(image_ref, sheet)] = {
                "image_ref": image_ref, "page": page, "angle": layout.angle, "turn": layout.turn,
                "until": (time.monotonic() + budget_started + budget - gpu_gate.budget_now()
                          if budget else None),
            }
        mode = MODE_VISION_VLM if (self.vision_enabled and layout.regions) else MODE_SHEET_ONLY
        if not fields and not payload["tables"] and not payload.get("transcript_lines"):
            self._log_sheet(image_ref, sheet, MODE_NONE, 0, len(lines or []),
                            regions_read, len(regions), started)
            return _empty(MODE_NONE)

        payload["regions_read"] = regions_read
        payload["model"] = self.qwen.model
        self._log_sheet(image_ref, sheet, mode, len(fields), len(lines or []),
                        regions_read, len(regions), started)
        confidence = (
            sum(f["confidence"] for f in fields) / len(fields) if fields else 0.0
        )
        return {
            "detected_count": len(fields),
            "parsed_fields": fields,
            "avg_confidence": round(confidence, 3),
            # Покрытие найденных таблиц — независимый сигнал, но не
            # доказательство чтения всех размеров/видов листа.
            "completeness": None,
            "structure_score": structure_ratio(fields),
            "completeness_mechanisms": {
                "geometry_regions": {
                    "expected": len(regions), "read": regions_read,
                    "coverage": regions_read / len(regions) if regions else None,
                },
                "whole_sheet": {"coverage": None, "reason": "not_independently_measured"},
            },
            "missing_regions": missing_regions,
            "warnings": ["DRAWING_COMPLETENESS_UNKNOWN"],
            "mode": mode,
            "payload": payload,
        }

    # ------------------------------------------------- оборванный ответ листа
    def _guard_empty_sheet(self, layout, reading, text_lines: int, budget_started: float):
        """
        Пустой ответ по надписям при непустом листе (DRAWING_SHEET_GUARDED):
        у прохода «весь текст листа» или слоя распознавания страницы не меньше
        GUARD_MIN_TEXT_LINES строк. Такой ответ — сбой, а не чистый лист: он
        отбраковывается, и лист перечитывается частями один раз.
        """
        if reading.annotations or reading.tiles or text_lines < GUARD_MIN_TEXT_LINES:
            return reading
        logger.warning("Пустой ответ по надписям при %d строках текста листа: лист "
                       "перечитывается частями", text_lines)
        reading.rejected = REJECT_EMPTY
        budget = settings.DRAWING_TIME_BUDGET
        until = budget_started + budget - settings.DRAWING_SHEET_TILE_RESERVE if budget else None
        return _keep_native_tiles(
            reading, self.qwen.reread_sheet_by_tiles(layout.image, reading, hint=layout.hint(), until=until))

    def _guard_collapsed_sheet(self, layout, reading, text_lines: int, budget_started: float,
                               payload: Dict[str, Any]):
        """
        Схлопнувшееся чтение листа (DRAWING_COLLAPSE_REREAD): надписей много
        меньше, чем строк у того же листа. Ответ модели на один и тот же лист
        гулял от прогона к прогону (124 позиции против 17), а пустым «{}» он
        при этом не был, и прежняя защита его не ловила. Лист перечитывается
        частями один раз; надписи целого ответа остаются (`merge_annotations`),
        поэтому перечитывание ничего не теряет. Ответ из кэша при повторе
        вернулся бы тем же, поэтому частями, а не тем же вызовом.
        """
        # Лист, уже прочитанный плитками (обычными или в родном разрешении), —
        # не схлопнувшийся ответ: перечитывать его частями ещё раз незачем.
        if reading.tiles or reading.native_tiles or text_lines < settings.DRAWING_COLLAPSE_MIN_LINES:
            return reading
        if len(reading.annotations) >= settings.DRAWING_COLLAPSE_RATIO * text_lines:
            return reading
        budget = settings.DRAWING_TIME_BUDGET
        until = budget_started + budget - settings.DRAWING_SHEET_TILE_RESERVE if budget else None
        if until is not None and gpu_gate.budget_now() + settings.VLM_TIMEOUT > until:
            # Перечитывание не уложится в бюджет листа: лучше схлопнувшийся
            # ответ с пометкой, чем лист, оборванный сроком.
            payload["collapse_reread"] = {"items": len(reading.annotations), "text_lines": text_lines,
                                          "skipped": "time_budget"}
            return reading
        logger.warning("Надписей листа %d при %d строках текста: лист перечитывается частями",
                       len(reading.annotations), text_lines)
        before = len(reading.annotations)
        reread = self.qwen.reread_sheet_by_tiles(layout.image, reading, hint=layout.hint(), until=until)
        if reread is None or len(reread.annotations) <= before:
            payload["collapse_reread"] = {"items": before, "text_lines": text_lines,
                                          "items_after": len(reread.annotations) if reread else 0,
                                          "kept": "first"}
            return reading
        payload["collapse_reread"] = {"items": before, "text_lines": text_lines,
                                      "items_after": len(reread.annotations), "kept": "tiles"}
        return _keep_native_tiles(reading, reread)

    @staticmethod
    def _sheet_produced(reading) -> str:
        """Что дал проход «лист целиком» — для строки лога."""
        produced = "надписей %d" % len(reading.annotations)
        if reading.tiles:
            produced += ", частей %d" % reading.tiles
        if reading.cut and not reading.tiles:
            produced += ", ответ оборван"
        if reading.failed:
            produced += ", не прочитано частей %d" % len(reading.failed)
        if reading.lost:
            produced += ", пропало элементов %d" % reading.lost
        return produced

    @staticmethod
    def _sheet_record(reading, payload) -> None:
        """
        Что случилось с ответом прохода «лист целиком» — в payload листа.
        Это наш учёт, а не повод позвать человека.

        Человека зовут только за тем, чего он один и может решить: кластер,
        имя, конфликт версий. Насколько хорошо прочитан лист — наша забота,
        поэтому ни `warnings`, ни `missing_regions` здесь не появляются и
        документ от обрыва ответа не становится partial: открыть такой
        документ, найти его полным и получить вопрос «что с ним?» — чистый
        расход для заказчика.

        Но и `completed` при настоящей потере лист не изображает: своими
        данными он говорит правду. `sheet_annotations_complete`=`false` —
        прочтения потеряны; `sheet_reparse_candidate`=`true` — лист, который
        имеет смысл перечитать машинно (вот это и есть правильное
        автоматическое действие), с причиной в `sheet_reparse_reason`.

        Ключи пишутся всегда и ни от какого флага не зависят: это факты о
        разборе, а не эскалация. Под флагом учёт означал бы, что посчитать
        обрывы можно только грепом по логам воркера — а считать их нужно по
        сохранённым данным.
        """
        if reading.tiles:
            payload["sheet_tiles"] = reading.tiles
        if reading.native_tiles:
            # Учёт плиток в родном разрешении (DRAWING_NATIVE_TILES): сетка,
            # dpi, прочитано, добавлено без пары. Отказ плиток — не потеря.
            payload["sheet_native_tiles"] = dict(reading.native_tiles)
        if reading.cut:
            payload["sheet_answer_cut"] = True
        if reading.lost:
            payload["sheet_annotations_lost"] = reading.lost
        if reading.complete:
            # Ответ обрывался, но лист дочитан: терять нечего и считать
            # нечего. Такой лист в кандидаты на перечитывание не идёт.
            return
        payload["sheet_annotations_complete"] = False
        payload["sheet_reparse_candidate"] = True
        # Причина — та, что случилась: по ней видно, поможет ли перечитывание
        # вообще и что менять, если не поможет.
        if reading.failed:
            payload["sheet_reparse_reason"] = "sheet_tiles_unread"
            payload["sheet_unread_tiles"] = [list(box) for box in reading.failed]
        elif reading.cut:
            payload["sheet_reparse_reason"] = "sheet_answer_cut"
        else:
            payload["sheet_reparse_reason"] = "sheet_annotations_lost"

    # ------------------------------------------------- связь величин с видами
    @staticmethod
    def _value_links(layout, fields) -> Optional[Dict[str, Any]]:
        """
        Блок `value_links` или `None`, если связывать нечего.

        Модуль `core/providers/drawing_views.py` и настройку
        `DRAWING_VALUE_VIEW_LINKS` приносит ветка связывания величин с
        видами (`fix/drawing-value-links-20261114`). В этой сборке обе
        ветки слиты, и оба на месте — автор писал эту функцию в дереве, где
        их не было.

        Импорт всё равно оставлен ленивым и внутри проверки флага, а не
        наверху файла: импорт наверху в дереве без той ветки — это
        ImportError на загрузке модуля, то есть падает не разбор чертежа, а
        весь `core.drawing_processor`, и ни один документ не разбирается
        вовсе. Цена ленивого импорта — один поиск в `sys.modules` на лист,
        и менять его при сборке не за чем.

        Сам `attach` тоже возвращает `None` при выключенном флаге, так что
        отказ держится и структурно, независимо от этого места вызова;
        проверка флага здесь нужна ровно для того, чтобы до импорта дело не
        дошло, пока модуля нет.
        """
        if not _value_view_links():
            return None
        from core.providers import drawing_views

        return drawing_views.attach(layout, fields)

    # ------------------------------------------ связь размера с элементом
    def _dimension_links(self, image_ref, page, layout, fields, value_links, budget_started) -> Dict[str, Any]:
        """
        Ставит `link` полям листа и возвращает учёт для
        `structured_payload["dimension_links"]` (`DRAWING_DIMENSION_LINKS`).

        Геометрия берётся только у страницы векторного PDF: файл читается
        ещё раз (рендер его не хранит), и только под флагом. Вызов модели —
        если на него хватает бюджета листа.
        """
        from core.providers import dimension_links

        started = time.monotonic()
        geometry = self._vector_geometry(image_ref, page, layout)
        views = [view.get("bbox") for view in (value_links or {}).get("views", [])
                 if isinstance(view, dict) and view.get("bbox")]
        budget = settings.DRAWING_TIME_BUDGET

        def has_time() -> bool:
            return not budget or gpu_gate.budget_now() + settings.VLM_TIMEOUT <= budget_started + budget

        try:
            stats = dimension_links.apply(
                fields, image=layout.image,
                forbidden=dimension_links.forbidden_regions(layout),
                geometry=geometry,
                ask=self.qwen.read_dimension_links if self.qwen.available else None,
                views=views, has_time=has_time,
                verify=getattr(self.qwen, "verify_dimension_link", None) if self.qwen.available else None,
            )
        except (SoftTimeLimitExceeded, deadline.Cancelled):
            raise
        except Exception as exc:  # noqa: BLE001 — связь не роняет лист
            logger.error("Связь размеров с элементами не построилась: %s", exc)
            for item in fields:
                item.pop("link", None)
            return {"error": type(exc).__name__}
        if settings.DRAWING_SENSE_RULES:
            # Связь «радиус» у величины без «R» (или «диаметр» без «⌀») —
            # связь неверного прочтения: значение остаётся, связь снимается.
            wrong = sense_rules.check_links(fields)
            if wrong:
                stats["dropped"]["type_mismatch"] = stats["dropped"].get("type_mismatch", 0) + wrong
                stats["linked"] = max(0, stats.get("linked", 0) - wrong)
        stats["seconds"] = round(time.monotonic() - started, 2)
        logger.info(
            "Связь размеров листа %s: величин %d, по геометрии %d, моделью %d, отказов %d за %.1f с",
            image_ref, stats["dimensions"], stats["linked_vector"], stats["linked_vlm"],
            sum(stats["dropped"].values()), stats["seconds"],
        )
        return stats

    @staticmethod
    def _dimension_geometry(image_ref, layout, fields) -> Dict[str, Any]:
        """
        Размерные линии на растре листа (`DRAWING_DIMENSION_GEOMETRY`): `link`
        с `method: "raster"`; учёт — в `drawing_diagnostics.dimension_geometry`.
        """
        from core.providers import dimension_geometry, dimension_links

        try:
            stats = dimension_geometry.apply(
                fields, layout.image, forbidden=dimension_links.forbidden_regions(layout),
            )
        except (SoftTimeLimitExceeded, deadline.Cancelled):
            raise
        except Exception as exc:  # noqa: BLE001 — геометрия не роняет лист
            logger.error("Размерные линии листа не разобраны: %s", exc)
            return {"error": type(exc).__name__}
        stats = stats or {}
        if settings.DRAWING_SENSE_RULES and stats.get("linked"):
            # Та же проверка вида, что у связи моделью: подпись модели,
            # оставленная у растровой связи, не должна спорить с записью.
            stats["type_mismatch"] = sense_rules.check_links(fields)
        logger.info(
            "Размерные линии листа %s: величин %d, связано %d (линейных %d, выносок %d), роли %s за %.2f с",
            image_ref, stats.get("dimensions", 0), stats.get("linked", 0), stats.get("linear", 0),
            stats.get("leader", 0), stats.get("roles", {}), stats.get("seconds", 0.0),
        )
        return stats

    def _vector_geometry(self, image_ref, page, layout):
        """Отрезки и стрелки страницы PDF в координатах выправленного листа или None."""
        data = self._read(image_ref)
        if data[:5] != b"%PDF-":
            return None
        try:
            import fitz
        except ImportError:  # pragma: no cover
            return None
        from core.providers import dimension_links

        with _PDF_RENDER_LOCK:
            try:
                document = fitz.open(stream=data, filetype="pdf")
            except Exception as exc:  # noqa: BLE001
                logger.warning("PDF чертежа не открылся для геометрии: %s", exc)
                return None
            try:
                if not 1 <= page <= document.page_count:
                    return None
                pdf_page = document[page - 1]
                frame = dimension_links.PageFrame.from_page(
                    pdf_page, layout.image.size, layout.angle, layout.turn,
                )
                return dimension_links.geometry_from_page(pdf_page, frame)
            finally:
                document.close()

    # ------------------------------------------------------------------- лог
    # Доказательство работы модели на чертеже читается прямо из лога: по
    # строке на каждый вызов Qwen-VL и строка-итог на лист. Содержимого
    # листа в лог не попадает — только номер страницы, вид прохода, счётчики,
    # имя модели и время.
    def _log_pass(self, sheet: Any, kind: str, started: float, produced: str) -> None:
        """Один вызов модели: что за проход, что дал и сколько шёл."""
        logger.info(
            "Qwen-VL: стр. %s, проход «%s», %s, модель %s, %.1f с",
            sheet, kind, produced, self.qwen.model, time.monotonic() - started,
        )

    def _log_table_pass(
        self, sheet: Any, page: int, region: drawing_vision.Region,
        payload: Optional[Dict[str, Any]], started: float,
    ) -> None:
        """
        Учёт прохода по таблице листа: размер области, что геометрия нашла в
        ней, сколько строк у MinerU в той же области и что дал проход. По этим
        строкам за день прода выбирается правило, какие проходы по таблице
        бесполезны (DRAWING_TABLE_PASS_GATE); само правило здесь не решается.
        """
        x1, y1, x2, y2 = (list(region.bbox) + [0.0] * 4)[:4]
        best_rows, best_share = 0, 0.0
        for bbox, rows in self._mineru_tables.get(int(page), []):
            share = _overlap_share(region.bbox, bbox)
            if share > best_share:
                best_rows, best_share = rows, share
        outcome = ("строк %d" % len(payload["tables"][-1]["rows"])) if payload else "пусто"
        logger.info(
            "Qwen-VL таблица: стр. %s, область %.4f листа (%.3f x %.3f), сетка %dx%d, "
            "у MinerU строк %d (перекрытие %.2f), итог %s, %.1f с",
            sheet, region.area, x2 - x1, y2 - y1, region.rows, region.cols,
            best_rows, best_share, outcome, time.monotonic() - started,
        )

    def _log_sheet(
        self, image_ref: str, sheet: Any, mode: str, fields: int, lines: int,
        regions_read: int, regions: int, started: float,
    ) -> None:
        """Итог по листу: один вызов `process` — одна строка."""
        logger.info(
            "Qwen-VL итог: лист %s стр. %s, режим %s, полей %d, строк текста %d, "
            "областей %d из %d, модель %s, %.1f с",
            image_ref, sheet, mode, fields, lines, regions_read, regions,
            self.qwen.model, time.monotonic() - started,
        )

    def build_fragment(
        self,
        drawing_result: Dict[str, Any],
        source: Fragment,
        metadata: Dict[str, Any],
    ) -> Optional[Fragment]:
        """Строит фрагмент типа `drawing` на месте фрагмента-изображения."""
        fields = drawing_result.get("parsed_fields") or []
        payload = dict(drawing_result.get("payload") or {})
        # Текст листа идёт в content.text, а в payload остаётся только число
        # строк: иначе потребитель индексировал бы его дважды.
        transcript = payload.pop("transcript_lines", None) or []
        if transcript:
            payload["transcript_line_count"] = len(transcript)
        if not fields and not payload.get("tables") and not transcript:
            return None

        mode = drawing_result.get("mode", MODE_SHEET_ONLY)
        method, level = _PROVENANCE_BY_MODE.get(mode, ("vlm_full_page", 7))
        payload.update({
            "detected_count": drawing_result.get("detected_count", 0),
            "recognition_mode": mode,
        })
        mechanisms = dict(drawing_result.get("completeness_mechanisms") or {})
        links_stats = payload.pop("dimension_links", None)
        if links_stats is not None:
            # Учёт связи размеров — служебный: в payload его адаптер RAG
            # вывел бы строкой в индекс (`contract_finalize._diagnostics_aside`),
            # поэтому он сразу лежит там, где тот флаг держит служебное.
            diagnostics = dict(mechanisms.get("drawing_diagnostics") or {})
            diagnostics["dimension_links"] = links_stats
            mechanisms["drawing_diagnostics"] = diagnostics
        geometry_stats = payload.pop("dimension_geometry", None)
        if geometry_stats is not None:
            # Учёт размерных линий на растре — служебный, как учёт связи выше.
            diagnostics = dict(mechanisms.get("drawing_diagnostics") or {})
            diagnostics["dimension_geometry"] = geometry_stats
            mechanisms["drawing_diagnostics"] = diagnostics
        fragment = Fragment(
            fragment_id=source.fragment_id,
            type="drawing",
            content=Content(
                # Переписанный текст листа — то, по чему лист находят поиском.
                text="\n".join(transcript) or None,
                image_ref=source.content.image_ref,
                structured_drawing_fields=[DrawingField(**f) for f in fields],
                structured_payload=payload,
            ),
            position=source.position.model_copy(deep=True) if source.position else Position(page=1, bbox=[0, 0, 1, 1]),
            section_title=source.section_title,
            section_path=list(source.section_path),
            confidence=round(float(drawing_result.get("avg_confidence", 0.0)), 3),
            completeness=drawing_result.get("completeness"),
            structure_score=drawing_result.get("structure_score"),
            completeness_mechanisms=mechanisms,
            missing_regions=[
                {**region, "page": source.position.page if source.position else 0,
                 "sheet": source.position.sheet if source.position else None}
                for region in drawing_result.get("missing_regions") or []
            ],
            # Неизвестная уверенность картинки-источника к листу не относится:
            # у листа своя уверенность — по полям модели.
            warnings=list(dict.fromkeys(
                [w for w in source.warnings if w != CONFIDENCE_UNKNOWN]
                + list(drawing_result.get("warnings") or []))),
            provenance=Provenance(method=method, strategy_level=level, source="drawing",
                                  source_unit_id=source.provenance.source_unit_id),
            graph_nodes=list(source.graph_nodes),
            relations=list(source.relations),
        )
        if fragment.position:
            fragment.position.bbox_exact = False
            fragment.position.page_start = fragment.position.page_end = fragment.position.page
        apply_drawing_quality(fragment)
        return fragment

    def enrich_fragments(
        self, fragments: List[Fragment], metadata: Dict[str, Any],
        phase: Optional[str] = None,
    ) -> List[Fragment]:
        """
        Заменяет image-фрагменты на drawing-фрагменты там, где получилось, и
        отдельно разбирает лист целиком, если сам документ — растровый
        чертёж. Без второго обработчик молчал на сканах и фотографиях
        чертежей: фрагмента `image` в таком документе нет.

        `phase="partial"` или `"fast"` (только с DRAWING_TWO_PHASE) — первая фаза: лист
        читается одним проходом штампа, текст лестницы остаётся в документе,
        вырезки MinerU и остальные проходы модели ждут второй фазы.
        """
        self._phase1 = bool((settings.DRAWING_TWO_PHASE or settings.DRAWING_DEFER_VLM)
                            and phase in ("partial", "fast"))
        # Режим без модели (DRAWING_DEFER_VLM): первая фаза без прохода штампа, и
        # ни один вызов модели не делается — всё ждёт полного чтения.
        self._defer_vlm = bool(self._phase1 and settings.DRAWING_DEFER_VLM)
        # Быстрый проход (`phase="fast"`, LADDER_FAST_PASS) — частный случай
        # первой фазы: только штамп, область без разметки MinerU.
        self._fast_pass = bool(self._phase1 and phase == "fast" and settings.LADDER_FAST_PASS)
        self.phase1_deferred = False
        # Рамки полей листов для дочитывания после сведения D3 (оба флага):
        # по (image_ref, страница) — так их находит фрагмент листа. Живут
        # только на время документа.
        self._reread_crops = (
            {} if settings.DRAWING_DISPUTED_REREAD and settings.DRAWING_READINGS_RECONCILED
            and not self._phase1 else None
        )
        # Картинки MinerU во весь лист — только этого документа: обработчик
        # живёт дольше документа, и ссылка прошлого документа не должна
        # делать листом вырезку следующего.
        self._whole_images = set()
        # Листы для «Что изображено» (DRAWING_WHAT_DRAWN): по (image_ref, страница
        # документа), как их находит фрагмент листа.
        self._what_drawn_sheets = {}
        if settings.DRAWING_SOURCE_CACHE:
            # Байты исходника и открытый PDF — на время документа (N-18).
            # Вырезки MinerU малы и читаются по разу: их байты не держатся.
            self._source_uri = str(metadata.get("source_path") or "")
            self._source_cache = {}
            self._pdf_cache = {}
        try:
            return self._enrich_fragments(fragments, metadata)
        finally:
            self._reread_crops = None
            self._whole_images = set()
            self._what_drawn_sheets = None
            self._phase1 = False
            self._fast_pass = False
            self._defer_vlm = False
            self._drop_source_cache()

    def _enrich_fragments(
        self, fragments: List[Fragment], metadata: Dict[str, Any]
    ) -> List[Fragment]:
        result: List[Fragment] = []
        # Прочтения по страницам, накопленные вызовами `process()`: вырезка
        # вида и сама страница читаются разными вызовами, а надпись у них
        # одна. Вырезки идут до прохода по странице, поэтому страница видит
        # их прочтения, а не наоборот.
        page_fields: Dict[int, List[Dict[str, Any]]] = {}
        text_document = settings.DRAWING_PAGE_CLASSIFIER_ENABLED and _is_text_document(fragments, metadata)
        # Страницы, которые ветвь «лист целиком» прочитает сама: мелкие
        # вырезки с них в модель не уходят (DRAWING_SKIP_SMALL_CROPS).
        whole_pages = self._pages_read_whole(metadata)
        # Вырезки, отданные модели (потолок DRAWING_CROP_MAX_PER_DOC), и
        # вырезки для одновременного чтения (DRAWING_CROPS_PARALLEL).
        crops_sent = 0
        parallel_crops = max(1, int(settings.DRAWING_CROPS_PARALLEL or 1))
        crop_jobs: List[Tuple[int, Fragment]] = []
        # Мягкий лимит задачи на вырезке (DRAWING_ROBUST_PASSES): прочитанные
        # вырезки остаются, следующие в модель не уходят.
        soft_limit = False
        for fragment in fragments:
            # Векторный чертёж уже разобран парсером по текстовому слою —
            # там точные значения и углы, читать нечего.
            if fragment.type == "drawing":
                result.append(fragment)
                continue
            if fragment.type != "image" or not fragment.content.image_ref:
                result.append(fragment)
                continue
            if text_document and _is_small_picture(fragment):
                # Логотип или печать в тексте: чертежом не становится и
                # вызова модели не стоит. Фрагмент остаётся картинкой.
                result.append(fragment)
                continue
            if self._crop_covered_by_whole_page(fragment, whole_pages):
                # Мелкая вырезка вида со страницы, которую ветвь «лист
                # целиком» прочитает сама: то же содержимое в более крупном
                # масштабе, новых пикселей в ней нет. Замеренное покрытие:
                # у вырезок с долей площади ниже порога все надписи и все
                # слова нашлись в проходе по странице.
                #
                # Пропускаются только мелкие вырезки. Широкий вариант
                # (пропускать с читаемой целиком страницы все вырезки) ждёт
                # сшивки чтений между вызовами `process()`: `merge_readings`
                # сливает показания внутри одного вызова, поэтому допуски и
                # знаки вида `⌀6,6-0,05`, `10°±1°` прочитались на крупной
                # вырезке, а в проходе по странице остались без формы
                # допуска — то есть потерялись бы.
                result.append(fragment)
                continue
            if self._phase1:
                # Первая фаза: вырезка вида ждёт полного чтения и остаётся
                # картинкой — без пометок, она не потеряна, а отложена.
                self.phase1_deferred = True
                result.append(fragment)
                continue
            if settings.DRAWING_CROP_GATE:
                gate = self._crop_gate(fragment, crops_sent)
                if gate == _CROP_CAPPED:
                    # Потолок вырезок документа (N-06): картинка остаётся
                    # картинкой, пометка говорит, что модель её не видела.
                    fragment.warnings = list(dict.fromkeys(fragment.warnings + [_CROP_CAPPED]))
                if gate is not None:
                    result.append(fragment)
                    continue
                crops_sent += 1
            if parallel_crops > 1:
                # Срок проверяется, когда вырезка начинается (`_read_crops_parallel`).
                crop_jobs.append((len(result), fragment))
                result.append(fragment)
                continue
            left = deadline.remaining()
            if soft_limit or (left is not None and left < settings.VLM_TIMEOUT):
                # До срока задачи не уложится даже один вызов модели: лучше
                # сохранить документ с пометкой, чем потерять его целиком.
                _mark_no_time(fragment)
                result.append(fragment)
                continue
            try:
                result.append(self._read_crop(fragment, fragments, metadata, page_fields))
            except SoftTimeLimitExceeded:
                if not settings.DRAWING_ROBUST_PASSES:
                    raise
                logger.warning("Мягкий лимит задачи на вырезке %s: прочитанные вырезки остаются",
                               fragment.content.image_ref)
                soft_limit = True
                _mark_no_time(fragment)
                result.append(fragment)
        if crop_jobs:
            self._read_crops_parallel(crop_jobs, result, fragments, metadata, page_fields,
                                      parallel_crops)

        had_drawings = any(f.type == "drawing" for f in result)
        sheets = self._sheet_drawings(result, metadata, page_fields)
        pdf_full_read = self._full_read_pdf(metadata)
        if sheets and (pdf_full_read or (had_drawings and settings.DRAWING_SHEET_MISSING_PAGES)
                       or self._per_page_sheets(metadata) is not None):
            # Дочитанный лист встаёт перед фрагментами своей страницы, а не
            # в начало документа: порядок страниц сохраняется.
            for sheet in sheets:
                page = sheet.position.page
                index = next((i for i, f in enumerate(result)
                              if f.position is not None and f.position.page >= page), len(result))
                result.insert(index, sheet)
        elif sheets:
            result[0:0] = sheets
        elif (not any(f.type == "drawing" for f in result) and not self.phase1_deferred
              and self._source_is_raster_drawing(metadata)):
            # Первая фаза без прочитанного штампа — лист не «не распознан», а
            # ждёт полного чтения: пометки нет.
            for fragment in result:
                fragment.review_required = True
                fragment.warnings = list(dict.fromkeys(fragment.warnings + ["DRAWING_NOT_RECOGNIZED"]))
        if settings.DRAWING_READINGS_RECONCILED:
            # До правки абзацев распознавания: слой страницы — одно из
            # прочтений, и сводится он в том виде, в каком его дал движок.
            reading_reconcile.apply(result)
            if self._reread_crops is not None:
                # D3 свёл прочтения, D4 дочитывает то, что осталось спорным.
                self._reread_reconciled(result)
        if settings.DRAWING_SENSE_RULES:
            # После сведения и дочитывания: правила смотрят на итог прочтений
            # (толщина из штампа против «50,5*», шероховатость поверх размера,
            # вид величины против вида связи). До размещения полей: рамки
            # вырезок здесь ещё в долях вырезки, как их понимает D3.
            changed = sense_rules.apply(result)
            if any(changed.values()):
                logger.info("Правила здравого смысла: %s", changed)
        if settings.DRAWING_WHAT_DRAWN and self._what_drawn_sheets:
            # После правил: величины листа окончательные, связи `link` проверены.
            # До размещения полей: рамки ещё в долях выправленного листа —
            # того, что уходит в модель.
            self._what_drawn_pass(result)
        if settings.DRAWING_RESCAN_POOR_OCR_PAGES and not self._phase1:
            result.extend(self._rescan_poor_pages(result, metadata))
        if settings.DRAWING_STAMP_ALL_PAGES and not self._defer_vlm:
            try:
                result.extend(self._stamp_pages(result, metadata))
            except (SoftTimeLimitExceeded, deadline.Cancelled):
                raise
            except Exception as exc:  # noqa: BLE001 — штамп страниц не роняет документ
                logger.error("Штамп страниц без полей штампа не прочитан: %s", exc)
        if settings.DRAWING_ROUTE_SHEET_TEXT_VLM and not self._phase1:
            # C8: штамп и ТТ страницы-чертежа — модели, а не OCR. После
            # штампа всех страниц: страница, штамп которой уже прочитан, не
            # читается второй раз.
            result = sheet_text_route.apply(self, result, metadata)
        sheet_text_route.attach_rejected(self.qwen, result)
        # Модель не ответила документу ни разу и отказывала как сервис:
        # непрочитанные листы — свойство минуты, а не документа. С
        # PARSE_REQUEUE_ON_OUTAGE документ ставится в очередь (ServiceOutage).
        outage.check_vlm()
        if settings.DRAWING_TRANSCRIPT_FIXES_OCR:
            result = apply_transcripts(result)
        if settings.DRAWING_SUPPRESS_STALE_ON_FULL_READ:
            # После правки абзацев: исправленный абзац к этому моменту —
            # текст модели, и убирается как повтор, а не как расхождение.
            result = suppress_stale_sources(result)
        if settings.DRAWING_LEXICON_FIX:
            # Фамилии подписантов, стандарты, термины — по закрытым спискам
            # (C15, F5). После всех прочтений и штампов всех страниц, до
            # размещения полей: правится итог, рамки не трогаются.
            from core.providers import lexicon_fix

            fixed = lexicon_fix.apply(result)
            if any(fixed.values()):
                logger.info("Правка по словарям: %s", fixed)
        if settings.DRAWING_FIELD_PLACEMENT_V2:
            # Последним: сведение D3 и дочитывание D4 работают в координатах
            # вырезок и выправленного листа, а наружу поля уходят в долях страницы.
            result = field_placement.apply(result)
        return result

    # ------------------------------------------------------- вырезки MinerU
    def _read_crop(
        self, fragment: Fragment, fragments: List[Fragment], metadata: Dict[str, Any],
        page_fields: Dict[int, List[Dict[str, Any]]],
        fields: Optional[List[Dict[str, Any]]] = None, in_pool: bool = False,
    ) -> Fragment:
        """
        Вырезка MinerU -> фрагмент чертежа; не вышло — сама вырезка.
        `in_pool` — вызов из `_read_crops_parallel`: отмена вырезки уходит
        наверх, к потоку страницы; по очереди всё ловится, как раньше.
        """
        if ((settings.DRAWING_CORNER_ROUGHNESS or settings.DRAWING_MARGIN_COLUMNS
                or settings.DRAWING_WHAT_DRAWN) and _covers_page(fragment)):
            # Картинка MinerU на всю страницу — лист целиком, хотя и
            # читается как вырезка: у неё есть угол рамки со знаком
            # общей шероховатости (`_corner_roughness`).
            self._whole_images.add(fragment.content.image_ref)
        try:
            sheet_page = int(fragment.position.page) if fragment.position else 0
            # Текст страницы внутри вырезки — только с широкими полями из
            # текста (N-04): без флага вызов прежний.
            extra = {}
            if settings.DRAWING_FIELDS_FROM_TEXT_WIDE:
                lines = _crop_lines(fragment, fragments)
                if lines:
                    extra["crop_lines"] = lines
            drawing_result = self.process(
                fragment.content.image_ref, metadata,
                log_page=fragment.position.page if fragment.position else None,
                page_fields=(page_fields.setdefault(sheet_page, []) if fields is None else fields),
                **extra,
            )
            enriched = self.build_fragment(drawing_result, fragment, metadata)
        except SoftTimeLimitExceeded:
            raise
        except deadline.Cancelled as exc:
            if in_pool:
                raise
            logger.error("Обработка чертежа %s не удалась: %s",
                         fragment.content.image_ref, exc)
            enriched = None
        except Exception as exc:  # noqa: BLE001 — чертёж не должен ронять документ
            logger.error("Обработка чертежа %s не удалась: %s",
                         fragment.content.image_ref, exc)
            enriched = None
        if enriched is None and self._source_is_raster_drawing(metadata):
            fragment.review_required = True
            fragment.warnings = list(dict.fromkeys(fragment.warnings + ["DRAWING_NOT_RECOGNIZED"]))
        return enriched or fragment

    def _read_crops_parallel(
        self, jobs: List[Tuple[int, Fragment]], result: List[Fragment],
        fragments: List[Fragment], metadata: Dict[str, Any],
        page_fields: Dict[int, List[Dict[str, Any]]], workers: int,
    ) -> None:
        """
        Вырезки разных страниц — одновременно (DRAWING_CROPS_PARALLEL, N-20),
        вырезки одной страницы — по очереди и в порядке документа: они
        делят список прочтений страницы. Вызовы модели по-прежнему проходят
        места GPU_GATE и пул соединений клиента. Результат встаёт на место
        вырезки в `result`.
        """
        by_page: Dict[int, List[Tuple[int, Fragment]]] = {}
        for index, fragment in jobs:
            page = int(fragment.position.page) if fragment.position else 0
            by_page.setdefault(page, []).append((index, fragment))
        lists = {page: page_fields.setdefault(page, []) for page in by_page}
        abort = threading.Event()
        # Законченные вырезки по месту в `result`: при мягком лимите задачи
        # (DRAWING_ROBUST_PASSES) они остаются, даже если их страница не
        # дочитана. После сбора (`closed`) поздние потоки сюда не пишут.
        finished: Dict[int, Fragment] = {}
        lock = threading.Lock()
        closed = [False]

        def keep(index: int, fragment: Fragment) -> None:
            with lock:
                if not closed[0]:
                    finished[index] = fragment

        def run(page: int) -> List[Tuple[int, Fragment]]:
            done: List[Tuple[int, Fragment]] = []
            for index, fragment in by_page[page]:
                left = deadline.remaining()
                if abort.is_set() or (left is not None and left < settings.VLM_TIMEOUT):
                    _mark_no_time(fragment)
                    done.append((index, fragment))
                    continue
                try:
                    with deadline.cancel_on(abort):
                        done.append((index, self._read_crop(
                            fragment, fragments, metadata, page_fields, lists[page],
                            in_pool=True)))
                except deadline.Cancelled:
                    done.append((index, fragment))
                keep(*done[-1])
            return done

        pool = ThreadPoolExecutor(max_workers=min(workers, len(by_page)),
                                  thread_name_prefix="drawing-crop")
        try:
            # Срок задачи хранится в contextvars: потоку нужна копия контекста.
            futures = [pool.submit(contextvars.copy_context().run, run, page) for page in by_page]
            for future in futures:
                for index, fragment in future.result():
                    result[index] = fragment
        except SoftTimeLimitExceeded:
            abort.set()
            if not settings.DRAWING_ROBUST_PASSES:
                raise
            # Мягкий лимит, пока вырезки читались разом: законченные остаются,
            # недочитанные — картинками с пометкой нехватки времени.
            with lock:
                closed[0] = True
                done = dict(finished)
            for index, fragment in jobs:
                if index in done:
                    result[index] = done[index]
                else:
                    _mark_no_time(fragment)
            logger.warning("Мягкий лимит задачи при чтении вырезок: прочитано %d из %d",
                           len(done), len(jobs))
        except BaseException:
            # Обрыв задачи: вырезки из очереди не начинаются, начатые бросают
            # работу перед следующим вызовом модели (как у листов).
            abort.set()
            raise
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _crop_gate(self, fragment: Fragment, sent: int) -> Optional[str]:
        """
        Пропустить ли вырезку мимо модели (DRAWING_CROP_GATE, N-06). `None` —
        читать; `_CROP_CAPPED` — потолок документа исчерпан; иное — причина
        (мала, не похожа на чертёж). Похожесть — по растровому детектору:
        фото, снимок экрана, пустая или слишком мелкая картинка и страница
        текста без линий таблицы чертежом не бывают.
        """
        share = _page_area_share(fragment)
        if share is not None and share < float(settings.DRAWING_CROP_MIN_AREA):
            return "small"
        data = self._read(str(fragment.content.image_ref or ""))
        if data:
            verdict = raster_drawing.analyse(data)
            signals = verdict.signals or {}
            if verdict.kind in (raster_drawing.KIND_PHOTO, raster_drawing.KIND_SCREENSHOT):
                return verdict.kind
            if verdict.kind == raster_drawing.KIND_UNREADABLE and (
                    "ink" not in signals or float(signals["ink"]) < raster_drawing._INK_BLANK):
                return "unreadable"
            if (verdict.kind == raster_drawing.KIND_TEXT_SCAN
                    and int(signals.get("long_rules") or 0) < _CROP_TABLE_RULES):
                return "text"
        if sent >= max(0, int(settings.DRAWING_CROP_MAX_PER_DOC)):
            return _CROP_CAPPED
        return None

    # ------------------------------------------- перечитывание плохого скана
    def _rescan_poor_pages(
        self, fragments: List[Fragment], metadata: Dict[str, Any]
    ) -> List[Fragment]:
        """
        Страницы, у которых распознавание испорчено, читаются моделью
        (DRAWING_RESCAN_POOR_OCR_PAGES).

        Берётся тот же проход «весь текст листа», которым читаются листы при
        полном чтении, но без чтения надписей и областей: нужен только текст
        страницы. Дальше абзацы распознавания правит существующий шаг
        `core/drawing_transcript.py`, а повторы убирает
        `core/drawing_stale_sources.py`.

        Страница, текст которой модель уже переписала, повторно не читается.
        """
        source_uri = str(metadata.get("source_path") or "")
        if not source_uri or not self.qwen.available:
            return []
        transcribed = {
            int(fragment.position.page) for fragment in fragments
            if fragment.type == "drawing" and fragment.position is not None
            and (fragment.content.structured_payload or {}).get("transcript_line_count")
        }
        verdicts = poor_pages(
            fragments, settings.DRAWING_RESCAN_OCR_SCORE,
            settings.DRAWING_RESCAN_MIXED_SHARE,
        )
        pages = [page for page in verdicts if page not in transcribed]
        if not pages:
            return []
        sheets: List[Fragment] = []
        for page in pages[: settings.DRAWING_RESCAN_MAX_PAGES]:
            left = deadline.remaining()
            if left is not None and left < settings.VLM_TIMEOUT:
                logger.warning(
                    "Страница %d файла %s не перечитана: до срока задачи %.0f с",
                    page, source_uri, left,
                )
                break
            verdict = verdicts[page]
            logger.info(
                "Страница %d: распознавание испорчено (оценка %.2f, смешанных "
                "слов %.0f%%, признаки %s) — текст читает модель",
                page, verdict.score, verdict.mixed_share * 100,
                ",".join(verdict.reasons),
            )
            try:
                drawing_result = self.process(
                    source_uri, metadata, page, transcribe=True,
                    log_page=page, text_only=True,
                )
            except SoftTimeLimitExceeded:
                raise
            except Exception as exc:  # noqa: BLE001 — страница не роняет документ
                logger.error("Перечитывание страницы %d файла %s не удалось: %s",
                             page, source_uri, exc)
                continue
            # Ответ `process` — ещё не фрагмент: строки лежат в
            # `payload.transcript_lines`, а `transcript_line_count` считает
            # уже `build_fragment`. Неполное прочтение (часть листа не
            # прочитана) тоже идёт дальше: пропуски уходят в missing_regions,
            # а `transcript_complete=False` остаётся в payload.
            if not (drawing_result.get("payload") or {}).get("transcript_lines"):
                continue
            anchor = Fragment(
                fragment_id=f"{metadata.get('doc_id') or 'doc'}-rescan-{page:03d}",
                type="image",
                content=Content(image_ref=source_uri),
                position=Position(page=int(page), bbox=[0.0, 0.0, 1.0, 1.0], order=0),
                confidence=0.0, completeness=0.0,
                provenance=Provenance(method="vlm_full_page", strategy_level=7,
                                      source="drawing"),
            )
            sheet = self.build_fragment(drawing_result, anchor, metadata)
            if sheet is None:
                continue
            payload = sheet.content.structured_payload or {}
            payload["rescan_reason"] = verdict.as_dict()
            sheets.append(sheet)
        return sheets

    def _stamp_pages(self, fragments: List[Fragment], metadata: Dict[str, Any]) -> List[Fragment]:
        """
        Штамп страниц, у которых нет ни одного поля основной надписи
        (DRAWING_STAMP_ALL_PAGES).

        Демо-проверка 24.11: лист 1 СБ ТАДУ 687000.001 и все 4 листа его
        спецификации прошли текстовым путём (OCR и таблицы MinerU): ветка
        чертежей читала только область рисунков или не читала ничего, и
        наименования изделия «Коробка соединительная клеммная СКК-01» не
        было нигде. Страница со штампом узнаётся по подписям граф в её
        тексте («Изм.», «Разраб.», «Пров.», «Утв.», «Лист», «№ докум.»);
        штамп читается тем же проходом штампа (с боковой колонкой), по сетке,
        рамке или месту ГОСТ, и уходит отдельным чертёжным фрагментом только
        с полями штампа.
        """
        source_uri = str(metadata.get("source_path") or "")
        if not source_uri or not self.qwen.available:
            return []
        stamped = {
            int(f.position.page) for f in fragments
            if f.type == "drawing" and f.position is not None
            and any(field.category == "title_block" for field in f.content.structured_drawing_fields or [])
        }
        texts: Dict[int, List[str]] = {}
        sheets_like: set = set()
        for fragment in fragments:
            if fragment.position is None:
                continue
            page = int(fragment.position.page)
            content = fragment.content
            table = content.table_data
            parts = [content.text or ""]
            parts += [" ".join(str(c) for c in row) for row in getattr(table, "rows", None) or []]
            texts.setdefault(page, []).extend(parts)
            # Лист ЕСКД и без подписей штампа в тексте: на странице есть
            # чертёжный фрагмент (вырезка рисунка) или спецификация, прочитанная
            # моделью, — штамп в её таблицу модель не переписывает.
            headers = " ".join(getattr(table, "headers", None) or []).casefold()
            if fragment.type == "drawing" or (
                    fragment.provenance is not None and fragment.provenance.method == "vlm_escalation"
                    and "обозначение" in headers and "наименование" in headers):
                sheets_like.add(page)
        pages = [page for page in sorted(texts) if page not in stamped and (
            page in sheets_like or _stamp_marks("\n".join(texts[page])) >= _STAMP_MARKS_MIN)]
        sheets: List[Fragment] = []
        for page in pages[: settings.DRAWING_STAMP_ALL_PAGES_MAX]:
            left = deadline.remaining()
            if left is not None and left < settings.VLM_TIMEOUT:
                logger.warning("Штамп страницы %d не прочитан: до срока задачи %.0f с", page, left)
                break
            try:
                sheet = self._stamp_page(source_uri, metadata, page)
            except SoftTimeLimitExceeded:
                raise
            except Exception as exc:  # noqa: BLE001 — штамп не роняет документ
                logger.error("Штамп страницы %d файла %s не прочитан: %s", page, source_uri, exc)
                continue
            if sheet is not None:
                sheets.append(sheet)
        return sheets

    def _stamp_page(self, source_uri: str, metadata: Dict[str, Any], page: int,
                    process_rule: bool = False, transcribe: bool = False) -> Optional[Fragment]:
        """
        Отдельный фрагмент штампа страницы.

        `process_rule` — первая фаза (DRAWING_TWO_PHASE): область штампа
        выбирается ровно как в `_process` (запасное место по ГОСТ — только с
        DRAWING_STAMP_FALLBACK/DRAWING_NATIVE_TILES и с разрешением листа).
        Иначе вырезка другая, и вторая фаза не берёт ответ штампа из
        VLM_RESPONSE_CACHE, а платит за него ещё раз. `transcribe` — первая
        фаза плохого скана (DRAWING_PHASE1_TRANSCRIBE): ещё и весь текст листа.
        """
        image = self._open(source_uri, page)
        if image is None:
            return None
        layout = drawing_vision.analyse(image) if self.vision_enabled else drawing_vision.plain(image)
        if process_rule:
            region = layout.title_block
            # Быстрый проход (LADDER_FAST_PASS): разметки MinerU нет, область
            # штампа — от геометрии листа, а без неё — запасное место по ГОСТ
            # всегда: иначе лист остался бы без карточки штампа до полного
            # чтения. Вторая фаза может прочитать другую вырезку (промах кэша
            # модели, ~1 с на лист) — цена быстрого прохода.
            if region is None and (settings.DRAWING_STAMP_FALLBACK or settings.DRAWING_NATIVE_TILES
                                   or self._fast_pass):
                region = self._fallback_title_region(layout, image)
        else:
            region = layout.title_block or drawing_vision.fallback_title_block(layout)
        if region is None and not transcribe:
            return None
        fields: List[Dict[str, Any]] = []
        payload: Dict[str, Any] = {"layout": layout.as_dict(), "tables": [], "stamp_only": True,
                                   "coordinate_reference": "deskewed_page"}
        native = self._native_sheet(source_uri, page, image, layout)
        read = region is not None and self._read_title_block(layout, region, fields, payload, native=native)
        lines: Optional[List[str]] = None
        if transcribe:
            missing: List[Dict[str, Any]] = []
            lines = self._transcribe(layout.image, payload, missing, gpu_gate.budget_now())
            if lines:
                payload["transcript_lines"] = lines
        if not lines and (not read or not fields):
            return None
        anchor = Fragment(
            fragment_id=f"{metadata.get('doc_id') or 'doc'}-stamp-{page:03d}",
            type="image",
            content=Content(image_ref=source_uri),
            position=Position(page=int(page), bbox=[0.0, 0.0, 1.0, 1.0], order=0),
            confidence=0.0, completeness=0.0,
            provenance=Provenance(method="vlm_full_page", strategy_level=7, source="drawing"),
        )
        result = {
            "detected_count": len(fields), "parsed_fields": fields,
            "avg_confidence": sum(f["confidence"] for f in fields) / len(fields) if fields else 0.0,
            "completeness": None, "structure_score": 0.0, "missing_regions": [], "warnings": [],
            "completeness_mechanisms": {}, "mode": MODE_VISION_VLM, "payload": payload,
        }
        logger.info("Штамп страницы %d прочитан отдельно: граф %d", page, len(fields))
        return self.build_fragment(result, anchor, metadata)

    @staticmethod
    def _fallback_title_region(layout, image) -> Optional[drawing_vision.Region]:
        """
        Запасное место штампа по ГОСТ, как его берёт `_process`: с
        DRAWING_STAMP_FALLBACK_GOST — по разрешению листа. Одно правило на
        `_process` и первую фазу: вырезка штампа одна и та же, и ответ
        модели второй раз берётся из кэша.
        """
        if settings.DRAWING_STAMP_FALLBACK_GOST:
            return drawing_vision.fallback_title_block(layout, dpi=_image_dpi(image))
        return drawing_vision.fallback_title_block(layout)

    def _phase1_sheets(
        self, source_uri: str, metadata: Dict[str, Any], pages: List[Any],
        fragments: List[Fragment],
    ) -> List[Fragment]:
        """
        Первая фаза листов (DRAWING_TWO_PHASE): по листу — один проход штампа
        (с боковой колонкой), текст лестницы остаётся в документе. Лист без
        прочитанного штампа не теряется и не помечается: его прочитает вторая
        фаза. С DRAWING_PHASE1_TRANSCRIBE лист, у которого текста лестницы
        мало (плохой скан), читается и проходом «весь текст листа».
        """
        if self._defer_vlm:
            # Модель выключена (DRAWING_DEFER_VLM): штамп тоже ждёт полного чтения.
            if pages:
                self.phase1_deferred = True
                logger.info("Режим без модели %s: листов %d — чтение отложено", source_uri, len(pages))
            return []
        ladder_chars = _ladder_chars_by_page(fragments) if settings.DRAWING_PHASE1_TRANSCRIBE else {}
        sheets: List[Fragment] = []
        for page in pages:
            left = deadline.remaining()
            if left is not None and left < settings.VLM_TIMEOUT:
                logger.warning("Первая фаза: штамп листа %s стр. %s не прочитан — до срока задачи %.0f с",
                               source_uri, page, left)
                break
            self.phase1_deferred = True
            # Быстрый проход читает моделью только штамп: «весь текст листа»
            # ждёт полного чтения вместе с остальными проходами.
            transcribe = (settings.DRAWING_PHASE1_TRANSCRIBE and not self._fast_pass
                          and ladder_chars.get(int(page), 0) < settings.DRAWING_PHASE1_TRANSCRIBE_MIN_CHARS)
            try:
                # Те же часы и контекст вызовов, что у листа в `process`.
                with gpu_gate.budget_clock():
                    tokens = self._sheet_context(int(page), None)
                    try:
                        sheet = self._stamp_page(source_uri, metadata, int(page),
                                                 process_rule=True, transcribe=transcribe)
                    finally:
                        for reset, token in reversed(tokens):
                            reset(token)
            except (SoftTimeLimitExceeded, deadline.Cancelled):
                raise
            except Exception as exc:  # noqa: BLE001 — штамп не роняет документ
                logger.error("Первая фаза: штамп листа %s стр. %s не прочитан: %s", source_uri, page, exc)
                continue
            if sheet is not None:
                sheets.append(sheet)
        logger.info("Первая фаза %s: листов %d, штампов прочитано %d — полное чтение отложено",
                    source_uri, len(pages), len(sheets))
        return sheets

    # -------------------------------------------------- лист-картинка целиком
    def _sheet_drawings(
        self, fragments: List[Fragment], metadata: Dict[str, Any],
        page_fields: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    ) -> List[Fragment]:
        """
        Разбор листов целиком, когда документ — скан или фото чертежа.

        `page_fields` — прочтения по страницам из уже разобранных вырезок
        той же страницы (см. `process`). Без него проход по странице
        сводит прочтения только внутри своего вызова, как раньше.

        У скана PDF разбирается каждый чертёжный лист (по классификации
        лестницы), а не только файл как одна картинка: PDF как растр не
        открывается, и ветка молча вернула бы пустой результат.
        """
        # Листы по каждой странице (DRAWING_SHEETS_PER_PAGE, N-08) заменяют
        # только решение «документ — растровый чертёж» (половина первых 8
        # страниц): ворота полного чтения и уже нарезанных вырезок прежние.
        per_page = self._per_page_sheets(metadata)
        full_read = self._sheet_full_read(metadata, per_page)
        raster_sheets = per_page is not None or self._source_is_raster_drawing(metadata)
        drawings = [fragment for fragment in fragments if fragment.type == "drawing"]
        drawn_pages = {int(f.position.page) for f in drawings if f.position is not None}
        # Нарезанные MinerU картинки листа — это виды, а не лист: штамп,
        # номер листа и примечания остаются за ними. При полном чтении
        # картинки лист читается целиком и в этом случае.
        only_undrawn = False
        if not full_read and drawings:
            # Листы без единого фрагмента drawing (повёрнутый лист, который
            # MinerU принял за таблицу) иначе не читались моделью вовсе.
            # Фрагмент без страницы не даёт сказать, какой лист уже прочитан.
            if (not settings.DRAWING_SHEET_MISSING_PAGES
                    or len(drawn_pages) == 0 or any(f.position is None for f in drawings)
                    or not raster_sheets):
                return []
            only_undrawn = True
        if not full_read and not raster_sheets:
            return []

        source_uri = str(metadata.get("source_path") or "")
        if not source_uri:
            return []

        pages, limit = self._sheet_page_list(metadata, per_page)
        if only_undrawn:
            pages = [page for page in pages if int(page) not in drawn_pages]
            if not pages:
                return []
        sheets: List[Fragment] = []
        skipped = pages[limit:]
        chosen = pages[:limit]
        # Списки прочтений берутся здесь, в порядке страниц: потоки листов
        # получают каждый свой список и общий словарь не трогают.
        fields_of = [
            None if page_fields is None else page_fields.setdefault(int(page), [])
            for page in chosen
        ]
        self._mineru_tables = _tables_by_page(fragments)
        self._layer_lines = _layer_lines_by_page(fragments)
        if self._phase1:
            sheets = self._phase1_sheets(source_uri, metadata, chosen, fragments)
            if skipped and (sheets or fragments):
                # Листы за пределом DRAWING_MAX_SHEETS не читает и вторая
                # фаза — пометка та же, что сегодня.
                carrier = sheets[0] if sheets else fragments[0]
                note = "DRAWING_SHEETS_SKIPPED:" + ",".join(str(page) for page in skipped)
                carrier.review_required = True
                carrier.warnings = list(dict.fromkeys(carrier.warnings + [note]))
            return sheets
        readings = self._read_sheets(source_uri, metadata, chosen, full_read, fields_of)
        # Листы, начатые и потерянные (исключение листа, таймаут чтения
        # модели, пустой ответ), — DRAWING_LOST_SHEETS_SKIPPED.
        lost: List[Any] = []
        # Фрагменты собираются строго в порядке страниц, в каком бы порядке
        # ни закончились вызовы модели.
        for index, (page, drawing_result) in enumerate(zip(chosen, readings)):
            if drawing_result is _NO_TIME:
                skipped = pages[index:]
                break
            if drawing_result is None:
                lost.append(page)
                continue
            anchor = Fragment(
                # Нулевой номер: лист целиком идёт перед своими фрагментами и не
                # сталкивается с нумерацией нормализатора, которая с единицы.
                fragment_id=f"{metadata.get('doc_id') or 'doc'}-frag-000"
                + ("" if int(page) == 1 else f"-{page}"),
                type="image",
                content=Content(image_ref=source_uri),
                position=Position(page=int(page), bbox=[0.0, 0.0, 1.0, 1.0], order=0),
                confidence=0.0, completeness=0.0,
                provenance=Provenance(method="vision_plus_vlm", strategy_level=7, source="drawing"),
            )
            sheet = self.build_fragment(drawing_result, anchor, metadata)
            if sheet is not None:
                sheets.append(sheet)
            else:
                lost.append(page)
        if settings.DRAWING_LOST_SHEETS_SKIPPED and lost:
            # Потерянный лист — тот же непрочитанный лист, что и лист за
            # пределом: без этого он пропадал молча.
            logger.warning("Листы %s стр. %s прочитать не удалось", source_uri,
                           ", ".join(str(page) for page in lost))
            skipped = sorted({int(page) for page in list(lost) + list(skipped)})
        carrier = sheets[0] if sheets else None
        if (carrier is None and skipped and settings.DRAWING_LOST_SHEETS_SKIPPED
                and lost and fragments):
            # Ни один лист не прочитан, но у документа есть другие фрагменты
            # (вырезки MinerU, текст): пометка встаёт на первый из них, иначе
            # потеря листов не доходит до предупреждений документа.
            carrier = fragments[0]
        if skipped and carrier is not None:
            # Неразобранные листы не пропадают молча: пометка ведёт на проверку.
            note = "DRAWING_SHEETS_SKIPPED:" + ",".join(str(page) for page in skipped)
            carrier.review_required = True
            carrier.warnings = list(dict.fromkeys(carrier.warnings + [note]))
        return sheets

    def _read_sheets(
        self, source_uri: str, metadata: Dict[str, Any], pages: List[Any],
        full_read: bool, fields_of: List[Optional[List[Dict[str, Any]]]],
    ) -> List[Any]:
        """
        Ответы `process` по листам в порядке `pages`: результат, `None` —
        лист не разобран, `_NO_TIME` — до срока задачи вызов не уложится,
        и этот лист и все следующие не читаются.

        С VLM_SHEET_CONCURRENCY > 1 листы читаются одновременно, но не
        больше этого числа разом. Результат тот же, что и по очереди: каждый
        лист читается тем же вызовом `process` со своей страницей и своим
        списком прочтений страницы, отказ листа ловится у самого листа и
        соседей не трогает, а ответы возвращаются в порядке страниц.

        Одна и та же страница дважды в списке — по очереди: второй вызов
        видит прочтения первого через общий список, и порядок там важен.
        """
        # Два события, а не одно. `no_time` — лист увидел нехватку срока:
        # следующие листы не начинаются, а уже начатые доходят до конца, как
        # при чтении по очереди. `abort` — задача оборвалась: начатые листы
        # бросают работу перед следующим вызовом модели.
        no_time = threading.Event()
        abort = threading.Event()

        def read(page: Any, fields: Optional[List[Dict[str, Any]]]) -> Any:
            # Срок проверяется, когда лист дождался места, а не когда встал в
            # очередь. Лист, который увидел нехватку времени, останавливает
            # и все следующие, как остановка цикла при чтении по очереди.
            if no_time.is_set() or abort.is_set():
                return _NO_TIME
            left = deadline.remaining()
            if left is not None and left < settings.VLM_TIMEOUT:
                no_time.set()
                logger.warning("Разбор листа %s стр. %d пропущен: до срока задачи %.0f с",
                               source_uri, page, left)
                return _NO_TIME
            try:
                with deadline.cancel_on(abort):
                    return self.process(
                        source_uri, metadata, page, transcribe=full_read, page_fields=fields,
                    )
            except SoftTimeLimitExceeded:
                raise
            except deadline.Cancelled:
                return _NO_TIME
            except Exception as exc:  # noqa: BLE001 — чертёж не должен ронять документ
                logger.error("Разбор листа %s стр. %d не удался: %s", source_uri, page, exc)
                return None

        workers = min(max(1, int(settings.VLM_SHEET_CONCURRENCY)), len(pages))
        if workers <= 1 or len({int(page) for page in pages}) != len(pages):
            readings: List[Any] = []
            for page, fields in zip(pages, fields_of):
                try:
                    reading = read(page, fields)
                except SoftTimeLimitExceeded:
                    if not settings.DRAWING_ROBUST_PASSES:
                        raise
                    # Мягкий лимит задачи посреди листа (N-05): прочитанные
                    # листы остаются, этот и следующие — DRAWING_SHEETS_SKIPPED.
                    logger.warning("Мягкий лимит задачи на листе %s стр. %s: прочитано листов %d",
                                   source_uri, page, len(readings))
                    reading = _NO_TIME
                readings.append(reading)
                if reading is _NO_TIME:
                    break
            return readings + [_NO_TIME] * (len(pages) - len(readings))

        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="drawing-sheet")
        try:
            # Срок задачи хранится в contextvars: потоку нужна копия контекста.
            futures = [
                pool.submit(contextvars.copy_context().run, read, page, fields)
                for page, fields in zip(pages, fields_of)
            ]
            return [future.result() for future in futures]
        except SoftTimeLimitExceeded:
            abort.set()
            if not settings.DRAWING_ROBUST_PASSES:
                raise
            # Мягкий лимит, пока листы читались разом (N-05): законченные
            # листы остаются, недочитанные — DRAWING_SHEETS_SKIPPED.
            logger.warning("Мягкий лимит задачи при чтении листов %s: недочитанные пропущены",
                           source_uri)
            return [_finished(future) for future in futures]
        except BaseException:
            # Обрыв задачи (SoftTimeLimitExceeded приходит в главный поток,
            # пока он ждёт ответы): листы из очереди не начинаются, а начатые
            # бросают работу перед следующим вызовом модели
            # (`deadline.check_cancelled` в `_ask_text` и перед повтором в
            # `_post`). Запрос, уже ушедший в vLLM, прервать нечем: он
            # дожидается ответа или своего таймаута, и на этом лист кончается.
            abort.set()
            raise
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _per_page_sheets(metadata: Dict[str, Any]) -> Optional[List[int]]:
        """
        Страницы для чтения листа целиком по каждой странице
        (DRAWING_SHEETS_PER_PAGE): растровый источник и страницы, где
        детектор видит чертёж или рамку формата (`raster_sheet_pages` из
        классификации). `None` — флаг выключен или таких страниц нет.
        """
        if not settings.DRAWING_SHEETS_PER_PAGE:
            return None
        classification = metadata.get("classification") or {}
        if classification.get("source") != SOURCE_RASTER:
            return None
        pages = (classification.get("signals") or {}).get("raster_sheet_pages") or []
        found = sorted({int(page) for page in pages if int(page) >= 1})
        return found or None

    def _sheet_full_read(self, metadata: Dict[str, Any], per_page: Optional[List[int]]) -> bool:
        """
        Читается ли лист со всем текстом: прежнее решение, а при чтении по
        страницам — ещё флаг полного чтения своего типа файла (жанр
        документа там не решает).
        """
        full_read = self._full_read_image(metadata) or self._full_read_pdf(metadata)
        return full_read or (per_page is not None and self._per_page_full_read(metadata))

    @staticmethod
    def _sheet_page_list(metadata: Dict[str, Any],
                         per_page: Optional[List[int]]) -> Tuple[List[Any], int]:
        """
        (страницы листов, потолок числа листов): чертёжные страницы из
        классификации и DRAWING_MAX_SHEETS, а при чтении по страницам —
        `raster_sheet_pages` и DRAWING_SHEETS_PER_PAGE_MAX. Остальное
        уходит в DRAWING_SHEETS_SKIPPED.
        """
        if per_page is not None:
            return list(per_page), max(0, int(settings.DRAWING_SHEETS_PER_PAGE_MAX))
        signals = (metadata.get("classification") or {}).get("signals") or {}
        pages = list(signals.get("raster_drawing_pages") or signals.get("drawing_pages") or [1])
        return pages, settings.DRAWING_MAX_SHEETS

    @staticmethod
    def _per_page_full_read(metadata: Dict[str, Any]) -> bool:
        """Лист по странице читается со всем текстом — по флагу полного чтения своего типа."""
        file_type = str(metadata.get("file_type") or "").lower().lstrip(".")
        if file_type == "pdf":
            return bool(settings.DRAWING_PDF_FULL_READ)
        return filetypes.is_image(file_type) and bool(settings.DRAWING_IMAGE_FULL_READ)

    def _pages_read_whole(self, metadata: Dict[str, Any]) -> frozenset:
        """
        Номера страниц, которые ветвь «лист целиком» прочитает сама.

        Повторяет выбор страниц из `_sheet_drawings` для случая полного
        чтения: тот же список чертёжных страниц из классификации и тот же
        потолок `DRAWING_MAX_SHEETS`. Пустое множество — когда флаг
        выключен или полного чтения не будет, и тогда вырезки читаются как
        раньше.
        """
        if not settings.DRAWING_SKIP_SMALL_CROPS:
            return frozenset()
        per_page = self._per_page_sheets(metadata)
        if not self._sheet_full_read(metadata, per_page):
            return frozenset()
        if not str(metadata.get("source_path") or ""):
            return frozenset()      # без источника лист целиком не открыть
        pages, limit = self._sheet_page_list(metadata, per_page)
        return frozenset(int(page) for page in pages[:limit])

    @staticmethod
    def _crop_covered_by_whole_page(fragment: Fragment, whole_pages: frozenset) -> bool:
        """
        Мелкая ли это вырезка со страницы, которая читается целиком.

        Доля площади берётся из bbox фрагмента в долях листа; без bbox или
        с bbox не в долях размер неизвестен, и вырезка читается как раньше.
        """
        if not whole_pages or fragment.position is None:
            return False
        if int(fragment.position.page) not in whole_pages:
            return False
        share = _page_area_share(fragment)
        return share is not None and share < settings.DRAWING_SKIP_SMALL_CROP_AREA

    def _full_read_image(self, metadata: Dict[str, Any]) -> bool:
        """
        Лист-картинка читается целиком со всем текстом
        (DRAWING_IMAGE_FULL_READ): по классификации это растровый чертёж,
        либо лестница назвала лист текстом, но растровый детектор видит на
        нём рамку формата (лист со штампом, где MinerU нашёл только
        таблицу: таблица и примечания дают много строк, и детектор зовёт
        такой лист страницей текста, но рамка у него есть).
        """
        if not settings.DRAWING_IMAGE_FULL_READ:
            return False
        if not filetypes.is_image(str(metadata.get("file_type") or "")):
            return False
        if self._source_is_raster_drawing(metadata):
            return True
        data = self._read(str(metadata.get("source_path") or ""))
        if not data:
            return False
        verdict = raster_drawing.analyse(data)
        return verdict.is_drawing or bool(verdict.signals.get("frame"))

    def _full_read_pdf(self, metadata: Dict[str, Any]) -> bool:
        """
        Скан чертежа в PDF читается целиком со всем текстом листа
        (DRAWING_PDF_FULL_READ): вырезки видов, которые нарезал MinerU, не
        несут ни штампа, ни технических требований, ни размеров вне вырезок.
        """
        if not settings.DRAWING_PDF_FULL_READ:
            return False
        if str(metadata.get("file_type") or "").lower().lstrip(".") != "pdf":
            return False
        return self._source_is_raster_drawing(metadata)

    def _source_is_raster_drawing(self, metadata: Dict[str, Any]) -> bool:
        """Растровый чертёж по классификации лестницы, иначе — по самому файлу."""
        classification = metadata.get("classification") or {}
        genre = classification.get("genre")
        if genre:
            return genre == GENRE_DRAWING and classification.get("source") == SOURCE_RASTER

        if not filetypes.is_image(str(metadata.get("file_type") or "")):
            return False
        data = self._read(str(metadata.get("source_path") or ""))
        if not data:
            return False
        return raster_drawing.analyse(data).is_drawing

    def _transcribe(self, image, payload, missing_regions, started) -> Optional[List[str]]:
        """
        Весь текст листа. С DRAWING_TRANSCRIBE_TILES плотный лист, текст
        которого не помещается в один ответ, дочитывается частями; часть,
        которую прочитать не удалось, — непрочитанная область листа, и лист
        не считается переписанным целиком (core/drawing_quality.py).
        """
        if not settings.DRAWING_TRANSCRIBE_TILES:
            return self._fidelity(self.qwen.transcribe(image))
        budget = settings.DRAWING_TIME_BUDGET
        transcript = self.qwen.transcribe_sheet(image, until=started + budget if budget else None)
        if transcript is None:
            return None
        if transcript.tiles:
            payload["transcript_tiles"] = transcript.tiles
        if not transcript.complete:
            payload["transcript_complete"] = False
            missing_regions.extend(
                {"kind": "transcript_tile", "bbox": box, "reason": reason}
                for box, reason in transcript.failed
            )
        return self._fidelity(transcript.lines)

    def _read_regions(self, image, sheet, budget_started) -> Optional[Dict[str, Any]]:
        """
        Проход по областям надписей (DRAWING_REGION_CROPS): детектор строк
        находит надписи, модель читает каждую вырезку. Сбой прохода лист не
        теряет: `None`, и лист остаётся со строками «весь текст листа».
        """
        if self._out_of_time(budget_started):
            return None
        pass_started = time.monotonic()
        try:
            boxes = text_regions.regions(image)
            if not boxes:
                return None
            budget = settings.DRAWING_TIME_BUDGET
            # Запас на штамп и таблицы листа, как у дочитывания листа частями.
            until = budget_started + budget - settings.DRAWING_SHEET_TILE_RESERVE if budget else None
            parts, unread = self.qwen.read_regions(image, boxes, until=until)
        except (SoftTimeLimitExceeded, deadline.Cancelled):
            raise
        except Exception as exc:  # noqa: BLE001 — дополнительный проход не должен терять лист
            logger.error("Проход по областям надписей упал, лист остаётся без него: %s", exc)
            return None
        parts = [self._fidelity(part) or [] for part in parts]
        self._log_pass(
            sheet, "области надписей", pass_started,
            "областей %d, не прочитано %d" % (len(boxes), unread),
        )
        return {"parts": parts, "regions": len(boxes), "unread": unread}

    @staticmethod
    def _merge_regions(lines, crops, payload) -> Optional[List[str]]:
        """
        Строки областей сливаются со строками листа без повторов. Непрочитанные
        области лист неполным не делают: проход дополнительный, их число
        только пишется в `region_crops.unread`.
        """
        if not crops:
            return lines
        merged = qwen_client.merge_lines([lines or []] + crops["parts"])
        added = len(merged) - len(lines or [])
        payload["region_crops"] = {
            "regions": crops["regions"], "unread": crops["unread"], "added_lines": added,
        }
        return merged or lines

    @staticmethod
    def _fidelity(lines: Optional[List[str]]) -> Optional[List[str]]:
        """Строки транскрипции с восстановленными числами и знаками."""
        if lines is None or not settings.DRAWING_DIMENSION_FIDELITY:
            return lines
        return dimension_fidelity.repair_lines(lines)

    def _out_of_time(self, started: float) -> bool:
        budget = settings.DRAWING_TIME_BUDGET
        return bool(budget) and (gpu_gate.budget_now() - started) > budget

    # ------------------------------------------------------------ чтение
    def _read_title_block(
        self,
        layout: drawing_vision.SheetLayout,
        region: drawing_vision.Region,
        fields: List[Dict[str, Any]],
        payload: Dict[str, Any],
        native: Optional[native_tiles.NativeSheet] = None,
    ) -> bool:
        """
        Штамп: графы превращаются в поля, таблица целиком — в payload. С
        DRAWING_NATIVE_TILES — всегда отдельным проходом по графам ГОСТ
        («Графа: значение»), вырезка — из листа в родном разрешении.
        """
        if settings.DRAWING_TITLE_BLOCK_PASS or settings.DRAWING_NATIVE_TILES:
            return self._read_title_block_fields(layout, region, fields, payload, native=native)
        cap = int(settings.DRAWING_STAMP_MAX_SIDE or 0)
        if cap > 0:
            # Свой потолок стороны вырезки штампа (N-15) — и при вырезке, и
            # при отправке модели, иначе увеличение съест второй потолок.
            piece = drawing_vision.crop(layout.image, region.bbox, max_side=cap)
            block = self.qwen.read_title_block(piece, max_side=cap)
        else:
            piece = drawing_vision.crop(layout.image, region.bbox)
            block = self.qwen.read_title_block(piece)
        if block is None:
            logger.warning("Штамп не прочитан")
            return False
        if settings.DRAWING_ASK_SALVAGE:
            if block.get("cut") is True:
                payload["title_block_cut"] = True
            if not block.get("fields") and not block.get("rows"):
                # Ни одной графы: штамп не прочитан, а не прочитан пустым (N-13).
                logger.warning("Штамп прочитан пустым")
                return False

        payload["title_block"] = block.get("fields", {})
        if block.get("rows"):
            payload["tables"].append({
                "kind": drawing_vision.KIND_TITLE_BLOCK,
                "bbox": region.bbox,
                "rows": block["rows"],
            })

        for name, value in (block.get("fields") or {}).items():
            text = drawing_text.normalize(str(value))
            if settings.DRAWING_DIMENSION_FIDELITY and "масштаб" in str(name).lower():
                # «7:1» в графе «Масштаб» — это «1:1»: курсивная «1» похожа
                # на «7», а ряд масштабов по ГОСТ 2.302 узкий.
                text = dimension_fidelity.repair_scale(text)
            readable, _ = drawing_text.looks_like_text(text)
            if not readable:
                continue
            category = "material" if _is_material(name, text) else "title_block"
            fields.append(_field(
                category=category,
                text=text,
                bbox=region.bbox,
                confidence=_FROM_REGION,
                label=str(name),
            ))
        return True

    def _read_title_block_fields(
        self,
        layout: drawing_vision.SheetLayout,
        region: drawing_vision.Region,
        fields: List[Dict[str, Any]],
        payload: Dict[str, Any],
        native: Optional[native_tiles.NativeSheet] = None,
    ) -> bool:
        """
        Отдельный проход по штампу (DRAWING_TITLE_BLOCK_PASS).
        С `native` (DRAWING_NATIVE_TILES) штамп и боковая колонка вырезаются
        из листа в родном разрешении (`NativeSheet.crop`), а не увеличиваются
        из рабочего растра.

        Два отличия от обычного чтения области. Вырезка штампа идёт в
        модель в своём, высоком разрешении: на ужатой вырезке путаются
        фамилии и код документа. И колонка дополнительных граф у левого
        поля читается отдельным запросом — в вырезку штампа она не входит
        никогда, а «Инв. № подл.» и «Перв. примен.» лежат именно там.
        """
        bbox = drawing_vision.title_block_crop(layout, region)
        payload["title_block_bbox"] = bbox
        if native is not None:
            piece = native.crop(bbox, settings.QWEN_TITLE_BLOCK_UPSCALE, settings.QWEN_TITLE_BLOCK_MAX_SIDE)
        else:
            piece = drawing_vision.crop(
                layout.image, bbox,
                upscale=settings.QWEN_TITLE_BLOCK_UPSCALE,
                max_side=settings.QWEN_TITLE_BLOCK_MAX_SIDE,
            )
        parsed = self.qwen.read_title_block_fields(piece)
        if settings.DRAWING_ASK_SALVAGE and (parsed or {}).get("cut") is True:
            payload["title_block_cut"] = True
        side = self._read_side_column(layout, payload, native=native)
        if parsed is None and side is None:
            logger.warning("Штамп не прочитан")
            return False
        parsed = _merge_blocks(parsed, side, margin_first=settings.DRAWING_MARGIN_COLUMNS)
        # Графы поля подшивки, прочитанные с боковой колонки, стоят в ней, а
        # не в области штампа (DRAWING_MARGIN_COLUMNS). Клетку каждой графы
        # потом уточняет проход граф подшивки, если он идёт на этом листе.
        side_box = None
        if settings.DRAWING_MARGIN_COLUMNS and side is not None:
            side_box = (payload.get("side_column") or {}).get("bbox")
        if settings.DRAWING_DIMENSION_FIDELITY:
            # «7:1» в графе «Масштаб» — это «1:1»: курсивная «1» похожа на
            # «7», а ряд масштабов по ГОСТ 2.302 узкий. Правка делается до
            # payload, чтобы в structured_payload и в полях стояло одно и
            # то же значение, а запись MinerU с тем же «7:1» не оказалась
            # повтором исправленного прочтения.
            _repair_scale_graph(parsed)

        payload["title_block"] = dict(parsed.get("fields") or {})
        handwritten = dict(parsed.get("handwritten") or {})
        if handwritten:
            payload["title_block_handwritten"] = handwritten
        if parsed.get("rows"):
            payload["tables"].append({
                "kind": drawing_vision.KIND_TITLE_BLOCK,
                "bbox": region.bbox,
                "rows": parsed["rows"],
            })

        for name, value, by_hand in title_block.entries(parsed):
            text = drawing_text.normalize(value)
            readable, _ = drawing_text.looks_like_text(text)
            if not readable:
                continue
            if side_box and name in _MARGIN_LABELS and _is_graph_caption(text):
                # «Подп. и дата: Копировал» — подпись соседней графы, а не значение.
                continue
            category = "material" if _is_material(name, text) else "title_block"
            fields.append(_field(
                category=category,
                text=title_block.mark(text, by_hand),
                bbox=side_box if side_box and name in _MARGIN_LABELS else region.bbox,
                # Рукописное прочитано с той же вырезки, но проверить его
                # правилами нечем: уверенность ниже печатной графы.
                confidence=_HANDWRITTEN if by_hand else _FROM_REGION,
                label=name,
            ))
        return True

    def _read_side_column(
        self, layout: drawing_vision.SheetLayout, payload: Dict[str, Any],
        native: Optional[native_tiles.NativeSheet] = None,
    ) -> Optional[Dict[str, Any]]:
        """Колонка дополнительных граф у левого поля, повёрнутая под чтение."""
        if not settings.DRAWING_SIDE_COLUMN_READ:
            return None
        bbox = drawing_vision.side_column(layout)
        if bbox is None:
            return None
        if native is not None:
            strip = native.crop(bbox, settings.QWEN_TITLE_BLOCK_UPSCALE, settings.QWEN_TITLE_BLOCK_MAX_SIDE,
                                padding=0.0)
        else:
            strip = drawing_vision.crop(
                layout.image, bbox, upscale=settings.QWEN_TITLE_BLOCK_UPSCALE,
                padding=0.0, max_side=settings.QWEN_TITLE_BLOCK_MAX_SIDE,
            )
        piece = drawing_vision.upright(strip)
        parsed = self.qwen.read_side_column(piece)
        payload["side_column"] = {"bbox": bbox, "read": parsed is not None}
        return parsed

    def _gate_table_regions(
        self, regions: List[drawing_vision.Region], page: int, sheet: Any, whole_page: bool,
    ) -> List[drawing_vision.Region]:
        """
        Таблицы листа, проход по которым не нужен (DRAWING_TABLE_PASS_GATE):
        MinerU страницу разобрал, а таблицы со строками в этой области нет.
        Без слоя распознавания страницы (картинка без MinerU, сбой разбора)
        и на вырезках не пропускается ничего: сравнивать не с чем.
        """
        if not settings.DRAWING_TABLE_PASS_GATE or not whole_page:
            return []
        if self._layer_lines.get(int(page), 0) <= 0:
            return []
        least = settings.DRAWING_TABLE_PASS_GATE_OVERLAP
        tables = [bbox for bbox, rows in self._mineru_tables.get(int(page), []) if rows > 0]
        gated = [
            region for region in regions
            if region.kind == drawing_vision.KIND_TABLE
            and not any(_overlap_share(region.bbox, bbox) >= least for bbox in tables)
        ]
        for region in gated:
            logger.info(
                "Qwen-VL таблица: стр. %s, область %.4f листа, у MinerU таблицы нет — проход пропущен",
                sheet, region.area,
            )
        return gated

    def _mineru_rows(self, region: drawing_vision.Region, page: int) -> int:
        """Строк у таблицы MinerU, которая накрывает область не меньше чем наполовину."""
        best_rows, best_share = 0, 0.0
        for bbox, rows in self._mineru_tables.get(int(page), []):
            share = _overlap_share(region.bbox, bbox)
            if share > best_share:
                best_rows, best_share = rows, share
        return best_rows if best_share >= 0.5 else 0

    def _read_table(
        self, piece, region: drawing_vision.Region, payload: Dict[str, Any], page: int = 1,
    ) -> bool:
        """
        Таблица со листа (спецификация, ведомость) уходит в payload целиком.
        Полей вида «строка спецификации» в контракте нет, и раскладывать её
        по `note` значило бы засорять индекс мусором.
        """
        expected = self._mineru_rows(region, page) if settings.DRAWING_SHEET_GUARDED else 0
        table = self.qwen.read_table(piece, expect_rows=expected) if expected else self.qwen.read_table(piece)
        if table is None or not table.get("rows"):
            return False
        payload["tables"].append({
            "kind": drawing_vision.KIND_TABLE,
            "bbox": region.bbox,
            "title": table.get("title", ""),
            "headers": table.get("headers", []),
            "rows": table["rows"],
            # Ответ оборван, строки спасены не все (DRAWING_ASK_SALVAGE).
            **({"cut": True} if table.get("cut") is True else {}),
        })
        return True

    def _fields_from_annotations(
        self, annotations: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Надписи, прочитанные моделью на листе целиком -> поля контракта."""
        fields: List[Dict[str, Any]] = []
        for annotation in annotations:
            # Надпись строкой, а не объектом: модель иногда отдаёт голый
            # текст. Без проверки весь лист терялся на AttributeError,
            # который в `enrich_fragments` глотался молча.
            if not isinstance(annotation, dict):
                annotation = {"value": annotation}
            text = drawing_text.normalize(str(annotation.get("value") or ""))
            readable, reason = drawing_text.looks_like_text(text)
            if not readable:
                logger.debug("Надпись отброшена (%s): %r", reason, text)
                continue

            claimed = str(annotation.get("category") or "").strip().lower()
            by_rules, _ = vector_drawing.classify(text)
            category, confidence = _reconcile(claimed, by_rules, text)
            field = _field(
                category=category,
                text=text,
                bbox=_bbox(annotation.get("bbox")),
                confidence=confidence,
            )
            if (settings.DRAWING_CONSENSUS_READS > 1
                    and annotation.get("agreement") in ("agree", "single", "conflict")):
                # Согласие чтений листа (DRAWING_CONSENSUS_READS): по нему
                # дочитывание выбирает спорные поля.
                field["agreement"] = annotation["agreement"]
            fields.append(field)
        return fields

    def _corner_roughness(
        self, layout, fields: List[Dict[str, Any]], payload: Dict[str, Any], started: float,
    ) -> List[Dict[str, Any]]:
        """
        Знак общей шероховатости из правого верхнего угла рамки
        (DRAWING_CORNER_ROUGHNESS): одна вырезка — один короткий вызов.
        Лист уже выправлен и повёрнут штампом в правый нижний угол
        (`layout.turn`), и рамка `layout.frame` найдена заново на повёрнутом
        листе (`drawing_vision.analyse`), поэтому угол берётся у
        `layout.image` как есть. Вызов не начинается, если бюджета листа или
        срока задачи на него не хватает; место на видеокарте он берёт, как
        все вызовы (`QwenClient._post_attempts`), а таймаут чтения не
        повторяет (`QwenClient._ask_short`): резерв бюджета — один VLM_TIMEOUT.
        """
        budget = settings.DRAWING_TIME_BUDGET
        if budget and gpu_gate.budget_now() + settings.VLM_TIMEOUT > started + budget:
            payload["corner_roughness"] = "no_time"
            return []
        left = deadline.remaining()
        if left is not None and left < settings.VLM_TIMEOUT:
            payload["corner_roughness"] = "no_time"
            return []
        box = sense_rules.corner_box(layout.frame)
        try:
            piece = drawing_vision.crop(layout.image, box, padding=0.0,
                                        max_side=settings.DRAWING_REREAD_MAX_SIDE)
            value = sense_rules.corner_roughness(self.qwen.read_corner_roughness(piece))
        except (SoftTimeLimitExceeded, deadline.Cancelled):
            raise
        except Exception as exc:  # noqa: BLE001 — угол не роняет лист
            logger.error("Знак шероховатости в углу листа не прочитан: %s", exc)
            return []
        if value is None or sense_rules.roughness_known(value, fields):
            payload["corner_roughness"] = "none" if value is None else "known"
            return []
        payload["corner_roughness"] = "added"
        # Значение голое, как у прочих полей шероховатости: подпись поля —
        # его категория, а сверка и описание листа сравнивают значение.
        logger.info("%s в углу листа: %s", sense_rules.CORNER_LABEL, value)
        return [_field("roughness", value, sense_rules.corner_sign_box(box), 0.7)]

    def _margin_columns(
        self, layout, fields: List[Dict[str, Any]], payload: Dict[str, Any], started: float,
    ) -> None:
        """
        Графы поля подшивки и графа 26 (DRAWING_MARGIN_COLUMNS): две вырезки
        по геометрии ГОСТ от внутренней рамки, одна картинка, один вызов.
        Вызов не начинается, если бюджета листа или срока задачи на него не
        хватает. Итог — `structured_payload.margin_columns`.
        """
        from core.providers import margin_columns

        geometry = margin_columns.geometry(layout)
        if geometry is None:
            payload["margin_columns"] = {"status": "no_frame"}
            return
        budget = settings.DRAWING_TIME_BUDGET
        left = deadline.remaining()
        if ((budget and gpu_gate.budget_now() + settings.VLM_TIMEOUT > started + budget)
                or (left is not None and left < settings.VLM_TIMEOUT)):
            payload["margin_columns"] = {"status": "no_time"}
            return
        try:
            strip = drawing_vision.crop(layout.image, geometry["strip"],
                                        upscale=settings.QWEN_TITLE_BLOCK_UPSCALE, padding=0.0,
                                        max_side=settings.QWEN_TITLE_BLOCK_MAX_SIDE)
            box = drawing_vision.crop(layout.image, geometry["top_box"],
                                      upscale=settings.QWEN_TITLE_BLOCK_UPSCALE, padding=0.0,
                                      max_side=settings.QWEN_TITLE_BLOCK_MAX_SIDE)
            parsed = margin_columns.parse(
                self.qwen.read_margin_columns(margin_columns.compose(strip, box)))
        except (SoftTimeLimitExceeded, deadline.Cancelled):
            raise
        except Exception as exc:  # noqa: BLE001 — графы подшивки не роняют лист
            logger.error("Графы поля подшивки не прочитаны: %s", exc)
            payload["margin_columns"] = {"status": "error"}
            return
        reads = []
        for key, (value, by_hand) in parsed["columns"].items():
            text = drawing_text.normalize(value)
            reads.append(_field(
                category="title_block", text=title_block.mark(text, by_hand),
                bbox=geometry["cells"][key],
                confidence=_HANDWRITTEN if by_hand else _FROM_REGION,
                label=margin_columns.label(key),
            ))
        stats: Dict[str, Any] = margin_columns.merge(fields, reads, geometry["strip"])
        stats["designation"] = margin_columns.check_designation(fields, parsed["designation"])
        stats["status"] = "read"
        payload["margin_columns"] = stats
        logger.info("Графы поля подшивки: %s", stats)

    def _reread_disputed(
        self, image, fields: List[Dict[str, Any]], payload: Dict[str, Any], started: float,
    ) -> List[Dict[str, Any]]:
        """Спорные поля листа — вырезками в родном разрешении (DRAWING_DISPUTED_REREAD)."""
        budget = settings.DRAWING_TIME_BUDGET
        try:
            fields, stats = disputed_reread.apply(
                self.qwen, image, fields, until=started + budget if budget else None,
            )
        except (SoftTimeLimitExceeded, deadline.Cancelled):
            raise
        except Exception as exc:  # noqa: BLE001 — дочитывание не роняет лист
            logger.error("Дочитывание спорных надписей не удалось: %s", exc)
            return fields
        if stats["crops"]:
            payload["disputed_reread"] = stats
        return fields

    def _reread_reconciled(self, fragments: List[Fragment]) -> None:
        """
        Дочитывание спорных полей после сведения D3: спорные — по его согласию
        («conflict», «single»), прочтение вырезки — ещё одно его прочтение.
        Каждое поле дочитывается один раз: в проходе листа вырезки только
        сохранены, а повтор поля листа, оставленный D3 во фрагменте вырезки
        вида (те же прочтения), получает итог поля листа без второго вызова.
        """
        done: Dict[Any, Dict[str, Any]] = {}
        drawings = [f for f in fragments if f.type == "drawing" and f.content.structured_drawing_fields]
        # Сначала листы целиком: их поля — те, чьи повторы есть у вырезок.
        drawings.sort(key=lambda f: not reading_reconcile._is_whole_sheet(f))
        for fragment in drawings:
            page = fragment.position.page if fragment.position else 1
            sheet = self._reread_crops.get((fragment.content.image_ref, page))
            if not sheet or not sheet["boxes"]:
                continue
            left = deadline.remaining()
            if left is not None and left < settings.VLM_TIMEOUT:
                logger.warning("Дочитывание спорных надписей пропущено: до срока задачи %.0f с", left)
                return
            fields = [f.model_dump() for f in fragment.content.structured_drawing_fields]
            keys = [(page, _readings_key(f)) for f in fields]
            allowed = set(sheet["boxes"])
            for n, key in enumerate(keys):
                if key[1] and key in done:
                    fields[n] = {**done[key], "bbox": fields[n]["bbox"], "category": fields[n]["category"],
                                 "link": fields[n].get("link")}
                    allowed.discard(disputed_reread._key(fields[n]["bbox"]))

            def render(sheet=sheet):
                # Тот же выправленный лист, что видел проход листа.
                image = self._open(sheet["image_ref"], sheet["page"])
                return None if image is None else drawing_vision.reproduce(image, sheet["angle"], sheet["turn"])

            # Остаток бюджета листа (DRAWING_TIME_BUDGET): на свои часы, без
            # ожидания мест на видеокарте; проверяется перед открытием листа
            # и перед каждой картинкой вырезок.
            with gpu_gate.budget_clock():
                until = None if sheet["left"] is None else gpu_gate.budget_now() + sheet["left"]
                try:
                    fields, stats = disputed_reread.apply(
                        self.qwen, render, fields, until=until, allowed=allowed,
                        reconcile=lambda item, text: reading_reconcile.witness(item, text, disputed_reread.decide),
                    )
                except (SoftTimeLimitExceeded, deadline.Cancelled):
                    raise
                except Exception as exc:  # noqa: BLE001 — дочитывание не роняет документ
                    logger.error("Дочитывание спорных надписей не удалось: %s", exc)
                    continue
            # Поля D3 дочитывание не снимает (группы — только у несведённых
            # полей), поэтому номера до и после совпадают.
            if len(fields) == len(keys):
                for key, item in zip(keys, fields):
                    if key[1] and key not in done:
                        done[key] = item
            fragment.content.structured_drawing_fields = [DrawingField(**f) for f in fields]
            if stats["crops"]:
                payload = dict(fragment.content.structured_payload or {})
                payload["disputed_reread"] = stats
                fragment.content.structured_payload = payload

    def _what_drawn_pass(self, fragments: List[Fragment]) -> None:
        """
        «Что изображено» (DRAWING_WHAT_DRAWN): один вызов на лист целиком
        детали или сборки. Вызов не начинается, если остатка бюджета листа
        или срока задачи на него не хватает; таймаут чтения не повторяется
        (`QwenClient.read_what_drawn`). Итог — `structured_payload.what_drawn`;
        отказ модели, пустой или непроверенный ответ ключа не дают.
        """
        from core.providers import what_drawn

        done = set()
        pass_started = time.monotonic()
        for fragment in fragments:
            if fragment.type != "drawing" or not fragment.content.structured_drawing_fields:
                continue
            page = fragment.position.page if fragment.position else 1
            key = (fragment.content.image_ref, page)
            sheet = self._what_drawn_sheets.get(key)
            if sheet is None or key in done:
                continue
            if len(done) >= WHAT_DRAWN_SHEETS_MAX:
                logger.info("«Что изображено»: прочитано %d листов документа, остальные пропущены", len(done))
                return
            done.add(key)
            # Поля из текста листа (DRAWING_FIELDS_FROM_TEXT) места не знают:
            # в запрос «что изображено» идут только надписи, прочитанные на месте.
            fields = [f.model_dump() for f in fragment.content.structured_drawing_fields
                      if f.provenance != TEXT_PROVENANCE]
            prompt, dims = what_drawn.build_prompt(fields)
            if not dims:
                continue
            left = deadline.remaining()
            if left is not None and left < settings.VLM_TIMEOUT:
                logger.info("«Что изображено» пропущено: до срока задачи %.0f с", left)
                return
            if left is None and time.monotonic() - pass_started + settings.VLM_TIMEOUT > 2 * settings.VLM_TIMEOUT:
                # Без срока задачи весь проход — не дольше двух VLM_TIMEOUT.
                logger.info("«Что изображено»: время прохода вышло, остальные листы пропущены")
                return
            started = time.monotonic()
            # Остаток бюджета листа — на свои часы, без ожидания мест на
            # видеокарте, как у дочитывания D4.
            with gpu_gate.budget_clock():
                if sheet["until"] is not None and sheet["until"] - gpu_gate.budget_now() < settings.VLM_TIMEOUT:
                    logger.info("«Что изображено» пропущено для %s: бюджет листа исчерпан", key[0])
                    continue
                try:
                    image = self._open(sheet["image_ref"], sheet["page"])
                    if image is None:
                        continue
                    image = drawing_vision.reproduce(image, sheet["angle"], sheet["turn"])
                    result = what_drawn.parse(self.qwen.read_what_drawn(image, prompt), dims,
                                              what_drawn.sheet_numbers(fields))
                except (SoftTimeLimitExceeded, deadline.Cancelled):
                    raise
                except Exception as exc:  # noqa: BLE001 — описание листа не роняет документ
                    logger.error("«Что изображено» не прочитано: %s", exc)
                    continue
            if result is None:
                continue
            payload = dict(fragment.content.structured_payload or {})
            payload["what_drawn"] = result
            fragment.content.structured_payload = payload
            logger.info("«Что изображено» листа %s: видов %d, величин со смыслом %d из %d за %.1f с",
                        key[0], len(result["views"]), len(result["dimensions"]), len(dims),
                        time.monotonic() - started)

    # ------------------------------------------------------------ хранилище
    def _native_sheet(
        self, image_ref: str, page: int, image, layout: drawing_vision.SheetLayout,
    ) -> Optional[native_tiles.NativeSheet]:
        """
        Лист в родном разрешении (DRAWING_NATIVE_TILES), без флага — None.
        PDF отрисовывается заново (лениво, при первой вырезке или плитке) и
        выправляется теми же наклоном и поворотом, что и рабочий растр
        (`drawing_vision.reproduce`); растр — как есть. dpi растра — из его
        сведений, без них — рабочее DRAWING_RENDER_DPI.
        """
        if not settings.DRAWING_NATIVE_TILES or image is None or layout.image is None:
            return None
        rendered = (getattr(image, "info", None) or {}).get("render_dpi")
        if not rendered:
            dpi = native_tiles.raster_dpi(image) or float(settings.DRAWING_RENDER_DPI)
            return native_tiles.NativeSheet(layout.image, dpi)

        def render(dpi: float):
            data = self._read(image_ref)
            cached = ({"documents": self._pdf_cache, "key": image_ref}
                      if self._pdf_cache is not None else {})
            raw = _render_pdf_page(data, page, dpi=dpi, **cached) if data[:5] == b"%PDF-" else None
            return None if raw is None else drawing_vision.reproduce(raw, layout.angle, layout.turn)

        return native_tiles.NativeSheet(layout.image, float(rendered), render)

    def _open(self, image_ref: str, page: int = 1):
        data = self._read(image_ref)
        if not data:
            return None
        if data[:5] == b"%PDF-":
            # Скан чертежа в PDF: лист рендерится в растр, иначе модель
            # получала бы «картинку», которая не открывается.
            if self._pdf_cache is not None:
                return _render_pdf_page(data, page, documents=self._pdf_cache, key=image_ref)
            return _render_pdf_page(data, page)
        if settings.RASTER_ALL_FRAMES:
            # Кадр многокадрового TIFF — страница листа (N-17).
            image = raster_drawing.open_image(data, frame=max(0, int(page or 1) - 1))
        else:
            image = raster_drawing.open_image(data)
        if image is None:
            logger.error("Чертёж %s не открылся как растр", image_ref)
        return image

    def _read(self, uri: str) -> bytes:
        cache = self._source_cache
        if cache is not None and (not uri or uri != self._source_uri):
            cache = None
        if cache is not None:
            with _SOURCE_CACHE_LOCK:
                cached = cache.get(uri)
            if cached is not None:
                return cached
        try:
            data = self.storage.read_bytes(uri)
        except Exception as exc:  # noqa: BLE001
            logger.error("Не удалось прочитать %s: %s", uri, exc)
            return b""
        if cache is not None and data:
            with _SOURCE_CACHE_LOCK:
                if not cache.get(_CACHE_CLOSED):
                    cache.setdefault(uri, data)
        return data

    def _drop_source_cache(self) -> None:
        """Конец документа: байты отпускаются, открытые PDF закрываются (N-18)."""
        sources, documents = self._source_cache, self._pdf_cache
        self._source_cache = None
        self._pdf_cache = None
        self._source_uri = ""
        if sources is not None:
            with _SOURCE_CACHE_LOCK:
                # Поток листа или вырезки, доживший до конца документа,
                # держит ссылку на словарь: пометка не даёт ему снова его
                # наполнить.
                sources.clear()
                sources[_CACHE_CLOSED] = True
        if documents is not None:
            with _PDF_RENDER_LOCK:
                for name, document in list(documents.items()):
                    try:
                        document.close()
                    except Exception:  # noqa: BLE001
                        pass
                documents.clear()
                documents[_CACHE_CLOSED] = True


# ===========================================================================
# Поля
# ===========================================================================

# «Что изображено» (DRAWING_WHAT_DRAWN): не больше стольких листов на документ.
WHAT_DRAWN_SHEETS_MAX = 6


def _finished(future) -> Any:
    """Ответ законченного листа; незаконченный или упавший — `_NO_TIME`."""
    if not future.done() or future.cancelled() or future.exception() is not None:
        return _NO_TIME
    return future.result()


def _is_text_document(fragments: List[Fragment], metadata: Dict[str, Any]) -> bool:
    """
    Текстовый документ (договор, ТЗ, ТУ, письмо, протокол), а не чертёж:
    лестница не назвала его чертежом, и текста в нём в среднем не меньше
    `_TEXT_DOC_MIN_CHARS_PER_PAGE` символов на страницу.
    """
    if (metadata.get("classification") or {}).get("genre") == GENRE_DRAWING:
        return False
    chars, pages = 0, set()
    for fragment in fragments:
        if fragment.position is not None:
            pages.add(fragment.position.page)
        if fragment.type in ("text", "table"):
            chars += _visible_chars(fragment.content.text or "")
            table = fragment.content.table_data
            if table is not None:
                # У табличного фрагмента текста нет — всё в ячейках.
                cells = list(table.headers) + [cell for row in table.rows for cell in row]
                chars += sum(_visible_chars(str(cell)) for cell in cells if cell is not None)
    return bool(pages) and chars / len(pages) >= _TEXT_DOC_MIN_CHARS_PER_PAGE


def _tables_by_page(fragments: List[Fragment]) -> Dict[int, List[Tuple[List[float], int]]]:
    """Таблицы MinerU документа по страницам: рамка в долях листа и число строк."""
    tables: Dict[int, List[Tuple[List[float], int]]] = {}
    for fragment in fragments:
        data = fragment.content.table_data if fragment.content is not None else None
        if fragment.type != "table" or data is None or fragment.position is None:
            continue
        bbox = list(fragment.position.bbox or [])
        if len(bbox) != 4 or max(bbox) > 1.5:
            continue          # рамка не в долях листа: сравнить не с чем
        tables.setdefault(int(fragment.position.page), []).append((bbox, len(data.rows or [])))
    return tables


def _ladder_chars_by_page(fragments: List[Fragment]) -> Dict[int, int]:
    """
    Символы текста лестницы по страницам (без пробелов): текст и ячейки
    таблиц всех нечертёжных фрагментов. Мерило плохого скана для
    DRAWING_PHASE1_TRANSCRIBE.
    """
    chars: Dict[int, int] = {}
    for fragment in fragments:
        if fragment.type == "drawing" or fragment.position is None:
            continue
        content = fragment.content
        parts = [content.text or ""]
        parts += [str(cell) for row in getattr(content.table_data, "rows", None) or [] for cell in row]
        page = int(fragment.position.page)
        chars[page] = chars.get(page, 0) + sum(len("".join(part.split())) for part in parts)
    return chars


def _layer_lines_by_page(fragments: List[Fragment]) -> Dict[int, int]:
    """Непустых строк текста распознавания (текстовые фрагменты) по страницам."""
    lines: Dict[int, int] = {}
    for fragment in fragments:
        if fragment.type != "text" or fragment.position is None or not fragment.content.text:
            continue
        page = int(fragment.position.page)
        lines[page] = lines.get(page, 0) + sum(
            1 for line in fragment.content.text.splitlines() if line.strip()
        )
    return lines


def _keep_native_tiles(before, after):
    """Учёт плиток в родном разрешении не теряется при перечитывании листа."""
    if after is not None and after is not before and before.native_tiles and not after.native_tiles:
        after.native_tiles = dict(before.native_tiles)
    return after


def _guard_note(reading) -> Optional[Dict[str, Any]]:
    """
    Пометка листа, ответ по которому отбракован и не дочитан и частями
    (DRAWING_SHEET_GUARDED): причина и непрочитанные части. Лист принят или
    дочитан — пометки нет.
    """
    if reading is None or not reading.rejected or reading.complete:
        return None
    return {"rejected": reading.rejected, "tiles": reading.tiles,
            "unread_tiles": [list(box) for box in reading.failed]}


def _overlap_share(region: Sequence[float], other: Sequence[float]) -> float:
    """Доля площади `region`, накрытая `other` (обе рамки в долях листа)."""
    width = min(region[2], other[2]) - max(region[0], other[0])
    height = min(region[3], other[3]) - max(region[1], other[1])
    area = (region[2] - region[0]) * (region[3] - region[1])
    if width <= 0 or height <= 0 or area <= 0:
        return 0.0
    return width * height / area


def _visible_chars(text: str) -> int:
    return len("".join(text.split()))


def _value_view_links() -> bool:
    """
    Связывать ли величины с видами (`DRAWING_VALUE_VIEW_LINKS`).

    Настройку приносит ветка связывания величин с видами; пока её нет,
    поля в `Settings` нет тоже, и прямое обращение подняло бы AttributeError
    на каждом листе. Читается через `getattr` с умолчанием — тем же приёмом,
    что `drawing_genre.enabled()`. Отдельной функцией, а не выражением на
    месте, чтобы проводку можно было проверить тестом, не трогая singleton
    настроек: pydantic отказывается заводить неизвестное поле даже на запись.
    """
    return bool(getattr(settings, "DRAWING_VALUE_VIEW_LINKS", False))


def _mark_no_time(fragment: Fragment) -> None:
    """Вырезка не прочитана: до срока задачи вызов модели не уложится."""
    fragment.review_required = True
    fragment.warnings = list(dict.fromkeys(fragment.warnings + ["DRAWING_SKIPPED_NO_TIME"]))


def _image_dpi(image) -> Optional[float]:
    """Разрешение листа: рендера PDF или из сведений растра; неизвестно — None."""
    rendered = (getattr(image, "info", None) or {}).get("render_dpi")
    if rendered:
        return float(rendered)
    return native_tiles.raster_dpi(image)


def _sheet_by_geometry(layout, reading) -> bool:
    """
    Проходы листа по геометрии (DRAWING_PASSES_BY_GEOMETRY, N-16): рамка
    формата найдена или род листа модель не назвала. Без флага — False, и
    решает `sheet_type`, как раньше.
    """
    if not settings.DRAWING_PASSES_BY_GEOMETRY:
        return False
    if layout.frame or (layout.signals or {}).get("inner_frame"):
        return True
    return str(getattr(reading, "sheet_type", "") or "unknown") == "unknown"


def _crop_lines(fragment: Fragment, fragments: List[Fragment]) -> List[str]:
    """
    Текст страницы внутри вырезки MinerU (DRAWING_FIELDS_FROM_TEXT_WIDE):
    текст самой картинки и текстовые и табличные фрагменты той же страницы,
    центр которых лежит в рамке вырезки. Строка таблицы — ячейки через « | ».
    """
    lines: List[str] = []
    if fragment.content.text:
        lines.extend(line.strip() for line in fragment.content.text.splitlines() if line.strip())
    if fragment.position is None or len(fragment.position.bbox or []) != 4:
        return lines
    page = fragment.position.page
    x1, y1, x2, y2 = (float(v) for v in fragment.position.bbox)
    for other in fragments:
        if other is fragment or other.position is None or other.position.page != page:
            continue
        box = other.position.bbox or []
        if len(box) != 4:
            continue
        cx, cy = (float(box[0]) + float(box[2])) / 2, (float(box[1]) + float(box[3])) / 2
        if not (x1 <= cx <= x2 and y1 <= cy <= y2):
            continue
        if other.type == "table" and other.content.table_data is not None:
            for row in other.content.table_data.rows:
                cells = [str(cell if cell is not None else "") for cell in row]
                if any(cell.strip() for cell in cells):
                    lines.append(" | ".join(cells))
        elif other.type == "text" and other.content.text:
            lines.extend(line.strip() for line in other.content.text.splitlines() if line.strip())
    return lines


def _covers_page(fragment: Fragment) -> bool:
    """Картинка занимает почти всю страницу (от 80 % площади): это лист, а не вид."""
    bbox = list(fragment.position.bbox or []) if fragment.position else []
    if len(bbox) != 4:
        return False
    x1, y1, x2, y2 = (float(v) for v in bbox)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) >= 0.8


def _dimension_links() -> bool:
    """Связывать ли размеры с измеряемыми элементами (`DRAWING_DIMENSION_LINKS`)."""
    return bool(getattr(settings, "DRAWING_DIMENSION_LINKS", False))


def _page_area_share(fragment: Fragment) -> Optional[float]:
    """
    Доля площади листа, которую занимает фрагмент, по его bbox в долях
    листа. None, когда bbox отсутствует или задан не в долях: размер
    фрагмента относительно листа тогда неизвестен.
    """
    bbox = fragment.position.bbox if fragment.position is not None else None
    if not bbox or len(bbox) != 4:
        return None
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if max(x0, y0, x1, y1) > 1.0 or min(x0, y0, x1, y1) < 0.0:
        return None
    return abs(x1 - x0) * abs(y1 - y0)


def _is_small_picture(fragment: Fragment) -> bool:
    """Картинка меньше `_TEXT_DOC_MIN_FIGURE_AREA` листа (bbox в долях листа)."""
    share = _page_area_share(fragment)
    return share is not None and share < _TEXT_DOC_MIN_FIGURE_AREA


def _readings_key(field: Dict[str, Any]) -> str:
    """Прочтения поля, сведённого D3 и прочитанного листом, одной строкой; иначе пусто."""
    readings = field.get("readings")
    if not isinstance(readings, list) or not any(r.get("source") == reading_reconcile.SHEET for r in readings):
        return ""
    return repr([(r.get("source"), r.get("value")) for r in readings])


# Подписи граф основной надписи (ГОСТ 2.104) в тексте страницы: по ним
# страница скана узнаётся как лист со штампом.
_STAMP_WORDS = re.compile(
    r"\b(?:Изм\.|Разраб\.?|Пров\.|Т\.?\s?контр|Н\.?\s?контр|Утв\.|№\s?докум|Копировал|Листов|Лит\.)",
    re.IGNORECASE,
)
_STAMP_MARKS_MIN = 3


def _stamp_marks(text: str) -> int:
    """Сколько разных подписей граф штампа есть в тексте страницы."""
    return len({match.group(0).casefold().replace(" ", "") for match in _STAMP_WORDS.finditer(text)})


def _render_pdf_page(data: bytes, page: int, dpi: Optional[float] = None,
                     documents: Optional[Dict[str, Any]] = None, key: str = ""):
    """
    Страница PDF как растр в рабочем разрешении чертежей (или в `dpi`). Своё
    разрешение рендер помнит в `info["render_dpi"]`: по нему лист в родном
    разрешении (DRAWING_NATIVE_TILES) знает, что его можно отрисовать заново.

    `documents` — открытые PDF документа по `key` (DRAWING_SOURCE_CACHE):
    файл разбирается один раз, закрывает его `_drop_source_cache`.
    """
    try:
        import fitz
        from PIL import Image
    except ImportError:  # pragma: no cover
        return None
    with _PDF_RENDER_LOCK:
        if documents is not None and documents.get(_CACHE_CLOSED):
            # Кэш документа уже закрыт (поток пережил документ): PDF
            # открывается и закрывается здесь же, как без кэша.
            documents = None
        document = documents.get(key) if documents is not None else None
        keep = document is not None
        if document is None:
            try:
                document = fitz.open(stream=data, filetype="pdf")
            except Exception as exc:  # noqa: BLE001
                logger.error("PDF чертежа не открылся: %s", exc)
                return None
            if documents is not None:
                documents[key] = document
                keep = True
        try:
            if not 1 <= page <= document.page_count:
                return None
            resolution = int(round(dpi)) if dpi else settings.DRAWING_RENDER_DPI
            pixmap = document[page - 1].get_pixmap(dpi=resolution)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            image.info["render_dpi"] = resolution
            return image
        finally:
            if not keep:
                document.close()


def _field(
    category: str,
    text: str,
    bbox: List[float],
    confidence: float,
    label: str = "",
) -> Dict[str, Any]:
    """Поле контракта: значение от модели, разметка — правилами ГОСТ."""
    value = f"{label}: {text}" if label else text
    # Марка стали — не посадка: в «12Х18Н10Т» правило посадок видит «H10».
    no_tolerance = settings.DRAWING_MATERIAL_NO_TOLERANCE and category == "material"
    return {
        "category": category,
        "value": value,
        "tolerance": None if no_tolerance else vector_drawing.extract_tolerance(text),
        "nature": vector_drawing.determine_nature(text),
        "unit": vector_drawing.extract_unit(text, category),
        "confidence": round(max(0.0, min(1.0, confidence)), 3),
        "bbox": bbox,
        "source_of_tolerance": "unknown" if no_tolerance else vector_drawing.tolerance_source(text),
        # Надпись прочитана с самого листа. Значений контракта это не
        # расширяет: ровно то же ставит ветка детектора.
        "provenance": "detected_from_annotation",
    }


def _category_strict() -> bool:
    """
    Строгая категория поля (`DRAWING_FIELD_CATEGORY_STRICT`).

    Настройку и обе вспомогательные функции — `decisive_category` и
    `adopt_transcript_signs` — приносит ветка точности категорий
    (`fix/field-category-accuracy-20261114`). Здесь флаг читается через
    `getattr` с умолчанием, как это делает `drawing_genre.enabled()`, и
    ровно за этим: пока той ветки в дереве нет, поля в `Settings` нет тоже,
    а прямое `settings.DRAWING_FIELD_CATEGORY_STRICT` подняло бы
    AttributeError на каждом листе. Широкий `except Exception` в цикле
    обогащения проглотил бы его и превратил бы каждый чертёж в
    `DRAWING_NOT_RECOGNIZED` — то есть ровно в обратное тому, зачем этот
    код написан.

    Поэтому обе правки сидят строго внутри этой проверки: без своей ветки
    они мертвы и порядок слияния безопасен в любую сторону. `extra="ignore"`
    у `Settings` закрывает и случай, когда переменную окружения выставили
    раньше, чем приехал код: неизвестное поле просто не появляется.
    """
    return bool(getattr(settings, "DRAWING_FIELD_CATEGORY_STRICT", False))


def _reconcile(claimed: str, by_rules: str, text: str = "") -> tuple:
    """
    Категория поля: модель против правил. Правила детерминированы и знают
    ГОСТ, модель видит лист — поэтому спор решается не в чью-то пользу, а
    понижением уверенности.
    """
    # Исключение — записи, у которых по ЕСКД другого прочтения нет
    # (`vector_drawing.decisive_category`): на замере модель спорила с такой
    # нотацией 27 раз и не была права ни разу, правила — 26 из 26.
    #
    # Возвращается ответ самой `decisive_category`, а не `by_rules`: в эту
    # ветку и входят потому, что нотация ответила, и отдавать другое значит
    # противоречить причине входа. Разойтись эти два ответа могут только на
    # склеенном «№» с цифрой («2№3»: нотация говорит `position`, старый
    # `classify` — `note`), и сварной шов под «Примечанием» тратит выдачу,
    # не используя `position`, которую модель на этой нотации и заявляет.
    # С включённым флагом `classify` сам спрашивает `decisive_category`
    # первой, так что в собранном дереве эти ответы совпадают и выражение
    # ничего не меняет; расхождение остаётся только там, где флаг выключен,
    # а значит ветка недостижима.
    if text and _category_strict():
        decisive = vector_drawing.decisive_category(text)
        if decisive is not None:
            return decisive, _AGREED if claimed == decisive else _DISAGREED
    if claimed not in CATEGORIES:
        return by_rules, _MODEL_ONLY if by_rules != "note" else 0.4
    if claimed == by_rules:
        return claimed, _AGREED
    if by_rules == "note":
        # Правила такой категории просто не знают: номер позиции, графа
        # штампа. Это не спор.
        return claimed, _MODEL_ONLY
    return claimed, _DISAGREED


def _bbox(raw: Any) -> List[float]:
    """Координаты от модели: проверяются, а не принимаются на веру."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return [0.0, 0.0, 1.0, 1.0]
    try:
        coords = [float(c) for c in raw]
    except (TypeError, ValueError):
        return [0.0, 0.0, 1.0, 1.0]
    if max(coords) > 1.5:            # модель ответила пикселями — не угадываем
        return [0.0, 0.0, 1.0, 1.0]
    clamp = lambda c: max(0.0, min(1.0, c))  # noqa: E731
    x1, y1, x2, y2 = (clamp(c) for c in coords)
    if x2 <= x1 or y2 <= y1:
        return [0.0, 0.0, 1.0, 1.0]
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def _deduplicate(fields: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Одна надпись, прочитанная и на листе, и в области, — одно поле.
    Остаётся то, у которого выше уверенность.
    """
    if settings.DRAWING_KEEP_REPEATS:
        return _deduplicate_by_place(fields)
    best: Dict[tuple, Dict[str, Any]] = {}
    order: List[tuple] = []
    for field in fields:
        key = (field["category"], field["value"].strip().lower())
        if key not in best:
            best[key] = field
            order.append(key)
        elif field["confidence"] > best[key]["confidence"]:
            best[key] = field
    return [best[key] for key in order]


# Повтор одной надписи (DRAWING_KEEP_REPEATS): центры рамок ближе этого по
# каждой оси (доля стороны листа) — одно место.
REPEAT_DISTANCE = 0.05


def _place_box(bbox: Any) -> Optional[Tuple[float, float, float, float]]:
    """Рамка поля, если она указывает место; рамка «весь лист» места не знает."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 or y2 <= y1 or (x2 - x1 >= 0.99 and y2 - y1 >= 0.99):
        return None
    return x1, y1, x2, y2


def _same_place(a: Any, b: Any) -> bool:
    """
    Одно ли место у двух прочтений. Без места — одно (не различить). Центр
    одной рамки внутри другой — одно: поле штампа с рамкой всей области и
    та же надпись листа с точной рамкой. Иначе — центры ближе REPEAT_DISTANCE.
    """
    box_a, box_b = _place_box(a), _place_box(b)
    if box_a is None or box_b is None:
        return True
    ca = ((box_a[0] + box_a[2]) / 2, (box_a[1] + box_a[3]) / 2)
    cb = ((box_b[0] + box_b[2]) / 2, (box_b[1] + box_b[3]) / 2)
    inside = lambda c, box: box[0] <= c[0] <= box[2] and box[1] <= c[1] <= box[3]  # noqa: E731
    if inside(ca, box_b) or inside(cb, box_a):
        return True
    return abs(ca[0] - cb[0]) <= REPEAT_DISTANCE and abs(ca[1] - cb[1]) <= REPEAT_DISTANCE


def _deduplicate_by_place(fields: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Как `_deduplicate`, но повтор — та же категория и значение в одном месте
    (`_same_place`). Размер, проставленный на двух видах, остаётся дважды:
    в эталоне так 59 надписей на 22 листах.
    """
    kept: List[Dict[str, Any]] = []
    groups: Dict[tuple, List[int]] = {}
    for field in fields:
        key = (field["category"], field["value"].strip().lower())
        hit = next((n for n in groups.get(key, ()) if _same_place(kept[n].get("bbox"), field.get("bbox"))),
                   None)
        if hit is None:
            groups.setdefault(key, []).append(len(kept))
            kept.append(field)
        elif field["confidence"] > kept[hit]["confidence"]:
            kept[hit] = field
    return kept


# ------------------------------------------- поля из текста листа и таблиц
# DRAWING_FIELDS_FROM_TEXT: строки прохода «весь текст листа» и строки
# таблиц листа читаются лучше, чем надписи прохода по категориям, но в поля
# не попадали — на 22 эталонных листах 187 надписей были в тексте и не были
# в полях. Здесь они становятся полями без вызовов модели: место неизвестно
# (рамка — весь лист), уверенность ниже порога подтверждения (запись скажет
# «сверить с чертежом»), источник — `full_page_ocr`.
TEXT_PROVENANCE = "full_page_ocr"
TEXT_CONFIDENCE = 0.5
TEXT_MAX_CHARS = 400
TEXT_FIELDS_MAX = 150
_WHOLE_SHEET = [0.0, 0.0, 1.0, 1.0]
# Сравнение надписей: без пробелов и знаков, латиница-двойник — кириллицей.
_LOOKALIKE = str.maketrans("aceopxykmhtb", "асеорхукмнтв")
_LOOSE = re.compile(r"[^0-9a-zа-яё⌀±°№]")
_LABEL = re.compile(r"^[^:]{2,25}:\s*(.+)$")
# Номер позиции в графе «Поз.» таблицы листа.
_POSITION_NUMBER = re.compile(r"^\d{1,3}$")
# Графа основной надписи (ГОСТ 2.104) — подпись целиком, без значения.
_STAMP_CAPTION = re.compile(
    r"^(?:Разраб|Пров|Т\.?\s?контр|Н\.?\s?контр|Утв|Лит|Масса|Масштаб|Листов|Лист|"
    r"Инв\.?\s?№\s?подл|Взам\.?\s?инв\.?\s?№|Инв\.?\s?№\s?дубл|Перв\.?\s?примен|Справ\.?\s?№|Формат)"
    r"\.?$",
    re.IGNORECASE,
)
# Пункт технических требований: «3 Провода свить…», «12. Покрытие…».
_REQUIREMENT = re.compile(r"^\d{1,2}[.)]?\s+[А-ЯЁA-Z]")
_REQUIREMENT_MIN_CHARS = 15
# Похожесть пункта требований на уже прочитанное примечание — тот же пункт.
_REQUIREMENT_SAME = 0.8
_NUMERIC_TEXT = ("size", "tolerance", "thread", "roughness", "radius")
_BARE_NUMBER = re.compile(r"^\d{1,4}(?:[.,]\d+)?$")
# Резьба из текста — только с диаметром и шагом: «M20x1,5», «G1/2x14», «Tr40x7».
# Голое «M3» на схеме — обозначение элемента, а не резьба.
_THREAD_WITH_PITCH = re.compile(
    r"^(?:M|G|Tr|Rc)\s?\d+(?:[.,/]\d+)?\s?[xх×]\s?\d+(?:[.,]\d+)?", re.IGNORECASE)


def _loose(text: str) -> str:
    return _LOOSE.sub("", str(text).lower().translate(_LOOKALIKE))


def _text_rows(lines: Any, tables: Any):
    """(ячейки строки, таблица ли листа, есть ли у таблицы графа «Поз.»)."""
    for line in lines or []:
        yield str(line).split(" | "), False, False
    for table in tables or []:
        if not isinstance(table, dict) or table.get("kind") != drawing_vision.KIND_TABLE:
            continue
        headers = [str(h or "") for h in (table.get("headers") or [])]
        has_position = bool(headers) and "поз" in headers[0].lower()
        for row in table.get("rows") or []:
            if isinstance(row, dict):
                row = list(row.values())
            elif isinstance(row, str):
                row = row.split(" | ")
            yield [str(c if c is not None else "") for c in row or []], True, has_position


def _strict_text_field(cells: List[str], n: int, from_table: bool, position_column: bool):
    """
    (категория, значение) для ячейки, если она проходит строгий образец, иначе
    None. Свободный текст полей не даёт: на 22 эталонных листах он удваивал
    число полей и вдвое снижал долю верных.
    """
    text = cells[n]
    in_table = from_table or len(cells) > 1
    # Обозначения элементов схемы («R1», «HL4, HL6...HL18») полями не
    # становятся: на 22 эталонных листах из 133 добавленных верных было 23.
    if (from_table and position_column and n == 0 and _POSITION_NUMBER.match(text)
            and any(any(ch.isalpha() for ch in cell) for cell in cells[1:])):
        # Номер в графе «Поз.» — только в строке с обозначением или наименованием.
        return "position", text
    if settings.DRAWING_FIELDS_FROM_TEXT_WIDE:
        # Строка перечня элементов — до правил величин: «R1» в ней не радиус.
        element = _element_row_field(cells, n)
        if element is not None:
            return element
    if _STAMP_CAPTION.match(text):
        # Подпись графы и значение следующей ячейкой: «Разраб. | Бабанин».
        if n + 1 < len(cells):
            value = drawing_text.normalize(cells[n + 1]).strip()
            if value and not _STAMP_CAPTION.match(value) and drawing_text.looks_like_text(value)[0]:
                return "title_block", "%s: %s" % (text.rstrip(":").strip(), value)
        return None
    by_rules, _ = vector_drawing.classify(text)
    if _category_strict():
        by_rules = vector_drawing.decisive_category(text) or by_rules
    if by_rules == "thread" and not _THREAD_WITH_PITCH.match(text):
        return None
    if by_rules in _NUMERIC_TEXT and not _BARE_NUMBER.match(text) and not (in_table and n == 0):
        # Первая ячейка строки таблицы — обозначение («R1», «M3»), а не величина.
        return by_rules, text
    if (not in_table and len(text) >= _REQUIREMENT_MIN_CHARS and _REQUIREMENT.match(text)):
        return "note", text
    if settings.DRAWING_FIELDS_FROM_TEXT_WIDE:
        return _wide_text_field(cells, n)
    return None


# DRAWING_FIELDS_FROM_TEXT_WIDE (N-04). Позиционное обозначение элемента схемы
# (ГОСТ 2.710): одна-три буквы и номер — «R1», «C12», «DA3», «XT21»; список
# и диапазон — «HL4, HL6...HL18», «R1-R3».
_DESIGNATOR = r"[A-ZА-ЯЁ]{1,3}\d{1,4}"
_DESIGNATOR_CELL = re.compile(
    r"^%s(?:\s*(?:,|-|–|\.{2,3}|…)\s*%s)*$" % (_DESIGNATOR, _DESIGNATOR))
# Строка перечня одной строкой текста: «XT21 Клемма OptiDin СКЛ 1/4 12».
_DESIGNATOR_LINE = re.compile(
    r"^(%s(?:\s*(?:,|-|–|\.{2,3}|…)\s*%s)*)\s+(.+)$" % (_DESIGNATOR, _DESIGNATOR))
# Наименование: хотя бы одно слово от трёх букв.
_NAME_WORD = re.compile(r"[A-Za-zА-Яа-яЁё]{3,}")
# Обозначение документа по ГОСТ 2.201: код организации, классификационная
# характеристика и номер — «АБВГ.123456.001», с исполнением и кодом документа.
_DESIGNATION = re.compile(
    r"(?<![\w.])[А-ЯЁA-Z]{2,4}\.\d{6}\.\d{3}(?:-\d{2,3})?(?:\s?[А-ЯЁA-Z]{1,3}\d{0,2})?(?![\w.])")
# Нумерованный пункт примечаний или требований короче строгого образца:
# «2. Острые кромки притупить», «3) Покрыть грунтом».
_NUMBERED_NOTE = re.compile(r"^\*?\d{1,2}[.)]\s*[А-ЯЁA-Zа-яё]")
_NUMBERED_NOTE_MIN_CHARS = 8


def _element_row_field(cells: List[str], n: int):
    """
    Строка перечня элементов (N-04): позиционное обозначение с наименованием
    — ячейками таблицы или одной строкой текста. Голое обозначение без
    наименования полем не становится: проверить его нечем.
    """
    text = cells[n]
    if n == 0 and len(cells) > 1 and _DESIGNATOR_CELL.match(text):
        name = next((cell for cell in cells[1:] if _NAME_WORD.search(cell)), "")
        if name:
            return "position", "%s %s" % (text, name)
    if len(cells) == 1:
        line = _DESIGNATOR_LINE.match(text)
        if line and _NAME_WORD.search(line.group(2)) and not _DESIGNATION.search(text):
            return "position", text
    return None


def _wide_text_field(cells: List[str], n: int):
    """
    Остальные широкие образцы N-04 (DRAWING_FIELDS_FROM_TEXT_WIDE):
    обозначение документа по ГОСТ 2.201 и короткий нумерованный пункт.
    """
    text = cells[n]
    designation = _DESIGNATION.search(text)
    if designation:
        return "callout", designation.group(0).strip()
    if (len(cells) == 1 and len(text) >= _NUMBERED_NOTE_MIN_CHARS
            and _NUMBERED_NOTE.match(text) and _NAME_WORD.search(text)):
        return "note", text
    return None


def _fields_from_text(
    fields: List[Dict[str, Any]], lines: Any, tables: Any,
) -> List[Dict[str, Any]]:
    """
    Новые поля из строк текста листа и ячеек таблиц, которых в полях нет.
    Берётся только то, что проходит строгий образец (`_strict_text_field`):
    номер позиции в графе «Поз.» строки с наименованием, величина с
    размерным знаком (резьба — с шагом), пара «графа штампа: значение»,
    пункт требований.
    Пропускается уже прочитанное (с подписью графы и без неё; пункт
    требований — и похожий на прочитанное примечание); повторы — одно поле.
    """
    known: List[str] = []
    notes: List[str] = []
    for field in fields:
        value = str(field.get("value") or "")
        known.append(_loose(value))
        labelled = _LABEL.match(value)
        if labelled:
            known.append(_loose(labelled.group(1)))
        if field.get("category") == "note":
            notes.append(_loose(value))
    known = [k for k in known if k]
    exact = set(known)
    seen: set = set()
    added: List[Dict[str, Any]] = []
    for raw_cells, from_table, position_column in _text_rows(lines, tables):
        cells = [drawing_text.normalize(c).strip() for c in raw_cells]
        for n, text in enumerate(cells):
            if not text or len(text) > TEXT_MAX_CHARS or not drawing_text.looks_like_text(text)[0]:
                continue
            found = _strict_text_field(cells, n, from_table, position_column)
            if found is None:
                continue
            category, value = found
            if settings.DRAWING_UNPLACED_CLEANUP and unplaced_cleanup.noise(value):
                # Голая подпись графы («Копировал», «Справ. №») или смешение
                # алфавитов в слове: без места такое поле проверить нечем.
                continue
            key = _loose(value)
            bare = _loose(_LABEL.match(value).group(1)) if _LABEL.match(value) else key
            if not key or key in seen or key in exact or bare in exact:
                continue
            if len(key) > 3 and any(key in k for k in known):
                continue
            if category == "note" and any(
                    k in key and len(k) >= 0.6 * len(key)
                    or SequenceMatcher(None, key, k).ratio() >= _REQUIREMENT_SAME for k in notes):
                continue
            seen.add(key)
            field = _field(category=category, text=value, bbox=list(_WHOLE_SHEET),
                           confidence=TEXT_CONFIDENCE)
            field["provenance"] = TEXT_PROVENANCE
            added.append(field)
            if len(added) >= TEXT_FIELDS_MAX:
                return added
    return added


# Графы поля подшивки (ГОСТ 2.104, графы 19–25): в основной надписи их нет.
_MARGIN_KEYS = ("inventory", "inventory_dup", "replaced_inventory", "first_use", "reference",
                "signed_date")
_MARGIN_LABELS = frozenset(title_block.label(key) for key in _MARGIN_KEYS)


def _is_graph_caption(text: str) -> bool:
    from core.providers import margin_columns

    return margin_columns.is_caption(text)


def _merge_blocks(
    block: Optional[Dict[str, Any]], side: Optional[Dict[str, Any]], margin_first: bool = False,
) -> Dict[str, Any]:
    """
    Графы штампа и графы боковой колонки в один разбор. Штамп главнее:
    одну и ту же графу (обозначение бывает и там и там) он переопределяет,
    а боковая колонка добавляет то, чего в штампе нет.

    `margin_first` (DRAWING_MARGIN_COLUMNS): графы поля подшивки берутся
    только с прочитанной боковой колонки. В вырезке штампа их нет, и то,
    что модель называет там «Подп. и дата» или «Инв. № подл.», — значения
    других граф: на листе крышки ТАДУ 687000.001.001 даты граф «Дата»
    штампа («2.09.75; 14.10.16») заменили дату графы подшивки «09.2025».
    """
    merged: Dict[str, Any] = {"fields": {}, "handwritten": {}, "unknown": {}, "rows": []}
    for part in (side, block):
        if not part:
            continue
        for key in ("fields", "handwritten", "unknown"):
            values = dict(part.get(key) or {})
            if margin_first and side and part is block and key != "unknown":
                for margin_key in _MARGIN_KEYS:
                    values.pop(margin_key, None)
            merged[key].update(values)
        merged["rows"] = part.get("rows") or merged["rows"]
    # Одно и то же значение, названное и печатным, и рукописным, остаётся
    # одним — рукописным. Разные значения сохраняются оба: выбрать между
    # «1085-02» из штампа и «1085» из боковой колонки нечем, а потерять
    # лучшее из двух хуже, чем отдать оба.
    for key, value in list(merged["fields"].items()):
        if merged["handwritten"].get(key, "").strip() == value.strip():
            merged["fields"].pop(key)
    return merged


def _repair_scale_graph(parsed: Dict[str, Any]) -> None:
    """
    Значение графы «Масштаб» в разборе штампа — приводится к ряду
    ГОСТ 2.302 (`dimension_fidelity.repair_scale`). Правится только эта
    графа: отношение в любом другом месте листа масштабом не является.
    """
    for part_name in ("fields", "handwritten"):
        part = parsed.get(part_name) or {}
        value = part.get(title_block.SCALE)
        if isinstance(value, str) and value:
            part[title_block.SCALE] = dimension_fidelity.repair_scale(value)


def _is_material(name: str, text: str) -> bool:
    lowered = f"{name} {text}".lower()
    return "материал" in lowered or vector_drawing.classify(text)[0] == "material"


def _empty(mode: str) -> Dict[str, Any]:
    return {
        "detected_count": 0,
        "parsed_fields": [],
        "avg_confidence": 0.0,
        "completeness": None,
        "structure_score": 0.0,
        "missing_regions": [],
        "warnings": ["DRAWING_NOT_RECOGNIZED"],
        "completeness_mechanisms": {},
        "mode": mode,
        "payload": {},
    }
