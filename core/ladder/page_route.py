"""
Постраничный маршрут (`LADDER_PAGE_ROUTE`, поверх `LADDER_TEXT_LAYER_ROUTE`).

Маршрут по слою (`text_layer_route`) решает по каждой странице, но
применяет решение ко всему документу: одна страница-чертёж или картинка с
возможным текстом — и в MinerU уходит весь файл. На смешанных документах
(текст с чертежами, приложения-сканы) это почти все документы.

Здесь документ делится. Страницы, которые по проверкам `analyse_page` идут
по слою, читаются из слоя (с таблицами `find_tables`), остальные — одним
запросом к MinerU: из них собирается отдельный PDF, номера его страниц
после разбора переводятся в номера исходного файла. Результаты сливаются
в порядке страниц в одну выдачу той же схемы: номер страницы, рамки и
строки блока относятся к исходному файлу, поэтому ссылка цитаты ведёт на
ту же страницу, что и без маршрута.

Делится только документ с векторным текстовым слоем, у которого есть и
страницы по слою, и страницы для MinerU. Скан целиком, чертёж целиком и
документ целиком по слою идут прежним путём. Вызывается уровнем 5
(`LayoutStrategy.run`), поэтому подъём лестницы, сравнение уровней и
запасной результат работают как прежде.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from core.config import settings
from core.ladder import text_layer_route
from core.ladder.context import SOURCE_VECTOR_TEXT, DocumentContext
from core.models.parse_result import ParseResult

logger = logging.getLogger(__name__)

ROUTE_TEXT = text_layer_route.ROUTE_TEXT
ROUTE_BLANK = text_layer_route.ROUTE_BLANK
ROUTE_MINERU = text_layer_route.ROUTE_MINERU


@dataclass
class PagePlan:
    """Какая страница исходного файла как читается."""

    text_pages: List[int]
    blank_pages: List[int]
    mineru_pages: List[int]
    reasons: Dict[int, str] = field(default_factory=dict)

    def routes(self) -> Dict[str, str]:
        """Маршрут по страницам — для отчёта лестницы и записи кэша."""
        routes = {page: ROUTE_TEXT for page in self.text_pages}
        routes.update({page: ROUTE_BLANK for page in self.blank_pages})
        routes.update({page: f"{ROUTE_MINERU}:{reason_code(self.reasons.get(page, ''))}"
                       for page in self.mineru_pages})
        return {str(page): routes[page] for page in sorted(routes)}


# Сначала узкие причины: «картинка под текстом» тоже содержит «картинк».
_REASON_CODES = (
    ("в ячейках", "table_incomplete"), ("сетка линий без таблицы", "grid_no_table"),
    ("крупнее штампа", "image_large"), ("под текстом", "image_under_text"),
    ("размером со штамп", "image_stamp"), ("штамп не распознан", "stamp_ocr_failed"),
    # «Признак чертежа: короткие отрезки вне таблиц» — чертёж, не таблица.
    ("чертеж", "drawing"), ("чертёж", "drawing"), ("таблиц", "table"), ("формул", "formula"),
    ("A3", "drawing"), ("не уверен", "drawing"), ("картинк", "image"), ("скан", "scan"),
    ("графикой", "image"), ("повёрнут", "rotated"),
)


def reason_code(reason: str) -> str:
    """Короткий код причины для `ladder.page_routes`: mineru:table, mineru:formula…"""
    for marker, code in _REASON_CODES:
        if marker in reason:
            return code
    return "other"


def enabled() -> bool:
    return bool(settings.LADDER_PAGE_ROUTE) and text_layer_route.enabled()


def plan(context: DocumentContext) -> Optional[PagePlan]:
    """План деления или None — документ идёт прежним путём."""
    if not enabled():
        return None
    if context.classification.source != SOURCE_VECTOR_TEXT:
        return None
    verdict = text_layer_route.analyse(context, context.drawing_verdicts)
    if verdict.eligible or not verdict.pages:
        return None
    reasons = {p.page: p.reason for p in verdict.pages if p.route == ROUTE_MINERU}
    drawing = context.drawing_verdicts or {}
    layer = context.text_layer
    text_pages: List[int] = []
    for page in verdict.text_pages:
        if getattr(drawing.get(page), "is_drawing", False):
            # Прежний детектор считает лист чертежом, а `analyse_page` признал
            # его текстом (плотный текст, мелкий эскиз). Из слоя такой лист
            # не получит ни блока чертежа, ни полей `_apply_vector_drawings`
            # разбора MinerU — он идёт в MinerU.
            reasons[page] = "детектор чертежей"
        elif layer is None or layer.overlay_only(page):
            reasons[page] = "скан с наложенной надписью"
        else:
            text_pages.append(page)
    mineru_pages = sorted(set(verdict.mineru_pages) | (set(verdict.text_pages) - set(text_pages)))
    if not text_pages or not mineru_pages:
        return None
    return PagePlan(
        text_pages=text_pages, blank_pages=verdict.blank_pages, mineru_pages=mineru_pages,
        reasons=reasons,
    )


def subset_pdf(data: bytes, pages: List[int]) -> bytes:
    """PDF из указанных страниц исходного (номера с единицы), в том же порядке."""
    import fitz

    source = fitz.open(stream=data, filetype="pdf")
    try:
        target = fitz.open()
        for page in pages:
            target.insert_pdf(source, from_page=page - 1, to_page=page - 1)
        try:
            return target.tobytes(garbage=3, deflate=True)
        finally:
            target.close()
    finally:
        source.close()


def remap(result: ParseResult, mapping: Dict[int, int]) -> None:
    """Номера страниц частичного PDF -> номера исходного файла, на месте."""

    def to_source(page: Any) -> Any:
        try:
            return mapping.get(int(page), page)
        except (TypeError, ValueError):
            return page

    def known(pages) -> list:
        return sorted(mapping[p] for p in pages if p in mapping)

    # Блок со страницей, которой в частичном PDF нет, перевести некуда:
    # номер исходной страницы у него был бы выдуман. Блок выбрасывается, а
    # страницы MinerU, оставшиеся без блоков, помечаются неразобранными —
    # иначе потеря была бы невидима.
    outside = [b for b in result.blocks if b.page not in mapping]
    if outside:
        logger.warning(
            "MinerU вернул блоки вне частичного PDF (стр. %s из %d) — выброшены",
            sorted({b.page for b in outside}), len(mapping),
        )
        result.blocks = [b for b in result.blocks if b.page in mapping]
        covered = {b.page for b in result.blocks} | set(result.confirmed_blank_pages)
        result.failed_pages = sorted(set(result.failed_pages) | (set(mapping) - covered))

    for block in result.blocks:
        block.page = to_source(block.page)
        for line in block.lines or ():
            if isinstance(line, dict) and "page" in line:
                line["page"] = to_source(line["page"])
    result.failed_pages = known(result.failed_pages)
    result.confirmed_blank_pages = known(result.confirmed_blank_pages)
    result.unread_text_pages = known(result.unread_text_pages)
    result.text_layer_chars = {mapping[p]: c for p, c in result.text_layer_chars.items() if p in mapping}


def _asset_prefix(context: DocumentContext) -> str:
    """Каталог ассетов документа (`asset_prefix` задачи), иначе общий."""
    prefix = (context.metadata or {}).get("asset_prefix") or f"{settings.ASSETS_PREFIX.rstrip('/')}/"
    return prefix if prefix.endswith("/") else prefix + "/"


@contextlib.contextmanager
def stored(storage: Any, uri: str, data: bytes):
    """
    Временный файл в хранилище на время разбора: MinerU читает файл по URI,
    а не принимает байты. Удаляется и после успеха, и после отказа.
    """
    storage.write_file(uri, data)
    try:
        yield uri
    finally:
        try:
            storage.delete_file(uri)
        except Exception as exc:  # noqa: BLE001 — неудаление не роняет разбор
            logger.warning("Временный файл %s не удалён: %s", uri, exc)


def run(context: DocumentContext, page_plan: PagePlan, parse_subset) -> ParseResult:
    """
    Разбор по плану. `parse_subset(uri, file_type, metadata)` — разбор MinerU
    (`MinerUParserProvider.parse`): он читает файл из хранилища, поэтому
    частичный PDF кладётся туда рядом с ассетами, как выправленный растр
    уровня 6.
    """
    from core.ladder.strategies.native_text import PdfTextLayerStrategy

    layer = context.text_layer
    try:
        if layer is None:
            raise ValueError("у документа нет текстового слоя")
        subset = subset_pdf(context.data, page_plan.mineru_pages)
    except Exception as exc:  # noqa: BLE001 — деление не удалось: MinerU читает файл целиком
        logger.warning("Постраничный маршрут %s не собран (%s) — MinerU читает файл целиком",
                       context.uri, exc)
        return parse_subset(context.uri, context.file_type, context.metadata)
    verdict = text_layer_route.analyse(context, context.drawing_verdicts)

    digest = hashlib.sha256(subset).hexdigest()[:16]
    # Случайный суффикс: файл удаляется после разбора, и повтор задачи по
    # тому же документу не должен удалить вход другой, ещё идущей.
    uri = f"{_asset_prefix(context)}page-route/{digest}-{uuid.uuid4().hex}.pdf"
    logger.info(
        "Постраничный маршрут %s: по слою стр. %s, в MinerU стр. %s",
        context.uri, page_plan.text_pages, page_plan.mineru_pages,
    )
    with stored(context.storage, uri, subset):
        result = parse_subset(uri, "pdf", context.metadata)
    mapping = {index + 1: page for index, page in enumerate(page_plan.mineru_pages)}
    remap(result, mapping)

    reader = PdfTextLayerStrategy()
    text_blocks = []
    for page in page_plan.text_pages:
        text_blocks.extend(reader.page_blocks(layer, page, verdict.tables.get(page, [])))
        # Текст штампов и подписей страницы — отдельными блоками после слоя.
        text_blocks.extend(block.model_copy(deep=True) for block in verdict.image_blocks.get(page, ()))

    # Страница целиком либо из слоя, либо из MinerU: устойчивая сортировка
    # по номеру страницы сохраняет порядок блоков внутри страницы.
    merged = sorted(text_blocks + list(result.blocks), key=lambda b: b.page)
    for order, block in enumerate(merged):
        block.order = order
    result.blocks = merged

    total = context.source_page_count or layer.page_count
    result.page_count = total
    result.source_page_count = total
    # Эталон полноты — слой всего файла, а не частичного PDF.
    result.text_layer_chars = layer.char_counts_by_page()
    result.confirmed_blank_pages = sorted(set(result.confirmed_blank_pages) | set(page_plan.blank_pages))
    result.raw_output = dict(result.raw_output or {})
    result.raw_output["page_route"] = {
        "mineru_pages": list(page_plan.mineru_pages),
        "subset_to_source": {str(k): v for k, v in mapping.items()},
    }
    # Отчёт лестницы собирает маршрутизатор: он ищет этот результат по
    # контексту и дописывает маршрут страниц (`page_routes`).
    context.page_route_result = result
    context.page_routes = page_plan.routes()
    return result
