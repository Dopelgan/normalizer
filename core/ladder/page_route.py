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

import hashlib
import logging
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
        routes.update({page: ROUTE_MINERU for page in self.mineru_pages})
        return {str(page): routes[page] for page in sorted(routes)}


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
    text_pages = verdict.text_pages
    mineru_pages = verdict.mineru_pages
    if not text_pages or not mineru_pages:
        return None
    return PagePlan(
        text_pages=text_pages, blank_pages=verdict.blank_pages, mineru_pages=mineru_pages,
        reasons={p.page: p.reason for p in verdict.pages if p.route == ROUTE_MINERU},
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

    for block in result.blocks:
        block.page = to_source(block.page)
        for line in block.lines or ():
            if isinstance(line, dict) and "page" in line:
                line["page"] = to_source(line["page"])
    result.failed_pages = sorted(to_source(p) for p in result.failed_pages)
    result.confirmed_blank_pages = sorted(to_source(p) for p in result.confirmed_blank_pages)
    result.unread_text_pages = sorted(to_source(p) for p in result.unread_text_pages)
    result.text_layer_chars = {to_source(p): c for p, c in result.text_layer_chars.items()}


def run(context: DocumentContext, page_plan: PagePlan, parse_subset) -> ParseResult:
    """
    Разбор по плану. `parse_subset(uri, file_type, metadata)` — разбор MinerU
    (`MinerUParserProvider.parse`): он читает файл из хранилища, поэтому
    частичный PDF кладётся туда рядом с ассетами, как выправленный растр
    уровня 6.
    """
    from core.ladder.strategies.native_text import PdfTextLayerStrategy

    layer = context.text_layer
    if layer is None:
        raise ValueError("У документа нет текстового слоя")
    verdict = text_layer_route.analyse(context, context.drawing_verdicts)

    subset = subset_pdf(context.data, page_plan.mineru_pages)
    digest = hashlib.sha256(subset).hexdigest()[:16]
    uri = f"{settings.ASSETS_PREFIX.rstrip('/')}/page-route/{digest}.pdf"
    context.storage.write_file(uri, subset)
    logger.info(
        "Постраничный маршрут %s: по слою стр. %s, в MinerU стр. %s",
        context.uri, page_plan.text_pages, page_plan.mineru_pages,
    )

    result = parse_subset(uri, "pdf", context.metadata)
    mapping = {index + 1: page for index, page in enumerate(page_plan.mineru_pages)}
    remap(result, mapping)

    reader = PdfTextLayerStrategy()
    text_blocks = []
    for page in page_plan.text_pages:
        text_blocks.extend(reader.page_blocks(layer, page, verdict.tables.get(page, [])))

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
