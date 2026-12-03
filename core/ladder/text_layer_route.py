"""
Маршрут по текстовому слою: «цифровой» PDF без MinerU (`LADDER_TEXT_LAYER_ROUTE`).

Зачем. Загрузка большого архива упирается в видеокарту, а немалая часть
PDF — документы, сохранённые из текстового редактора: текст лежит в файле
целиком, картинок почти нет. Простой такой документ лестница и так
заканчивает на уровне 2. Но стоит на странице появиться рамке таблицы
(`_looks_structured`, шесть и больше прямых отрезков), жанр становится
`mixed`, текстовый слой получает штраф за структурную неполноту, и
документ уходит в MinerU — только ради того, чтобы вернуть таблицу, сетка
которой лежит в том же файле векторными линиями.

Здесь таблицы с линейной сеткой собираются из самого файла (PyMuPDF
`find_tables`), текст вне таблиц — из слоя, как на уровне 2. Если таблица
нашлась, уровень 2 приносит структуру и лестница на нём останавливается.

Отбор осторожный, решение по каждой странице, и одна неподходящая страница
отправляет весь документ прежним путём:

* источник — векторный текст, ни одной страницы-чертежа, ни рамки формата,
  ни сетки основной надписи (лист в рамке ЕСКД читает MinerU и чертёжная
  ветка);
* лист не крупнее A3 (`_MAX_PAGE_SIDE_PT`): крупный формат — почти всегда
  чертёж или схема, даже если детектор промолчал;
* самая большая картинка закрывает не больше
  `LADDER_TEXT_LAYER_ROUTE_MAX_IMAGE_SHARE` страницы: текст внутри картинки
  слой не видит;
* на каждой странице настоящий текст (не скан с наложенной надписью);
  страница без текста допускается только пустой: без картинок и почти без
  графики. Такие страницы уходят в `confirmed_blank_pages`, иначе лестница
  сочла бы их непокрытыми и пошла выше. Долю «почти все страницы с
  текстом» здесь не заводить: страница без текста и с содержимым осталась
  бы непокрытой, и лестница всё равно пошла бы в MinerU.

Флаг выключен — модуль ничего не делает, уровень 2 прежний.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.config import settings
from core.ladder.context import (
    GENRE_MIXED,
    GENRE_TEXT,
    SOURCE_VECTOR_TEXT,
    DocumentContext,
)
from core.models.parse_result import ParsedBlock

logger = logging.getLogger(__name__)

# Длинная сторона A3 — 420 мм, 1191 пт; запас на поля печати и округление.
_MAX_PAGE_SIDE_PT = 1250.0

# Пустая страница: векторных путей не больше этого (колонтитульная линейка,
# пара отрезков). Страница без текста, но с графикой — схема, у которой
# надписи могли уйти в кривые; её читает MinerU.
_BLANK_MAX_PATHS = 20

# Сетка основной надписи: столько линий в углу листа — штамп
# (`vector_drawing._title_block_lines`, там это полный балл). Порог 3 там
# даёт часть балла и срабатывает на обычной таблице в правом нижнем углу.
_TITLE_BLOCK_LINES = 6


@dataclass
class RouteVerdict:
    """Решение по документу и признаки, по которым оно принято."""

    eligible: bool
    reason: str = ""
    text_pages: int = 0
    blank_pages: List[int] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "eligible": self.eligible,
            "reason": self.reason,
            "text_pages": self.text_pages,
            "blank_pages": list(self.blank_pages),
        }


def enabled() -> bool:
    return bool(settings.LADDER_TEXT_LAYER_ROUTE)


def verdict(context: DocumentContext) -> RouteVerdict:
    """Годится ли документ для маршрута по текстовому слою. Флаг не проверяет."""
    classification = context.classification
    if classification.source != SOURCE_VECTOR_TEXT:
        return RouteVerdict(False, f"источник {classification.source}")
    if classification.genre not in (GENRE_TEXT, GENRE_MIXED):
        return RouteVerdict(False, f"жанр {classification.genre}")
    if classification.signals.get("drawing_pages"):
        return RouteVerdict(False, "есть страницы-чертежи")
    layer = context.text_layer
    if layer is None or not layer.page_count:
        return RouteVerdict(False, "нет текстового слоя")
    pages = context.source_page_count or layer.page_count
    if pages != layer.page_count:
        return RouteVerdict(False, "число страниц слоя и файла разное")

    verdicts = context.drawing_verdicts or {}
    max_image = float(settings.LADDER_TEXT_LAYER_ROUTE_MAX_IMAGE_SHARE)
    text_pages = 0
    blank: List[int] = []
    for page in range(1, pages + 1):
        width, height = layer.page_sizes.get(page, (0.0, 0.0))
        if max(width, height) > _MAX_PAGE_SIDE_PT:
            return RouteVerdict(False, f"стр. {page}: формат крупнее A3")
        signals = getattr(verdicts.get(page), "signals", None)
        if signals is None:
            # Детектор страницу не оценил — признаков листа нет, решать
            # вслепую нельзя.
            return RouteVerdict(False, f"стр. {page}: нет признаков листа")
        if signals.get("format_frame") or signals.get("text_in_frame"):
            return RouteVerdict(False, f"стр. {page}: рамка формата")
        if int(signals.get("title_block_lines") or 0) >= _TITLE_BLOCK_LINES:
            return RouteVerdict(False, f"стр. {page}: сетка основной надписи")
        image_share = layer.image_share.get(page, 0.0)
        if image_share > max_image:
            return RouteVerdict(False, f"стр. {page}: картинка {image_share:.2f} страницы")
        if layer.char_count(page) > 0 and not layer.overlay_only(page):
            text_pages += 1
            continue
        if image_share > 0 or int(signals.get("vector_paths") or 0) > _BLANK_MAX_PATHS:
            return RouteVerdict(False, f"стр. {page}: без текста, но с графикой")
        blank.append(page)

    if not text_pages:
        return RouteVerdict(False, "ни одной страницы с текстом", 0, blank)
    return RouteVerdict(True, "", text_pages, blank)


# ===========================================================================
# Таблицы из векторной сетки
# ===========================================================================

def find_tables(
    data: bytes, pages: Sequence[int],
) -> Optional[Dict[int, List[Tuple[List[float], List[List[str]]]]]]:
    """
    Таблицы с линейной сеткой по страницам: [(рамка в долях страницы, строки)].

    `None` — маршрут не годится: файл не открылся, PyMuPDF не умеет
    `find_tables` или страница повёрнута (/Rotate). На повёрнутой странице
    `find_tables` отдаёт сетку в неповёрнутой системе — строки и колонки
    таблицы меняются местами (проверено на альбомном листе), такую страницу
    читает MinerU.
    """
    from core.providers.text_layer import open_pdf

    document = open_pdf(data)
    if document is None:
        return None
    found: Dict[int, List[Tuple[List[float], List[List[str]]]]] = {}
    try:
        for page_no in pages:
            page = document[page_no - 1]
            if not hasattr(page, "find_tables") or int(getattr(page, "rotation", 0) or 0) % 360:
                return None
            try:
                # Только линейная сетка: таблицу без линий по выравниванию
                # текста PyMuPDF угадывает хуже, чем MinerU, и здесь её нет.
                tables = page.find_tables(strategy="lines").tables
            except Exception as exc:  # noqa: BLE001 — страница без таблиц, а не отказ уровня
                logger.debug("Таблицы стр. %d не найдены: %s", page_no, exc)
                continue
            width, height = float(page.rect.width), float(page.rect.height)
            for table in tables:
                rows = [[_cell(cell) for cell in row] for row in (table.extract() or [])]
                rows = [row for row in rows if any(row)]
                if len(rows) < 2 or max(len(row) for row in rows) < 2:
                    # Одна строка или одна колонка — рамка вокруг текста, не таблица.
                    continue
                x0, y0, x1, y1 = table.bbox
                bbox = [x0 / width, y0 / height, x1 / width, y1 / height]
                found.setdefault(page_no, []).append((bbox, rows))
    finally:
        document.close()
    return found


def _cell(value: Optional[str]) -> str:
    return " ".join((value or "").split())


def table_block(page: int, bbox: List[float], rows: List[List[str]], method: str) -> ParsedBlock:
    """Блок таблицы в том же виде, что у DOCX и XLSX: первая строка — шапка."""
    return ParsedBlock(
        type="table", page=page, bbox=[round(v, 4) for v in bbox],
        table_data={"headers": rows[0], "rows": rows[1:], "total_row": None},
        confidence=1.0, method=method,
    )


def inside(line_bbox: Sequence[float], table_bbox: Sequence[float]) -> bool:
    """Центр строки слоя внутри рамки таблицы — строка уже в ячейках."""
    cx = (line_bbox[0] + line_bbox[2]) / 2
    cy = (line_bbox[1] + line_bbox[3]) / 2
    return table_bbox[0] <= cx <= table_bbox[2] and table_bbox[1] <= cy <= table_bbox[3]
