"""
Маршрут по текстовому слою: «цифровой» PDF без MinerU (`LADDER_TEXT_LAYER_ROUTE`).

Зачем. Загрузка большого архива упирается в видеокарту, а немалая часть
PDF — документы, сохранённые из текстового редактора или САПР: текст лежит
в файле целиком. Простой такой документ лестница и так заканчивает на
уровне 2. Но стоит на странице появиться рамке таблицы (`_looks_structured`),
жанр становится `mixed`, слой получает штраф за структурную неполноту, и
документ уходит в MinerU — только ради таблицы, сетка которой лежит в том же
файле векторными линиями. Здесь такие таблицы собираются из самого файла
(PyMuPDF `find_tables`), текст вне таблиц — из слоя, как на уровне 2.

Решение принимается по каждой странице (`analyse_page`), а документ идёт по
слою, только если все его страницы — текстовые или пустые. Разбор части
страниц через MinerU и сшивка с остальными здесь не делаются: уровень 5,
сверка со слоем и чертёжная ветка работают с документом целиком, и
постраничная сшивка затронула бы их все. Поэтому одна страница для MinerU —
и весь документ идёт прежним путём.

Страница уходит в MinerU (в сомнении — тоже в MinerU):

* повёрнута (/Rotate): `find_tables` отдаёт там сетку в неповёрнутой
  системе, строки и колонки меняются местами;
* крупнее A3, или её считает чертежом прежний детектор (`vector_drawing`);
* на ней есть картинка не меньше `LADDER_TEXT_LAYER_ROUTE_IMAGE_SHARE`
  страницы или со стороной от `LADDER_TEXT_LAYER_ROUTE_IMAGE_PX` пикселей —
  в такой картинке может быть текст (штамп электронной подписи, печать),
  которого слой не видит;
* это скан (нет текста или только наложенная надпись), а не пустой лист;
* признаки чертежа вне таблиц, основной надписи и полей подшивки:
  наклонные отрезки и кривые (штриховка, окружности, выноски), короткие
  отрезки вне таблиц, повёрнутый текст, размерные надписи (Ø, ±, R5,
  M12x1,5, 45°, H7/f7, отдельные числа короткой строкой). Сильный признак
  отправляет страницу в MinerU всегда; слабый — если текста на странице
  мало (страница не текстовая).

Рамка формата и основная надпись сами по себе чертежом не делают: у
текстовых документов по ГОСТ 2.105 они тоже есть. Решает содержимое листа.

Флаг выключен — модуль ничего не делает, уровень 2 прежний.
"""

from __future__ import annotations

import logging
import math
import re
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

ROUTE_TEXT = "text"
ROUTE_BLANK = "blank"
ROUTE_MINERU = "mineru"

# Длинная сторона A3 — 420 мм, 1191 пт; запас на поля печати и округление.
_MAX_PAGE_SIDE_PT = 1250.0

# Пустая страница: векторных путей не больше этого (колонтитульная линейка,
# пара отрезков).
_BLANK_MAX_PATHS = 20

# Зона основной надписи в пунктах от правого нижнего угла (185 × 55 мм по
# ГОСТ 2.104 с запасом) и полоса полей подшивки слева (графы «Инв. № подл.»,
# «Подп. и дата» — повёрнутый текст, который у текстового документа тоже есть).
_TITLE_BLOCK_W_PT = 540.0
_TITLE_BLOCK_H_PT = 170.0
_BINDING_STRIP_SHARE = 0.12

# Таблица шире и выше этой доли страницы — это рамка формата с графами, а
# не таблица: текст листа оказался бы в одной ячейке.
_FRAME_TABLE_SHARE = 0.85

# Отрезок длиннее этой доли стороны листа — рамка, линейка, граница
# колонтитула; в плотности графики не считается.
_LONG_SEGMENT_SHARE = 0.5
# Короткий отрезок — короче этой доли диагонали листа.
_SHORT_SEGMENT_SHARE = 0.03
# Отклонение от горизонтали или вертикали, после которого отрезок наклонный.
_ORTHO_TOLERANCE_DEG = 2.0

# Пороги признаков чертежа: (сильный, слабый).
_SLANTED = (30, 8)          # наклонные отрезки и кривые
_SHORT_ORTHO = (40, 15)     # короткие прямые отрезки вне таблиц
_DIM_LINES = (4, 2)         # строки — одна размерная надпись или число
_DIM_TOKENS = (6, 3)        # размерные обозначения в тексте листа
_ROTATED = (3, 1)           # повёрнутые строки вне полей подшивки

# Страница текстовая, если вне таблиц и штампа на ней столько символов.
_TEXT_DOMINANT_CHARS = 600

# Размерные обозначения: диаметр, допуск, радиус, резьба, угол, посадка,
# размер «A×B».
_DIM_TOKEN = re.compile(
    r"[Ø⌀]\s?\d"
    r"|±\s?\d"
    r"|(?<![\w])R\s?\d+(?:[.,]\d+)?(?![\w])"
    r"|(?<![\w])[MМ]\d{1,3}(?:\s?[xх×]\s?\d+(?:[.,]\d+)?)?(?![\w])"
    r"|\d+(?:[.,]\d+)?\s?°"
    r"|(?<![\w])[A-HJ-ZА-Я]{1,2}\d{1,2}\s?/\s?[a-hj-zа-я]{1,2}\d{1,2}(?![\w])"
    r"|\d\s?[×]\s?\d"
)
# Строка, вся состоящая из размера или числа: «Ø20», «R5», «120±0,5», «45°».
_DIM_LINE = re.compile(r"^[\dØ⌀±RМMxх×°.,/\-+()\sHhfgjksJKS*]{1,16}$")


@dataclass
class PageVerdict:
    """Решение по странице и признаки, по которым оно принято."""

    page: int
    route: str
    reason: str = ""
    # Есть признаки чертежа (сильные или слабые): такая страница по слою не идёт.
    drawing_signal: bool = False
    signals: Dict[str, Any] = field(default_factory=dict)
    # На странице есть то, чего слой не прочтёт (чертёж, картинка, скан).
    # Повёрнутая текстовая страница в MinerU идёт только ради таблиц, и
    # прежний уровень 2 читает её текст целиком.
    needs_layout: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "page": self.page, "route": self.route, "reason": self.reason,
            "drawing_signal": self.drawing_signal, "needs_layout": self.needs_layout,
            "signals": dict(self.signals),
        }


@dataclass
class RouteVerdict:
    """Решение по документу: по слою только если все страницы текст или пусты."""

    eligible: bool
    reason: str = ""
    pages: List[PageVerdict] = field(default_factory=list)
    # Таблицы с линейной сеткой: страница -> [(рамка в долях страницы, строки)].
    tables: Dict[int, List[Tuple[List[float], List[List[str]]]]] = field(default_factory=dict)
    # Постраничный маршрут: текст штампов и подписей страниц по слою,
    # прочитанный OCR по вырезу картинки (страница -> блоки).
    image_blocks: Dict[int, List[ParsedBlock]] = field(default_factory=dict)

    @property
    def text_pages(self) -> List[int]:
        return [p.page for p in self.pages if p.route == ROUTE_TEXT]

    @property
    def blank_pages(self) -> List[int]:
        return [p.page for p in self.pages if p.route == ROUTE_BLANK]

    @property
    def mineru_pages(self) -> List[int]:
        return [p.page for p in self.pages if p.route == ROUTE_MINERU]

    @property
    def needs_layout(self) -> bool:
        return any(p.needs_layout for p in self.pages)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "eligible": self.eligible,
            "reason": self.reason,
            "pages": [p.as_dict() for p in self.pages],
        }


def enabled() -> bool:
    return bool(settings.LADDER_TEXT_LAYER_ROUTE)


def verdict(context: DocumentContext) -> RouteVerdict:
    """
    Годится ли документ для маршрута по текстовому слою. Флаг не проверяет:
    отчёт оператора (`tools/textlayer_route_report.py`) зовёт его и без флага.
    Решение запоминается на контексте — документ разбирается один раз.
    """
    classification = context.classification
    if classification.source != SOURCE_VECTOR_TEXT:
        return RouteVerdict(False, f"источник {classification.source}")
    if classification.genre not in (GENRE_TEXT, GENRE_MIXED):
        return RouteVerdict(False, f"жанр {classification.genre}")
    return analyse(context, context.drawing_verdicts)


def analyse(context: DocumentContext, drawing: Optional[Dict[int, Any]]) -> RouteVerdict:
    """
    Постраничный разбор документа без классификации: его зовёт и сама
    классификация (`context._classify_pdf`), поэтому жанр здесь не читается.
    Результат запоминается на контексте.
    """
    cached = getattr(context, "_text_layer_route", None)
    if cached is not None:
        return cached
    if drawing is None:
        # Вердикты чертежей снимает классификация; без них зона штампа и
        # прежний детектор были бы не видны.
        context.classification
        cached = getattr(context, "_text_layer_route", None)
        if cached is not None:
            return cached
        drawing = context.drawing_verdicts
    result = _analyse(context, drawing or {})
    try:
        context._text_layer_route = result
    except AttributeError:  # pragma: no cover — чужой контекст без атрибутов
        pass
    return result


def _analyse(context: DocumentContext, drawing: Dict[int, Any]) -> RouteVerdict:
    layer = context.text_layer
    if layer is None or not layer.page_count:
        return RouteVerdict(False, "нет текстового слоя")
    pages = context.source_page_count or layer.page_count
    if pages != layer.page_count:
        return RouteVerdict(False, "число страниц слоя и файла разное")

    from core.providers.text_layer import open_pdf

    document = open_pdf(context.data)
    if document is None:
        return RouteVerdict(False, "файл не открылся")
    verdicts: List[PageVerdict] = []
    tables: Dict[int, List[Tuple[List[float], List[List[str]]]]] = {}
    image_blocks: Dict[int, List[ParsedBlock]] = {}
    paged = bool(settings.LADDER_PAGE_ROUTE)
    try:
        repeated = _repeated_images(document, pages) if paged else None
        for page_no in range(1, pages + 1):
            try:
                page_verdict, page_tables = analyse_page(
                    document[page_no - 1], page_no, layer, drawing.get(page_no), repeated)
                stamps = page_verdict.signals.get("stamps") if page_verdict.route == ROUTE_TEXT else None
                if paged and stamps:
                    try:
                        image_blocks[page_no] = _stamp_blocks(document[page_no - 1], page_no, stamps)
                        page_verdict.signals["stamp_ocr"] = "ok"
                    except Exception as exc:  # noqa: BLE001 — штамп не прочитан: страница в MinerU
                        logger.warning("OCR штампа стр. %d не удался: %s", page_no, exc)
                        page_verdict.signals["stamp_ocr"] = "failed"
                        page_verdict, page_tables = PageVerdict(
                            page_no, ROUTE_MINERU, "штамп не распознан", False,
                            page_verdict.signals, needs_layout=True), []
            except Exception as exc:  # noqa: BLE001 — непонятная страница идёт в MinerU
                page_verdict, page_tables = PageVerdict(
                    page_no, ROUTE_MINERU, f"страница не разобрана: {type(exc).__name__}",
                    needs_layout=True), []
            verdicts.append(page_verdict)
            if page_tables:
                tables[page_no] = page_tables
    finally:
        document.close()

    to_mineru = [v for v in verdicts if v.route == ROUTE_MINERU]
    if to_mineru:
        first = to_mineru[0]
        return RouteVerdict(
            False, f"стр. {first.page}: {first.reason}"
            + (f" (и ещё {len(to_mineru) - 1} стр.)" if len(to_mineru) > 1 else ""),
            # Таблицы текстовых страниц нужны и здесь: их читает
            # постраничный маршрут (`page_route`).
            verdicts, tables, image_blocks,
        )
    if not any(v.route == ROUTE_TEXT for v in verdicts):
        return RouteVerdict(False, "ни одной страницы с текстом", verdicts)
    return RouteVerdict(True, "", verdicts, tables, image_blocks)


# ===========================================================================
# Страница
# ===========================================================================

def analyse_page(page: Any, page_no: int, layer: Any, drawing: Any = None,
                 repeated: Optional[set] = None) -> Tuple[PageVerdict, list]:
    """Решение по одной странице и её таблицы (если страница идёт по слою)."""
    width, height = float(page.rect.width), float(page.rect.height)
    signals: Dict[str, Any] = {"size_pt": [round(width), round(height)]}

    def mineru(reason: str, drawing_signal: bool = False, needs_layout: bool = True) -> Tuple[PageVerdict, list]:
        return PageVerdict(page_no, ROUTE_MINERU, reason, drawing_signal, signals, needs_layout), []

    if int(getattr(page, "rotation", 0) or 0) % 360:
        return mineru("страница повёрнута", needs_layout=False)
    if max(width, height) > _MAX_PAGE_SIDE_PT:
        return mineru("формат крупнее A3", drawing_signal=True)

    paged = bool(settings.LADDER_PAGE_ROUTE)
    image = _largest_image(page, width * height)
    signals["image_share"], signals["image_px"] = image
    if paged:
        # Постраничный маршрут: логотипы, повторённые по документу, и
        # мелкие украшения не в счёт; штамп и подпись читаются OCR по
        # вырезу (`_stamp_blocks`), остальное — MinerU.
        blocking = _sort_images(page, width, height, layer.lines(page_no), repeated or set(), signals)
        if blocking:
            return mineru(blocking)
    elif image_over_limit(signals):
        return mineru("картинка, в которой может быть текст")

    drawings = page.get_drawings()
    chars = layer.char_count(page_no)
    signals["chars"] = chars
    if layer.overlay_only(page_no):
        return mineru("скан с наложенной надписью")
    if chars <= 0:
        if image[0] > 0 or len(drawings) > _BLANK_MAX_PATHS:
            return mineru("без текста, но с графикой", drawing_signal=len(drawings) > _BLANK_MAX_PATHS)
        return PageVerdict(page_no, ROUTE_BLANK, "пустая", False, signals), []

    cells: List[Tuple[List[float], List[List[float]]]] = []
    tables = _tables(page, width, height, cells)
    boxes = [box for box, _ in tables]
    drawing_signals = (getattr(drawing, "signals", None) or {}) if drawing is not None else {}
    if paged:
        # Постраничный маршрут: зона штампа исключается только при рамке
        # формата. Три линии в правом нижнем углу давал и сам эскиз — и его
        # отрезки выпадали из счёта (выборка оператора 03.12).
        framed = bool(drawing_signals.get("format_frame"))
    else:
        framed = bool(drawing_signals.get("format_frame")
                      or int(drawing_signals.get("title_block_lines") or 0) >= 3)
    signals["frame"] = framed
    signals["tables"] = len(tables)

    def excluded(x: float, y: float, slanted: bool = False) -> bool:
        """Точка в долях страницы внутри таблицы или основной надписи."""
        if any(b[0] - 0.003 <= x <= b[2] + 0.003 and b[1] - 0.003 <= y <= b[3] + 0.003 for b in boxes):
            return True
        if slanted and paged:
            # Наклонных отрезков и кривых в сетке штампа нет: в его зоне это
            # графика листа, и при постраничном маршруте она считается.
            return False
        return framed and x >= 1 - _TITLE_BLOCK_W_PT / width and y >= 1 - _TITLE_BLOCK_H_PT / height

    geometry = _geometry(drawings, width, height, excluded)
    signals.update(geometry)
    text = _text_signals(layer.lines(page_no), excluded)
    signals.update(text)

    strong, weak = drawing_signal_names(signals)
    if strong:
        return mineru("признак чертежа: " + ", ".join(strong), drawing_signal=True)
    if weak and settings.LADDER_PAGE_ROUTE:
        # Постраничный маршрут: любой признак чертежа — MinerU, сколько бы
        # текста ни было. Правило «слабый признак, но текст преобладает»
        # пропускало в слой листы с чертежом (выборка оператора 03.12).
        return mineru("признак чертежа (слабый): " + ", ".join(weak), drawing_signal=True)
    if weak and text["free_chars"] < _TEXT_DOMINANT_CHARS:
        return mineru("не уверен, текста мало: " + ", ".join(weak), drawing_signal=True)
    if drawing is not None and getattr(drawing, "is_drawing", False):
        # Прежний детектор считает лист чертежом. Его балл набирают и рамка
        # с основной надписью, которые есть у текстовых документов по
        # ГОСТ 2.105. Текстом такой лист признаётся, только если на нём нет
        # ни одного, даже слабого, признака чертежа и текст преобладает.
        signals["drawing_score"] = getattr(drawing, "score", None)
        if weak or text["free_chars"] < _TEXT_DOMINANT_CHARS:
            return mineru("детектор чертежей", drawing_signal=True)
        if settings.LADDER_PAGE_ROUTE:
            # Постраничный маршрут: такой лист из слоя не получит ни блока
            # чертежа, ни полей `_apply_vector_drawings` разбора MinerU.
            # Отдать его MinerU ценой одной страницы дешевле, чем потерять.
            return mineru("детектор чертежей", drawing_signal=True)
    if settings.LADDER_PAGE_ROUTE:
        # Постраничный маршрут: таблицы и формулы слой с find_tables читает
        # хуже MinerU (замер оператора 03.12 — потеря слов на таких
        # страницах). Документ здесь всё равно делится, и такая страница
        # уходит в MinerU; в сомнении — тоже.
        if tables:
            # Таблица из файла годится, только если весь её текст попал в
            # ячейки: строка мимо ячеек выпала бы из выдачи.
            if not _tables_complete(page, cells):
                return mineru("таблица не вся в ячейках", needs_layout=True)
        elif _ruled_grid(drawings):
            return mineru("сетка линий без таблицы", needs_layout=True)
        formula = _formula_signals(page)
        if formula:
            signals["formula"] = formula
            return mineru("формула", needs_layout=True)
    if weak:
        signals["weak"] = weak
    return PageVerdict(page_no, ROUTE_TEXT, "текст", bool(weak), signals), tables


_SIGNAL_CHECKS = (
    ("наклонные отрезки и кривые", "slanted", _SLANTED),
    ("короткие отрезки вне таблиц", "short_ortho", _SHORT_ORTHO),
    ("размерные надписи отдельными строками", "dim_lines", _DIM_LINES),
    ("размерные обозначения", "dim_tokens", _DIM_TOKENS),
    ("повёрнутый текст", "rotated_lines", _ROTATED),
)

# Постраничный маршрут: картинка больше значка уходит в MinerU — он
# распознаёт текст внутри картинки, слой его теряет (39 % слов, 03.12).
_PAGE_ROUTE_IMAGE_PX = 64


def drawing_signal_names(signals: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """
    Признаки чертежа страницы: (сильные, слабые). Одна функция на маршрут и
    на отчёт оператора (`tools/textlayer_route_report.py`): проверка
    отчёта не может разойтись с решением маршрута.
    """
    strong = [name for name, key, (hard, _) in _SIGNAL_CHECKS if (signals.get(key) or 0) >= hard]
    weak = [name for name, key, (_, soft) in _SIGNAL_CHECKS if (signals.get(key) or 0) >= soft]
    return strong, weak


def image_over_limit(signals: Dict[str, Any]) -> bool:
    """Картинка, в которой может быть текст: страница не идёт по слою."""
    share = signals.get("image_share") or 0.0
    pixels = signals.get("image_px") or 0
    if share >= float(settings.LADDER_TEXT_LAYER_ROUTE_IMAGE_SHARE):
        return True
    limit = _PAGE_ROUTE_IMAGE_PX if settings.LADDER_PAGE_ROUTE else int(settings.LADDER_TEXT_LAYER_ROUTE_IMAGE_PX)
    return pixels > limit if settings.LADDER_PAGE_ROUTE else pixels >= limit


def page_route_unsafe(signals: Dict[str, Any]) -> bool:
    """
    Страница не должна идти по слою при постраничном маршруте: любой
    признак чертежа, крупный формат, картинка больше значка, лист, который
    прежний детектор счёл чертежом. Проверка отчёта; маршрут решает так же.
    """
    strong, weak = drawing_signal_names(signals)
    share = signals.get("image_share") or 0.0
    pixels = signals.get("image_px") or 0
    size = max(signals.get("size_pt") or [0]) > _MAX_PAGE_SIDE_PT
    return bool(strong or weak or size or signals.get("drawing_score") is not None
                or share >= float(settings.LADDER_TEXT_LAYER_ROUTE_IMAGE_SHARE)
                or pixels > _PAGE_ROUTE_IMAGE_PX)


# ===========================================================================
# Постраничный маршрут: картинки, штампы, полнота таблиц
# ===========================================================================

# Картинка на стольких страницах документа (или на такой доле) — логотип
# или графика колонтитула: текста документа в ней нет.
_REPEATED_MIN_PAGES = 3
_REPEATED_MIN_SHARE = 0.3
# Штамп или подпись: меньше этой доли страницы и не под текстом слоя.
_STAMP_MAX_SHARE = 0.15
_STAMP_OCR_DPI = 300
_STAMP_OCR_TIMEOUT_S = 30
IMAGE_OCR_METHOD = "image_ocr"


def _image_keys(info: Dict[str, Any]) -> List[Tuple[str, str]]:
    keys = []
    if info.get("xref"):
        keys.append(("xref", str(info["xref"])))
    if info.get("digest"):
        keys.append(("digest", bytes(info["digest"]).hex()))
    return keys


def _repeated_images(document: Any, pages: int) -> set:
    """Ключи картинок (xref или хеш), повторённых на многих страницах."""
    seen: Dict[Tuple[str, str], int] = {}
    for index in range(pages):
        try:
            infos = document[index].get_image_info(hashes=True, xrefs=True)
        except Exception:  # noqa: BLE001 — не прочитали: повторов на странице нет
            continue
        for key in {key for info in infos for key in _image_keys(info)}:
            seen[key] = seen.get(key, 0) + 1
    return {key for key, count in seen.items()
            if count >= _REPEATED_MIN_PAGES or (count >= 2 and count >= _REPEATED_MIN_SHARE * pages)}


def _sort_images(page: Any, width: float, height: float, lines: Sequence[Any],
                 repeated: set, signals: Dict[str, Any]) -> str:
    """
    Картинки страницы при постраничном маршруте. Пишет в `signals` счёт
    повторённых, мелких и штампов (`stamps` — рамки в долях страницы);
    `image_share`/`image_px` — по картинкам, которые не пропущены. Возвращает
    причину для MinerU или пустую строку.
    """
    try:
        infos = page.get_image_info(hashes=True, xrefs=True)
    except Exception:  # noqa: BLE001 — не прочитали картинки: в сомнении MinerU
        return "картинки не прочитаны"
    area = width * height
    counts = {"images_repeated": 0, "images_decorative": 0}
    stamps: List[List[float]] = []
    reason = ""
    top_share, top_px = 0.0, 0
    for info in infos:
        x0, y0, x1, y1 = info.get("bbox") or (0, 0, 0, 0)
        share = abs((x1 - x0) * (y1 - y0)) / area if area else 1.0
        w_px, h_px = int(info.get("width") or 0), int(info.get("height") or 0)
        if repeated and any(key in repeated for key in _image_keys(info)):
            counts["images_repeated"] += 1
            continue
        if min(w_px, h_px) < _PAGE_ROUTE_IMAGE_PX or share < float(settings.LADDER_TEXT_LAYER_ROUTE_IMAGE_SHARE):
            counts["images_decorative"] += 1
            continue
        box = [max(0.0, x0 / width), max(0.0, y0 / height), min(1.0, x1 / width), min(1.0, y1 / height)]
        if share >= _STAMP_MAX_SHARE:
            reason = reason or "картинка крупнее штампа"
        elif any(_overlaps(line.bbox, box) for line in lines):
            reason = reason or "картинка под текстом"
        else:
            stamps.append([round(v, 4) for v in box])
            continue
        top_share, top_px = max(top_share, round(min(1.0, share), 4)), max(top_px, w_px, h_px)
    signals.update(counts)
    signals["image_share"], signals["image_px"] = top_share, top_px
    if stamps:
        signals["stamps"] = stamps
    return reason


def _overlaps(a: Sequence[float], b: Sequence[float]) -> bool:
    """Рамки в долях страницы пересекаются (касание краем не в счёт)."""
    eps = 0.001
    return a[0] < b[2] - eps and b[0] < a[2] - eps and a[1] < b[3] - eps and b[1] < a[3] - eps


def _tables_complete(page: Any, cells: Sequence[Tuple[List[float], List[List[float]]]]) -> bool:
    """Каждая строчка текста с центром в рамке таблицы лежит в её ячейке."""
    try:
        spans = [span for block in page.get_text("dict").get("blocks", ())
                 for line in block.get("lines", ()) for span in line.get("spans", ())
                 if (span.get("text") or "").strip()]
    except Exception:  # noqa: BLE001 — не прочитали: в сомнении MinerU
        return False
    for bbox, table_cells in cells:
        if not table_cells:
            return False
        for span in spans:
            x0, y0, x1, y1 = span["bbox"]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if not (bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]):
                continue
            if not any(c[0] <= cx <= c[2] and c[1] <= cy <= c[3] for c in table_cells):
                return False
    return True


def _crop_ocr(image: Any) -> str:
    """
    Текст выреза: Tesseract с моделями OCR конвейера (каталог ГОСТ,
    `ocr_model`). Сбой и таймаут — исключение: страница уйдёт в MinerU.
    """
    import pytesseract

    from core.providers import ocr_model

    return pytesseract.image_to_string(
        image, lang=ocr_model.languages("rus+eng"),
        config=f"--psm 6{ocr_model.tessdata_option()}", timeout=_STAMP_OCR_TIMEOUT_S,
    )


def _stamp_blocks(page: Any, page_no: int, stamps: Sequence[Sequence[float]]) -> List[ParsedBlock]:
    """Блоки текста штампов и подписей страницы, по блоку на картинку."""
    import fitz
    from PIL import Image

    width, height = float(page.rect.width), float(page.rect.height)
    blocks: List[ParsedBlock] = []
    for box in stamps:
        clip = fitz.Rect(box[0] * width, box[1] * height, box[2] * width, box[3] * height)
        pix = page.get_pixmap(clip=clip, dpi=_STAMP_OCR_DPI, alpha=False)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        text = " ".join((_crop_ocr(image) or "").split())
        if text:
            blocks.append(ParsedBlock(
                type="text", text=text, page=page_no, bbox=list(box),
                confidence=0.5, confidence_known=False, is_fallback=True, method=IMAGE_OCR_METHOD,
            ))
    return blocks


# Признаки формулы (только для LADDER_PAGE_ROUTE).
_MATH_FONTS = ("math", "symbol", "cmmi", "cmsy", "cmex", "stix", "mt extra", "mtextra", "euclid")
_MATH_SYMBOLS = set("∑√∫≤≥±×÷∞≈≠∂∆Δπµμ") | set("αβγδεζηθλνξρστφχψω")
_MATH_MIN_SYMBOLS = 3
_SCRIPT_MIN_SPANS = 3
_SCRIPT_SIZE_SHARE = 0.75
# Сдвиг базовой линии индекса — доля основного кегля строки.
_SCRIPT_SHIFT_SHARE = 0.15
# Сетка таблицы: столько горизонтальных и вертикальных отрезков, пересекающих
# отрезки другого направления.
_GRID_MIN_LINES = 3


def _ruled_grid(drawings: Sequence[Dict[str, Any]]) -> bool:
    """Есть ли на странице сетка: ≥3 горизонтальных и ≥3 вертикальных пересекающихся отрезка."""
    horizontal, vertical = [], []
    for path in drawings:
        for item in path.get("items") or ():
            if item[0] == "l":
                pairs = [(item[1], item[2])]
            elif item[0] == "re":
                r = item[1]
                if r.width < 1.0 and r.height < 1.0:
                    continue
                if r.height < 2.0 or r.width < 2.0:
                    # Тонкий прямоугольник — это линия таблицы, нарисованная заливкой.
                    pairs = [((r.x0, (r.y0 + r.y1) / 2), (r.x1, (r.y0 + r.y1) / 2))] if r.height < 2.0                         else [(((r.x0 + r.x1) / 2, r.y0), ((r.x0 + r.x1) / 2, r.y1))]
                else:
                    pairs = [((r.x0, r.y0), (r.x1, r.y0)), ((r.x1, r.y0), (r.x1, r.y1)),
                             ((r.x1, r.y1), (r.x0, r.y1)), ((r.x0, r.y1), (r.x0, r.y0))]
            else:
                continue
            for a, b in pairs:
                ax, ay = (a.x, a.y) if hasattr(a, "x") else a
                bx, by = (b.x, b.y) if hasattr(b, "x") else b
                if abs(ay - by) <= 1.0 and abs(ax - bx) >= 5.0:
                    horizontal.append((min(ax, bx), max(ax, bx), ay))
                elif abs(ax - bx) <= 1.0 and abs(ay - by) >= 5.0:
                    vertical.append((min(ay, by), max(ay, by), ax))
    if len(horizontal) < _GRID_MIN_LINES or len(vertical) < _GRID_MIN_LINES:
        return False

    def crosses(h, v) -> bool:
        return h[0] - 1.5 <= v[2] <= h[1] + 1.5 and v[0] - 1.5 <= h[2] <= v[1] + 1.5

    h_cross = sum(1 for h in horizontal if any(crosses(h, v) for v in vertical))
    v_cross = sum(1 for v in vertical if any(crosses(h, v) for h in horizontal))
    return h_cross >= _GRID_MIN_LINES and v_cross >= _GRID_MIN_LINES


def _formula_signals(page: Any) -> Optional[Dict[str, int]]:
    """Признаки формулы на странице или None: математический шрифт, символы, индексы."""
    try:
        raw = page.get_text("dict")
    except Exception:  # noqa: BLE001 — страницу не прочитали: в сомнении — формула
        return {"unreadable": 1}
    math_font = symbols = scripts = 0
    for block in raw.get("blocks") or ():
        for line in block.get("lines") or ():
            spans = [s for s in line.get("spans") or () if (s.get("text") or "").strip()]
            if not spans:
                continue
            main = max(spans, key=lambda s: len(s.get("text") or ""))
            size = float(main.get("size") or 0.0)
            base = (main.get("origin") or (0.0, 0.0))[1]
            for span in spans:
                text = span.get("text") or ""
                font = str(span.get("font") or "").lower()
                if any(name in font for name in _MATH_FONTS):
                    math_font += 1
                symbols += sum(1 for ch in text if ch in _MATH_SYMBOLS)
                small = size and float(span.get("size") or 0.0) < size * _SCRIPT_SIZE_SHARE
                shift = abs((span.get("origin") or (0.0, base))[1] - base)
                if small and shift >= size * _SCRIPT_SHIFT_SHARE:
                    scripts += 1
    found = {}
    if math_font:
        found["math_font_spans"] = math_font
    if symbols >= _MATH_MIN_SYMBOLS:
        found["math_symbols"] = symbols
    if scripts >= _SCRIPT_MIN_SPANS:
        found["script_spans"] = scripts
    return found or None


def _largest_image(page: Any, area: float) -> Tuple[float, int]:
    """Доля страницы под самой большой картинкой и её большая сторона в пикселях."""
    share, pixels = 0.0, 0
    try:
        infos = page.get_image_info()
    except Exception:  # noqa: BLE001 — не прочитали картинки: считаем, что они есть
        return 1.0, 0
    for info in infos:
        bbox = info.get("bbox")
        if bbox and area:
            x0, y0, x1, y1 = bbox
            share = max(share, abs((x1 - x0) * (y1 - y0)) / area)
        pixels = max(pixels, int(info.get("width") or 0), int(info.get("height") or 0))
    return round(min(1.0, share), 4), pixels


def _geometry(drawings: Sequence[Dict[str, Any]], width: float, height: float, excluded) -> Dict[str, int]:
    """Наклонные отрезки, кривые и короткие прямые отрезки вне таблиц и штампа."""
    diagonal = math.hypot(width, height)
    slanted = short = 0
    for path in drawings:
        for item in path.get("items") or ():
            op = item[0]
            if op == "c":
                start, end = item[1], item[-1]
                if not excluded((start.x + end.x) / 2 / width, (start.y + end.y) / 2 / height, True):
                    slanted += 1
                continue
            if op == "l":
                segments = [(item[1], item[2])]
            elif op == "re":
                r = item[1]
                if r.width < 1.0 and r.height < 1.0:
                    continue
                segments = [((r.x0, r.y0), (r.x1, r.y0)), ((r.x1, r.y0), (r.x1, r.y1)),
                            ((r.x1, r.y1), (r.x0, r.y1)), ((r.x0, r.y1), (r.x0, r.y0))]
            elif op == "qu":
                q = item[1]
                segments = [(q.ul, q.ur), (q.ur, q.lr), (q.lr, q.ll), (q.ll, q.ul)]
            else:
                continue
            for a, b in segments:
                ax, ay = (a.x, a.y) if hasattr(a, "x") else a
                bx, by = (b.x, b.y) if hasattr(b, "x") else b
                dx, dy = bx - ax, by - ay
                length = math.hypot(dx, dy)
                if length < 1.0:
                    continue
                angle = math.degrees(math.atan2(abs(dy), abs(dx)))
                ortho = angle <= _ORTHO_TOLERANCE_DEG or angle >= 90 - _ORTHO_TOLERANCE_DEG
                if excluded((ax + bx) / 2 / width, (ay + by) / 2 / height, not ortho):
                    continue
                if not ortho:
                    slanted += 1
                elif (abs(dx) >= width * _LONG_SEGMENT_SHARE
                      or abs(dy) >= height * _LONG_SEGMENT_SHARE):
                    continue
                elif length < diagonal * _SHORT_SEGMENT_SHARE:
                    short += 1
    return {"slanted": slanted, "short_ortho": short}


def _text_signals(lines: Sequence[Any], excluded) -> Dict[str, int]:
    """Размерные надписи, повёрнутый текст и объём текста вне таблиц и штампа."""
    dim_lines = dim_tokens = rotated = free = 0
    for line in lines:
        cx, cy = line.center
        if excluded(cx, cy):
            continue
        text = " ".join((line.text or "").split())
        if not text:
            continue
        free += line.char_count()
        dim_tokens += len(_DIM_TOKEN.findall(text))
        if _DIM_LINE.match(text) and any(ch.isdigit() for ch in text):
            dim_lines += 1
        if line.is_rotated and cx > _BINDING_STRIP_SHARE:
            rotated += 1
    return {"dim_lines": dim_lines, "dim_tokens": dim_tokens,
            "rotated_lines": rotated, "free_chars": free}


# ===========================================================================
# Таблицы из векторной сетки
# ===========================================================================

def _tables(page: Any, width: float, height: float,
            cells: Optional[list] = None) -> List[Tuple[List[float], List[List[str]]]]:
    """
    Таблицы с линейной сеткой: [(рамка в долях страницы, строки)]. В
    `cells`, если передан, — (рамка, ячейки) каждой таблицы в пунктах.
    """
    if not hasattr(page, "find_tables"):
        return []
    try:
        # Только линейная сетка: таблицу без линий по выравниванию текста
        # PyMuPDF угадывает хуже, чем MinerU, и здесь её нет.
        found = page.find_tables(strategy="lines").tables
    except Exception as exc:  # noqa: BLE001 — страница без таблиц, а не отказ уровня
        logger.debug("Таблицы стр. не найдены: %s", exc)
        return []
    tables = []
    for table in found:
        rows = [[_cell(cell) for cell in row] for row in (table.extract() or [])]
        rows = [row for row in rows if any(row)]
        if len(rows) < 2 or max(len(row) for row in rows) < 2:
            # Одна строка или одна колонка — рамка вокруг текста, не таблица.
            continue
        x0, y0, x1, y1 = table.bbox
        bbox = [x0 / width, y0 / height, x1 / width, y1 / height]
        if (bbox[2] - bbox[0]) > _FRAME_TABLE_SHARE and (bbox[3] - bbox[1]) > _FRAME_TABLE_SHARE:
            continue
        tables.append((bbox, rows))
        if cells is not None:
            cells.append((list(table.bbox), [list(c) for c in (table.cells or ()) if c]))
    return tables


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
