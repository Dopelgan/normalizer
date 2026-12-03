"""
Классификация документа до разбора и общий контекст для стратегий.

Лестница выбирает самую дешёвую применимую стратегию, а значит должна
что-то знать о документе ещё до того, как он разобран. Знание это дешёвое
и берётся из самого файла: есть ли исходник системы проектирования, есть
ли текстовый слой, чертёж это или таблица, годится ли растр без
восстановления.

Контекст читает файл один раз и раздаёт байты всем стратегиям: иначе
каждый уровень лестницы выкачивал бы его заново.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from core import filetypes
from core.config import settings
from core.providers import raster_drawing
from core.providers.storage import StorageProvider, StorageProviderFactory
from core.providers.text_layer import TextLayer, extract_text_layer

logger = logging.getLogger(__name__)

# КЛ-1: по источнику.
SOURCE_CAD = "cad_source"          # есть исходник системы проектирования
SOURCE_VECTOR_TEXT = "vector_text"  # векторный документ с текстовым слоем
SOURCE_NATIVE = "native"            # формат с извлекаемым содержимым (docx, xlsx, txt)
SOURCE_RASTER = "raster_only"       # только растр

# КЛ-2: по роду документа.
GENRE_DRAWING = "drawing"
GENRE_SPREADSHEET = "spreadsheet"
GENRE_TEXT = "text"
GENRE_MIXED = "mixed"
GENRE_UNKNOWN = "unknown"

# Ниже этой оценки растр считается требующим восстановления (КЛ-3).
RESTORATION_THRESHOLD = 0.45


@dataclass
class Classification:
    """Результат классификации до разбора (разделы КЛ-1, КЛ-2, КЛ-3)."""

    source: str
    genre: str
    raster_quality: Optional[float] = None
    signals: Dict[str, Any] = field(default_factory=dict)

    @property
    def needs_restoration(self) -> bool:
        """Растр низкого качества: уровень 5 без восстановления даст мало."""
        return (
            self.source == SOURCE_RASTER
            and self.raster_quality is not None
            and self.raster_quality < RESTORATION_THRESHOLD
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "genre": self.genre,
            "raster_quality": self.raster_quality,
            "needs_restoration": self.needs_restoration,
            "signals": self.signals,
        }


class DocumentContext:
    """Один документ и всё, что стратегии о нём знают. Байты читаются раз."""

    def __init__(
        self,
        uri: str,
        file_type: str,
        metadata: Optional[Dict[str, Any]] = None,
        storage: Optional[StorageProvider] = None,
        data: Optional[bytes] = None,
    ):
        self.uri = uri
        self.declared_type = filetypes.normalize(file_type)
        self._file_type = self.declared_type
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.storage = storage or StorageProviderFactory.default()
        self._data = data
        self._source_count_loaded = False
        self._source_page_count: Optional[int] = None
        self._layer: Optional[TextLayer] = None
        self._layer_loaded = False
        self._classification: Optional[Classification] = None
        # Вердикты детектора чертежей по страницам PDF (`vector_drawing`):
        # их снимает классификация, а маршрут по текстовому слою
        # (`text_layer_route`) читает признаки листа, не считая их заново.
        self.drawing_verdicts: Optional[Dict[int, Any]] = None
        # Постраничный маршрут (`page_route`): результат уровня 5, собранный
        # по страницам, и маршрут каждой страницы — для отчёта лестницы.
        self.page_route_result: Any = None
        self.page_routes: Optional[Dict[str, str]] = None
        self._type_resolved = False
        self.type_mismatch: Optional[str] = None
        # Страницы, которые уровень 4 не читает: крупные листы быстрого
        # прохода (FAST_PASS_DRAWING_OCR_MAX_PIXELS). Ставит лестница.
        self.ocr_skip_pages: set = set()
        if data is not None:
            self._resolve_type()

    # --------------------------------------------------------------- данные
    @property
    def file_type(self) -> str:
        """
        Фактический тип файла. Уточняется по сигнатуре при первом обращении:
        стратегии спрашивают то `kind`, то сам тип, и ответ должен быть один
        и тот же независимо от порядка вопросов.
        """
        self._resolve_type()
        return self._file_type

    @property
    def kind(self) -> Optional[str]:
        """
        Род содержимого — им лестница отбирает применимые уровни. Считается
        по фактическому типу файла: расширение приходит от отправителя и
        бывает чужим, а от рода зависит, какая стратегия возьмётся за
        документ. Выбрать разбор DOCX для файла, который на самом деле PDF,
        дороже, чем один раз посмотреть на сигнатуру.
        """
        return filetypes.kind_of(self.file_type)

    @property
    def data(self) -> bytes:
        if self._data is None:
            self._data = self.storage.read_bytes(self.uri)
        return self._data

    def _resolve_type(self) -> None:
        """Уточнить тип по сигнатуре. Молчит, если содержимое недоступно."""
        if self._type_resolved:
            return
        try:
            head = self.data
        except Exception as exc:  # noqa: BLE001 — недоступный файл решает вызывающий
            logger.debug("Тип %s не уточнён, файл не прочитан: %s", self.uri, exc)
            return
        self._type_resolved = True
        verdict = filetypes.resolve_declared(self.declared_type, head)
        if verdict.mismatch:
            logger.info("%s: %s", self.uri, verdict.explanation)
            self.type_mismatch = verdict.explanation
            self.metadata.setdefault("declared_type", verdict.declared)
            self.metadata.setdefault("detected_type", verdict.detected)
        self._file_type = verdict.file_type or self.declared_type

    @property
    def text_layer(self) -> Optional[TextLayer]:
        """Текстовый слой PDF, если он есть и покрывает документ."""
        if not self._layer_loaded:
            self._layer_loaded = True
            if self.kind == filetypes.KIND_PDF:
                layer = extract_text_layer(self.data)
                self._layer = layer if (layer and layer.is_usable()) else None
        return self._layer

    @property
    def source_page_count(self) -> Optional[int]:
        """Количество единиц исходника, независимо от найденных блоков."""
        if self._source_count_loaded:
            return self._source_page_count
        self._source_count_loaded = True
        try:
            import io

            if self.kind == filetypes.KIND_PDF:
                import fitz

                with fitz.open(stream=self.data, filetype="pdf") as document:
                    self._source_page_count = document.page_count or None
            elif self.kind == filetypes.KIND_IMAGE:
                from PIL import Image

                with Image.open(io.BytesIO(self.data)) as image:
                    self._source_page_count = getattr(image, "n_frames", 1)
            elif self.file_type == "xlsx":
                import zipfile
                from defusedxml import ElementTree

                with zipfile.ZipFile(io.BytesIO(self.data)) as archive:
                    info = archive.getinfo("xl/workbook.xml")
                    if info.file_size > 4 * 1024 * 1024:
                        raise ValueError("Метаданные книги превышают бюджет")
                    root = ElementTree.fromstring(archive.read(info))
                self._source_page_count = len(root.findall(
                    "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheets/"
                    "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}sheet"
                )) or None
            elif self.file_type == "xls":
                import xlrd

                book = xlrd.open_workbook(file_contents=self.data, on_demand=True)
                try:
                    self._source_page_count = book.nsheets or None
                finally:
                    book.release_resources()
            elif self.file_type == "ods":
                import zipfile
                from defusedxml import ElementTree

                with zipfile.ZipFile(io.BytesIO(self.data)) as archive:
                    info = archive.getinfo("content.xml")
                    if info.file_size > 32 * 1024 * 1024:
                        raise ValueError("Метаданные ODS превышают бюджет")
                    root = ElementTree.fromstring(archive.read(info))
                self._source_page_count = sum(1 for _ in root.iter(
                    "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}table"
                )) or None
            elif self.kind in (filetypes.KIND_PLAIN_TEXT, filetypes.KIND_OFFICE_TEXT) or self.file_type == "csv":
                # Это одна логическая единица, а не утверждение о печатных
                # страницах Word. Текущий контракт использует page=1.
                self._source_page_count = 1
        except Exception as exc:  # noqa: BLE001 — неизвестность не подменяется числом блоков.
            logger.warning("Количество единиц исходника не установлено: %s", type(exc).__name__)
        return self._source_page_count

    # ------------------------------------------------------- классификация
    @property
    def classification(self) -> Classification:
        if self._classification is None:
            self._classification = classify(self)
        return self._classification

    def __repr__(self) -> str:  # pragma: no cover — только для логов
        return f"<DocumentContext {self.uri} type={self.file_type}>"


# ===========================================================================
# Классификация
# ===========================================================================

def classify(context: DocumentContext) -> Classification:
    """Три вопроса до разбора: откуда документ, что это и годен ли растр."""
    kind = context.kind

    if kind == filetypes.KIND_CAD:
        return Classification(source=SOURCE_CAD, genre=GENRE_DRAWING)

    if kind == filetypes.KIND_SPREADSHEET:
        return Classification(source=SOURCE_NATIVE, genre=GENRE_SPREADSHEET)

    if kind in (filetypes.KIND_OFFICE_TEXT, filetypes.KIND_PLAIN_TEXT):
        genre = GENRE_MIXED if kind == filetypes.KIND_OFFICE_TEXT else GENRE_TEXT
        return Classification(source=SOURCE_NATIVE, genre=genre)

    if kind == filetypes.KIND_IMAGE:
        # Картинка декодируется один раз на обе оценки: пригодность растра и
        # род листа. Раньше жанр здесь был всегда `unknown`, и сканированный
        # чертёж для лестницы ничем не отличался от снимка страницы — ветка
        # чертежей на него просто не включалась.
        image = raster_drawing.open_image(context.data)
        quality, signals = assess_raster(context.data, image=image)
        verdict = (
            raster_drawing.analyse_image(image) if image is not None
            else raster_drawing.RasterVerdict(
                raster_drawing.KIND_UNREADABLE, 0.0, "изображение не открылось"
            )
        )
        # Признаки, по которым род листа и определялся: рамка формата, число
        # длинных линий, полосы строк, плотность графики. Они уже посчитаны —
        # и без них о листе снаружи известно только название рода, а по
        # названию не отличить лист, у которого рамка есть, от листа, у
        # которого её нет (`core/ladder/drawing_route.py`).
        signals.update(verdict.signals or {})
        signals["raster_kind"] = verdict.kind
        signals["raster_kind_confidence"] = round(verdict.confidence, 3)
        signals["raster_kind_reason"] = verdict.reason
        genre = _genre_of_raster(verdict)
        if settings.RASTER_ALL_FRAMES and image is not None:
            # Многокадровый TIFF: чертёжные кадры — страницы листов. Жанр
            # остаётся по первому кадру, как раньше (он правит и грифом).
            _frame_sheet_pages(context.data, signals)
        # Жанровый гейт на листе-картинке: текста в файле нет, поэтому
        # признаки чертежа читаются с самой основной надписи.
        if genre == GENRE_DRAWING and image is not None:
            gate = _stamp_gate(image)
            if gate is not None:
                signals["genre_gate"] = gate
                if gate["demote"]:
                    genre = GENRE_UNKNOWN
        return Classification(
            source=SOURCE_RASTER, genre=genre,
            raster_quality=quality, signals=signals,
        )

    if kind == filetypes.KIND_PDF:
        return _classify_pdf(context)

    return Classification(source=SOURCE_RASTER, genre=GENRE_UNKNOWN)


# Какой долей чертёжных листов документ становится чертежом целиком. Жанр
# правит и маршрутом разбора, и меткой доступа: `ROUTE_DRAWING` предлагает
# `confidential`. Целочисленное `len // 2` давало «чертёж» уже на одной
# странице из трёх — приложение к договору переводило в закрытые весь
# договор. Половина и больше листов — документ чертёжный; меньше — смешанный,
# и чертёжные листы всё равно разбираются как чертежи, каждый сам по себе.
_DRAWING_GENRE_SHARE = 0.5


def _genre_of_raster(verdict: "raster_drawing.RasterVerdict") -> str:
    """Род растрового листа -> жанр документа для лестницы."""
    if verdict.is_drawing:
        return GENRE_DRAWING
    if verdict.kind == raster_drawing.KIND_TEXT_SCAN:
        return GENRE_TEXT
    return GENRE_UNKNOWN


def _classify_pdf(context: DocumentContext) -> Classification:
    """PDF бывает и векторным, и обёрткой вокруг скана — это разные пути."""
    from core.providers.vector_drawing import detect_drawing_pages

    layer = context.text_layer
    signals: Dict[str, Any] = {}

    verdicts = detect_drawing_pages(context.data)
    context.drawing_verdicts = verdicts
    drawing_pages = [p for p, v in verdicts.items() if v.is_drawing]
    signals["drawing_pages"] = drawing_pages
    signals["page_count"] = len(verdicts)
    # Решение жанрового гейта — в признаках классификации: оно должно быть
    # счётным снаружи, и ровно это, без разбора признаков по страницам.
    gated = {p: v.signals["genre_gate"] for p, v in verdicts.items()
             if "genre_gate" in v.signals}
    if gated:
        signals["genre_gate"] = {
            "demoted_pages": sorted(p for p, g in gated.items() if g["demote"]),
            "kept_pages": sorted(p for p, g in gated.items() if not g["demote"]),
        }
    share = len(drawing_pages) / len(verdicts) if verdicts else 0.0
    signals["drawing_share"] = round(share, 3)
    mostly_drawings = share >= _DRAWING_GENRE_SHARE

    if layer is None:
        # Текста в файле нет — значит внутри картинки, и качество растра
        # решает, нужен ли этап восстановления.
        quality, raster_signals = assess_raster(context.data, pdf=True)
        signals.update(raster_signals)
        if not drawing_pages:
            # Векторный детектор на скане не видит ничего: линии там —
            # пиксели. Без растровой проверки скан чертежа получает жанр
            # unknown, и ветка чертежей (Qwen-VL) на него не включается.
            raster_pages, checked = _raster_drawing_pages(context.data)
            signals["raster_drawing_pages"] = raster_pages
            # Растровый детектор ошибается чаще векторного (~13 % ложных на
            # листах заказчика), а жанр правит грифом доступа. Поэтому скан
            # становится чертёжным только при большинстве чертёжных листов;
            # одиночные листы не делают его «смешанным» и не поднимают гриф.
            if settings.DRAWING_SHEETS_PER_PAGE:
                # Листы для чтения целиком — по каждой странице, на всех
                # страницах; жанр ниже решается, как раньше, по первым.
                sheet_pages, sheet_checked = _raster_sheet_pages(context.data)
                signals["raster_sheet_pages"] = sheet_pages
                signals["raster_sheet_pages_checked"] = sheet_checked
            if checked and len(raster_pages) / checked >= _DRAWING_GENRE_SHARE:
                drawing_pages = raster_pages
                signals["drawing_share"] = round(len(raster_pages) / checked, 3)
                mostly_drawings = True
        if mostly_drawings:
            genre = GENRE_DRAWING
        elif drawing_pages:
            genre = GENRE_MIXED
        else:
            genre = GENRE_UNKNOWN
        return Classification(
            source=SOURCE_RASTER, genre=genre,
            raster_quality=quality, signals=signals,
        )

    signals["layer_chars"] = layer.char_count()

    route = None
    from core.ladder import text_layer_route

    if text_layer_route.enabled():
        route = text_layer_route.analyse(context, verdicts)
        signals["text_layer_route"] = {
            "eligible": route.eligible,
            "mineru_pages": route.mineru_pages,
            "reason": route.reason,
        }
        if route.eligible and drawing_pages:
            # Балл прежнего детектора набирают рамка и основная надпись,
            # которые есть и у текстового документа по ГОСТ 2.105. Если по
            # содержимому каждый лист — текст, документ чертежом не
            # считается: иначе жанр `drawing` отправил бы его и в MinerU, и
            # в чертёжную ветку.
            signals["text_layer_route_demoted"] = drawing_pages
            drawing_pages = []
            signals["drawing_pages"] = []
            signals["drawing_share"] = 0.0
            mostly_drawings = False

    if mostly_drawings:
        genre = GENRE_DRAWING
    elif drawing_pages:
        genre = GENRE_MIXED
    else:
        genre = GENRE_MIXED if _looks_structured(context.data, signals) else GENRE_TEXT

    if route is not None and genre != GENRE_DRAWING:
        if route.eligible:
            # Маршрут по слою (LADDER_TEXT_LAYER_ROUTE): структура документа —
            # таблицы с линейной сеткой, и их собирает уровень 2. Других
            # линий (рамка, штамп, линейки) MinerU не нужно.
            genre = GENRE_MIXED if route.tables else GENRE_TEXT
        elif route.needs_layout:
            # Лист с признаками чертежа, картинкой с возможным текстом или
            # сканом: слой его не прочтёт. Без флага текстовый документ
            # кончался на уровне 2 и такой лист терял; жанр `mixed` требует
            # структуры, и лестница поднимается до MinerU.
            genre = GENRE_MIXED

    return Classification(source=SOURCE_VECTOR_TEXT, genre=genre, signals=signals)


# Сколько первых страниц скана проверять растровым детектором чертежа.
_RASTER_DRAWING_PAGES = 8


# Разрешение, в котором читается штамп. Подпись графы по ГОСТ 2.304 — кегль
# 3,5 мм; на 200 т/д это 28 пикселей, что Tesseract читает, а на 100 т/д —
# 14, и не читает. Совпадает с `DRAWING_RENDER_DPI`, которым лист рендерится
# для модели, поэтому новых величин здесь не заводится.
_STAMP_DPI = 200


def _render(document, index):
    """Страница PDF растром в разрешении чтения штампа. `None` — не вышло."""
    try:
        from PIL import Image

        pixmap = document[index].get_pixmap(dpi=_STAMP_DPI)
        return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Страница %d не отрендерена для чтения штампа: %s", index + 1, exc)
        return None


def _stamp_gate(image):
    """
    Решение жанрового гейта по распознанной основной надписи листа.
    `None` — гейт или распознавание штампа выключены.
    """
    from core.providers import drawing_genre

    if image is None:
        return None
    if not (drawing_genre.enabled() and drawing_genre.stamp_ocr_enabled()):
        return None
    try:
        texts = drawing_genre.stamp_texts(image)
    except Exception as exc:  # noqa: BLE001 — неудача распознавания не решает жанр
        logger.warning("Штамп листа не прочитан: %s", type(exc).__name__)
        return None
    if not texts:
        return None
    return drawing_genre.gate_stamp(texts)


def _raster_drawing_pages(data: bytes):
    """Номера чертёжных листов среди первых страниц скана и число проверенных."""
    try:
        import fitz
    except ImportError:  # pragma: no cover
        return [], 0
    from core.providers import raster_drawing

    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        logger.debug("Скан не открылся для поиска чертежей: %s", exc)
        return [], 0
    from core.providers import drawing_genre

    pages = []
    gate_on = drawing_genre.enabled()
    try:
        checked = min(document.page_count, _RASTER_DRAWING_PAGES)
        for index in range(checked):
            png = document[index].get_pixmap(dpi=100).tobytes("png")
            if not raster_drawing.analyse(png).is_drawing:
                continue
            # Жанровый гейт: у гибридного скана (напечатанный лист с
            # текстовым слоем от исходного вывода или от прежнего
            # распознавания) текст страницы читается и здесь, и лист в
            # рамке без признаков чертежа чертежом не становится. Если
            # текста на странице нет, гейт молчит: положительные признаки
            # взять неоткуда, и решает геометрия, как раньше.
            if gate_on:
                try:
                    text = document[index].get_text("text") or ""
                except Exception:  # noqa: BLE001
                    text = ""
                if drawing_genre.gate(text)["demote"]:
                    continue
                # Текста в файле нет — признаки читаются с самого штампа
                # (DRAWING_GENRE_GATE_STAMP_OCR). Страница рендерится ещё
                # раз, в рабочем разрешении чертежей: подписи граф кеглем
                # 3,5 мм на 100 т/д не читаются.
                if not text.strip():
                    gate = _stamp_gate(_render(document, index))
                    if gate is not None and gate["demote"]:
                        continue
            pages.append(index + 1)
    finally:
        document.close()
    return pages, checked


def _is_sheet(verdict) -> bool:
    """Лист читается целиком: детектор видит чертёж или рамку формата."""
    signals = verdict.signals or {}
    return verdict.is_drawing or bool(signals.get("frame") or signals.get("thin_line_frame"))


def _raster_sheet_pages(data: bytes):
    """
    DRAWING_SHEETS_PER_PAGE: номера страниц скана, где детектор видит
    чертёж или рамку формата, — на всех страницах, а не на первых
    `_RASTER_DRAWING_PAGES`. Жанровый гейт по тексту страницы — как в
    `_raster_drawing_pages`: лист текста в рамке (ПОК, ТУ) листом чертежа
    не становится, если текст это показывает.

    Возвращает (страницы, проверено страниц). Между страницами смотрится
    срок задачи: при остатке меньше LADDER_MIN_REMAINING рендер
    останавливается, непроверенные страницы листами не считаются.
    """
    try:
        import fitz
    except ImportError:  # pragma: no cover
        return [], 0
    from core import deadline
    from core.providers import drawing_genre

    try:
        document = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        logger.debug("Скан не открылся для поиска листов: %s", exc)
        return [], 0
    pages = []
    checked = 0
    gate_on = drawing_genre.enabled()
    try:
        for index in range(document.page_count):
            left = deadline.remaining()
            if left is not None and left < settings.LADDER_MIN_REMAINING:
                logger.warning("Поиск листов скана остановлен на стр. %d из %d: до срока задачи %.0f с",
                               index + 1, document.page_count, left)
                break
            checked += 1
            png = document[index].get_pixmap(dpi=100).tobytes("png")
            if not _is_sheet(raster_drawing.analyse(png)):
                continue
            if gate_on:
                try:
                    text = document[index].get_text("text") or ""
                except Exception:  # noqa: BLE001
                    text = ""
                if text.strip() and drawing_genre.gate(text)["demote"]:
                    continue
            pages.append(index + 1)
    finally:
        document.close()
    return pages, checked


def _frame_sheet_pages(data: bytes, signals: Dict[str, Any]) -> None:
    """
    RASTER_ALL_FRAMES: у многокадровой картинки чертёжные кадры —
    `raster_drawing_pages`, кадры с чертежом или рамкой — `raster_sheet_pages`
    (номера с единицы). Однокадровая картинка признаков не получает.
    """
    count = raster_drawing.frame_count(data)
    if count <= 1:
        return
    drawings, sheets = [], []
    for index in range(count):
        frame = raster_drawing.open_image(data, frame=index)
        if frame is None:
            continue
        verdict = raster_drawing.analyse_image(frame)
        if verdict.is_drawing:
            drawings.append(index + 1)
        if _is_sheet(verdict):
            sheets.append(index + 1)
    signals["frame_count"] = count
    signals["raster_drawing_pages"] = drawings
    signals["raster_sheet_pages"] = sheets


def _looks_structured(data: bytes, signals: Dict[str, Any]) -> bool:
    """
    Есть ли на страницах линейная графика — рамки таблиц, схемы. Если есть,
    одного текстового слоя мало: структуру он не описывает, и лестница
    должна подняться до разбора с детекцией областей.
    """
    try:
        import pymupdf
    except ImportError:  # pragma: no cover
        try:
            import fitz as pymupdf
        except ImportError:
            return False

    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        logger.debug("Не удалось оценить структурность PDF: %s", exc)
        return False

    ruled_pages = 0
    try:
        for index in range(min(document.page_count, 12)):
            try:
                drawings = document[index].get_drawings()
            except Exception:  # noqa: BLE001
                continue
            if _count_rules(drawings) >= 6:
                ruled_pages += 1
    finally:
        document.close()

    signals["ruled_pages"] = ruled_pages
    return ruled_pages > 0


def _count_rules(drawings) -> int:
    """Число прямых линий: рамки таблиц дают их пучками."""
    count = 0
    for item in drawings:
        rect = item.get("rect")
        if rect is None:
            continue
        try:
            width, height = abs(float(rect.width)), abs(float(rect.height))
        except Exception:  # noqa: BLE001
            continue
        if min(width, height) <= 2.0 and max(width, height) >= 20.0:
            count += 1
    return count


# ===========================================================================
# Оценка пригодности растра (КЛ-3 и этап В-1)
# ===========================================================================

def assess_raster(data: bytes, pdf: bool = False, image=None) -> tuple:
    """
    Оценка качества растра в [0, 1] и признаки, по которым она получена:
    разрешение, контраст, наклон, шум. Ниже RESTORATION_THRESHOLD документ
    отправляется на восстановление, а не сразу на распознавание.

    `image` — уже открытая картинка: декодировать многомегабайтный TIFF
    дважды только ради второй оценки незачем.
    """
    if image is None:
        image = _load_image(data, pdf=pdf)
    if image is None:
        return None, {"raster": "не удалось открыть"}

    try:
        import numpy
    except ImportError:  # pragma: no cover
        return None, {"raster": "numpy недоступен"}

    grey = numpy.asarray(image.convert("L"), dtype=numpy.float32)
    height, width = grey.shape

    megapixels = (width * height) / 1_000_000
    resolution_score = min(1.0, megapixels / 2.0)

    # Среднеквадратичный контраст: у выцветшей копии он низкий.
    contrast = float(grey.std()) / 128.0
    contrast_score = min(1.0, contrast)

    # Шум: насколько картинка отличается от собственного сглаживания.
    noise = _noise_level(grey, numpy)
    noise_score = max(0.0, 1.0 - noise / 24.0)

    skew = _skew_degrees(grey, numpy)
    skew_score = max(0.0, 1.0 - abs(skew) / 8.0)

    quality = round(
        0.30 * resolution_score + 0.30 * contrast_score
        + 0.20 * noise_score + 0.20 * skew_score,
        3,
    )
    signals = {
        "width": width, "height": height,
        "megapixels": round(megapixels, 2),
        "contrast": round(contrast, 3),
        "noise": round(noise, 2),
        "skew_degrees": round(skew, 2),
    }
    return quality, signals


def _load_image(data: bytes, pdf: bool = False):
    """Картинка или первая страница PDF в виде растра."""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        return None

    if pdf:
        try:
            import pymupdf
        except ImportError:  # pragma: no cover
            try:
                import fitz as pymupdf
            except ImportError:
                return None
        try:
            document = pymupdf.open(stream=data, filetype="pdf")
            try:
                pixmap = document[0].get_pixmap(dpi=150)
                return Image.frombytes(
                    "RGB", (pixmap.width, pixmap.height), pixmap.samples
                )
            finally:
                document.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Не удалось отрендерить первую страницу PDF: %s", exc)
            return None

    import io
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        return image
    except Exception as exc:  # noqa: BLE001
        logger.debug("Не удалось открыть изображение: %s", exc)
        return None


def _noise_level(grey, numpy) -> float:
    """Энергия высоких частот: следы сжатия и зерно съёмки дают её много."""
    if grey.shape[0] < 3 or grey.shape[1] < 3:
        return 0.0
    smoothed = (
        grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
    ) / 4.0
    return float(numpy.abs(grey[1:-1, 1:-1] - smoothed).mean())


def _skew_degrees(grey, numpy) -> float:
    """
    Наклон страницы. Оценивается по резкости профиля построчных сумм:
    у выровненного текста строки дают чёткие полосы, у наклонённого — размытые.
    """
    sample = grey
    if sample.shape[0] > 900:
        sample = sample[:: max(1, sample.shape[0] // 900)]
    if sample.shape[1] > 900:
        sample = sample[:, :: max(1, sample.shape[1] // 900)]

    binary = (sample < sample.mean()).astype(numpy.float32)
    if binary.sum() == 0:
        return 0.0

    best_angle, best_energy = 0.0, -1.0
    height, width = binary.shape

    for angle in (-6, -4, -2, -1, 0, 1, 2, 4, 6):
        shift = math.tan(math.radians(angle))
        columns = numpy.arange(width, dtype=numpy.float32)
        # Сдвиг строк пропорционально углу — дешёвая замена повороту.
        offsets = numpy.rint(columns * shift).astype(numpy.int32)
        profile = numpy.zeros(height, dtype=numpy.float32)
        for column in range(0, width, max(1, width // 120)):
            shifted = numpy.roll(binary[:, column], int(offsets[column]))
            profile += shifted
        energy = float(numpy.var(profile))
        if energy > best_energy:
            best_angle, best_energy = float(angle), energy

    return best_angle
