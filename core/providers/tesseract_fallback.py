"""
OCR на Tesseract (`rus+eng`): фоллбэк разбора, слой распознавания и быстрый OCR приёма.

Кто вызывает:

* `parse_all_pages` — полный OCR документа: уровень 4 лестницы
  (`PlainOcrStrategy`) и фоллбэк `MinerUParserProvider`, когда MinerU
  недоступен или не дал текста;
* `text_layer` — построчный слой распознавания растра для сшивки с блоками
  MinerU (`OCR_LAYER_ENABLED`); строки несут свою уверенность, по ней
  `mineru_parser.drop_low_confidence_lines` отбрасывает мусор
  (`OCR_LAYER_DROP_LOW_CONFIDENCE`, `OCR_LAYER_MIN_LINE_CONFIDENCE`);
* `parse_pages` — быстрый OCR первых страниц на Quality Gate.

Первые два пути читают страницы через `_map_pages`: при
`TESSERACT_PAGE_WORKERS` > 1 — параллельно, по процессу tesseract на
страницу. Рендер PDF идёт пачками `OCR_BATCH_PAGES`, не дальше
`OCR_FULL_MAX_PAGES` страниц.

Путь к файлу всегда получается через StorageProvider, поэтому относительные
URI резолвятся относительно STORAGE_LOCAL_MOUNT, а не рабочего каталога.

Уверенность здесь настоящая, а не константа. Раньше любой распознанный блок
получал 0.7 — и выцветший скан, на котором распознались одни обрывки, и
чистая страница. На этом числе стоят и проверка читаемости на приёме, и
выбор уровня лестницы, так что константа означала, что оба решения
принимались вслепую. Tesseract отдаёт уверенность по каждому слову
(`image_to_data`), и блок наследует её среднее, взвешенное по длине слов.
"""

import collections
import contextlib
import contextvars
import hashlib
import logging
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import pytesseract
from pdf2image import convert_from_path
from PIL import Image

from core import filetypes, recognition_lines
from celery.exceptions import SoftTimeLimitExceeded

from core import deadline
from core.config import settings
from core.models.parse_result import ParsedBlock
from core.providers import ocr_cleanup, ocr_model, ocr_remote, per_line_language
from core.providers.storage import StorageProvider, StorageProviderFactory
from core.providers.ocr_prepare import PreparedPage, prepare_page
from core.workspace import temp_dir
from core.providers.text_layer import (
    TextLayer, TextLine, column_lines, group_columns, group_lines, merge_line_bboxes, page_turn,
)

logger = logging.getLogger(__name__)

# Расширения берутся из единого реестра форматов, а не дублируются здесь:
# второй набор успел разойтись с ним на .gif и .webp.
IMAGE_EXTENSIONS = {"." + ext for ext in filetypes.IMAGE_EXTENSIONS}

# Режим сегментации Tesseract: страница связного текста.
PSM_BLOCK = 6


def _page_psm() -> int:
    """
    Режим сегментации страницы для полного OCR.

    По умолчанию — `PSM_BLOCK`, то есть «страница это один однородный
    блок». Чертёжный лист однородным блоком не является: в режиме 6
    строка идёт через весь лист (см. `group_lines` ниже), и подпись
    размера из левого угла попадает в одну строку с графой штампа. Замер
    (`ocr-psm-eval-20261114`): переход на 3 снижает ошибку на символ
    эталонного блока внутри листа с 0,636 до 0,235 на техтребованиях и с
    0,678 до 0,304 на таблице, и времени не стоит. Значение вынесено в
    `OCR_PSM`, чтобы менять его без правки кода; при незаданной настройке
    лист читается ровно как раньше.
    """
    psm = getattr(settings, "OCR_PSM", PSM_BLOCK)
    try:
        psm = int(psm)
    except (TypeError, ValueError):
        return PSM_BLOCK
    return psm if psm > 0 else PSM_BLOCK


# Уверенность, которая ставится, когда Tesseract не отдал разбивку по словам
# и измерить нечего. Это не оценка качества, а признак «не измерено».
UNMEASURED_CONFIDENCE = 0.5


class OcrUnavailable(RuntimeError):
    """
    OCR не удалось запустить: нет poppler, файл не забрался из хранилища,
    pdf2image упал. Это не «в документе нет текста», и путать их нельзя:
    на приёме второе означает карантин с формулировкой «документ нечитаем».
    """


@dataclass
class OcrLine:
    """Строка распознанного текста с координатами в долях изображения."""

    text: str
    bbox: List[float] = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    confidence: float = 0.0
    # Угол письма на исходном листе, против часовой: лист, повёрнутый
    # перед чтением по OSD на 90° по часовой, даёт 90 (строки снизу вверх).
    rotation: float = 0.0
    # Куски строки между широкими пробелами (`OCR_SPLIT_WIDE_GAPS`); пусто —
    # строка не делится. Нужны для разворота в две колонки.
    parts: List["OcrLine"] = field(default_factory=list)


class TesseractFallbackProvider:
    def __init__(self, lang: str = "rus+eng", storage: Optional[StorageProvider] = None):
        self.lang = lang
        self.storage = storage or StorageProviderFactory.default()
        # (сколько распознали, сколько всего) последнего полного прохода;
        # None — усечения не было.
        self.truncated_at: Optional[tuple] = None
        # Страницы последнего прохода, которые не удалось отрендерить.
        self.failed_pages: List[int] = []

    # ------------------------------------------------------------- публичное
    def parse_pages(
        self, uri: str, pages: List[int], file_type: Optional[str] = None,
        data: Optional[bytes] = None,
    ) -> List[ParsedBlock]:
        """
        Распознаёт только указанные страницы PDF (нумерация с 1).

        `file_type` — фактический тип файла, если он уже определён по
        содержимому. Имя файла приходит от отправителя и бывает чужим:
        картинка под именем `.pdf` уезжала в pdf2image, тот падал, и
        читаемость объявлялась непроверенной на файле, который читается.

        `data` — уже прочитанные байты. Приём держит их в руках к моменту
        проверки читаемости, и без них каждый растровый документ выкачивался
        из S3 второй раз.
        """
        if not pages:
            return []

        local_path, cleanup = self._materialize(uri, data, file_type)
        if not local_path:
            raise OcrUnavailable(f"Файл {uri} не удалось получить локально")

        try:
            if self._treat_as_image(local_path, file_type):
                logger.info("Постраничный OCR неприменим к изображению, обрабатываем целиком")
                return self._ocr_single_image(local_path, page=pages[0])

            blocks: List[ParsedBlock] = []
            first, last = min(pages), max(pages)
            try:
                images = convert_from_path(
                    local_path, first_page=first, last_page=last, dpi=settings.OCR_DPI
                )
            except SoftTimeLimitExceeded:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.error("pdf2image не смог обработать страницы %s: %s", pages, exc)
                raise OcrUnavailable(str(exc)) from exc

            wanted = set(pages)
            for idx, img in enumerate(images):
                page_num = first + idx
                if page_num not in wanted:
                    continue
                blocks.extend(self._blocks_from_image(img, page_num))
            return blocks
        finally:
            cleanup()

    def parse_all_pages(self, uri: str, file_type: Optional[str] = None,
                        skip_pages: Optional[Set[int]] = None) -> List[ParsedBlock]:
        """
        Распознаёт документ целиком (или всё изображение).

        `file_type` — тип, определённый при поиске файла. Без него тип
        угадывается по расширению URI, а у вложений чата (`s3://…/<uuid>`)
        расширения нет: картинка уезжала в pdf2image и не читалась.

        Страницы рендерятся пачками и не больше, чем `OCR_FULL_MAX_PAGES`.
        Прежний код звал `convert_from_path` без границ: на техническом
        задании в несколько сотен листов это разворачивало в память весь
        документ разом. Усечение видно снаружи — `truncated_at` последнего
        разбора, его читает вызывающий и пишет в degraded.

        `skip_pages` — страницы, которые не распознаются (быстрый проход:
        крупные листы чертежа, LADDER_FAST_PASS).
        """
        skip = set(skip_pages or ())
        self.truncated_at = None
        self.failed_pages = []
        local_path, cleanup = self._materialize(uri, file_type=file_type)
        if not local_path:
            logger.error("Не удалось получить локальный путь для %s", uri)
            return []

        try:
            if self._treat_as_image(local_path, file_type):
                return [] if 1 in skip else self._ocr_single_image(local_path, page=1)

            blocks: List[ParsedBlock] = []

            def read(img, page_num):
                try:
                    if page_num in skip:
                        return []
                    return self._blocks_from_image(img, page_num)
                finally:
                    img.close()

            try:
                for _, page_blocks in self._map_pages(self._pdf_pages(local_path), read):
                    blocks.extend(page_blocks)
            except OcrUnavailable as exc:
                logger.error("OCR %s: ни одна страница не отрендерилась: %s", uri, exc)
            return blocks
        finally:
            cleanup()

    @staticmethod
    def _page_count(local_path: str) -> int:
        """Сколько страниц в PDF. 0 — узнать не вышло, работаем по лимиту."""
        try:
            from pdf2image import pdfinfo_from_path

            return int(pdfinfo_from_path(local_path).get("Pages") or 0)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Число страниц %s не определено: %s", local_path, exc)
            return 0

    # ------------------------------------------------------------ внутреннее
    def text_layer(self, uri: str, file_type: Optional[str] = None,
                   first_page: int = 1) -> Optional[TextLayer]:
        """
        Построчное распознавание всего документа как текстовый слой.

        Нужно затем же, зачем слой векторного PDF: MinerU остаётся
        источником структуры, а текст берётся отсюда. Для растра это
        единственный способ прочитать русскую прозу, которую модель таблиц
        MinerU отдаёт побуквенной LaTeX-разметкой.

        `first_page` — начало прохода; `truncated_at` после возврата
        показывает, на какой странице проход остановился. Прежде усечение
        здесь не сбрасывалось и не читалось вызывающим: слой обрывался на
        полусотне страниц, а документ выдавался полным.
        """
        self.failed_pages = []
        self.truncated_at = None
        local_path, cleanup = self._materialize(uri, file_type=file_type)
        if not local_path:
            raise OcrUnavailable(f"Файл {uri} не удалось получить локально")

        try:
            images = self._images_of(local_path, file_type, first_page=first_page)
            pages: Dict[int, List[TextLine]] = {}
            for page_num, ocr_lines in self._map_pages(images, lambda image, _: self.ocr_lines(image, _page_psm())):
                lines = [_text_line(line, page_num) for line in ocr_lines if line.text.strip()]
                if lines:
                    pages[page_num] = lines
            if not pages:
                return None
            return TextLayer(pages=pages, page_count=max(pages))
        finally:
            cleanup()

    @staticmethod
    def _map_pages(
        pages: Iterable[Tuple[int, Any]], work: Callable[[Any, int], Any],
    ) -> Iterator[Tuple[int, Any]]:
        """
        `work(картинка, номер)` по каждой странице; результаты — в порядке
        страниц, как при постраничном чтении.

        При `TESSERACT_PAGE_WORKERS` > 1 страницы читаются одновременно:
        каждый вызов tesseract — отдельный процесс, потоки здесь только ждут
        его и готовят лист, так что GIL не мешает. Постранично на скане работает
        одно ядро из 32, и Tesseract занимает половину времени воркера.

        Память: в работе не больше N страниц; следующая берётся из
        генератора рендера, только когда освободилось место. Бюджет времени
        проверяет сам генератор перед каждой пачкой — после срока новые
        страницы не начинаются, начатые дочитываются. Генератор забегает
        вперёд на N страниц, поэтому перерасход срока — до N страниц, а не
        до пачки. Контекст (память OCR, срок задачи) копируется в поток. Исключение страницы поднимается в порядке
        страниц, как при постраничном чтении; недочитанное отменяется.
        """
        workers = max(1, int(settings.TESSERACT_PAGE_WORKERS or 1))
        if workers == 1:
            for page_num, image in pages:
                yield page_num, work(image, page_num)
            return

        # N процессов tesseract по одному потоку OpenMP: иначе каждый
        # займёт все ядра, и они будут мешать друг другу. Переменная
        # остаётся процессу воркера до конца его жизни: дальше и одиночные
        # вызовы tesseract идут в один поток (на страницу это 2–5 с).
        os.environ["OMP_THREAD_LIMIT"] = "1"
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tesseract-page")
        pending: "collections.deque" = collections.deque()
        try:
            for page_num, image in pages:
                context = contextvars.copy_context()
                future = pool.submit(context.run, work, image, page_num)
                pending.append((page_num, image, future))
                if len(pending) >= workers:
                    done_page, _, future = pending.popleft()
                    yield done_page, future.result()
            while pending:
                done_page, _, future = pending.popleft()
                yield done_page, future.result()
        finally:
            for _, image, future in pending:
                if future.cancel() and hasattr(image, "close"):
                    image.close()
            # Не ждём: при мягком лимите Celery задача должна успеть записать
            # ошибку. Уже начатые страницы (до N-1) дочитываются в фоне —
            # обычно секунды, на крупном листе дольше.
            pool.shutdown(wait=False, cancel_futures=True)

    def _images_of(self, local_path: str, file_type: Optional[str] = None,
                   first_page: int = 1):
        """
        Страницы документа по одной: (номер, картинка).

        Рендер идёт пачками и не дальше `OCR_FULL_MAX_PAGES`. Прежняя версия
        разворачивала весь PDF в список картинок разом — на многостраничном
        сканированном приложении это съедало память воркера целиком, ещё до
        первой строки распознавания.

        `first_page` — с какой страницы начинать. Нужен продолжению прохода:
        усечённый по лимиту или бюджету документ дочитывается следующими
        проходами с того места, где остановился предыдущий.
        """
        if self._treat_as_image(local_path, file_type):
            if first_page > 1:
                return []
            if settings.RASTER_ALL_FRAMES:
                # Многокадровый TIFF — каждый кадр страницей; ориентация EXIF
                # применяется (RASTER_ALL_FRAMES).
                return self._image_frames(local_path)
            try:
                image = Image.open(local_path)
                image.load()
            except Exception as exc:  # noqa: BLE001
                raise OcrUnavailable(f"Изображение не открылось: {exc}") from exc
            return [(1, image)]
        return self._pdf_pages(local_path, first_page=first_page)

    @staticmethod
    def _image_frames(local_path: str):
        """Кадры картинки по одному: (номер с единицы, кадр с ориентацией EXIF)."""
        from PIL import ImageSequence

        from core.providers import raster_drawing

        try:
            image = Image.open(local_path)
            frames = []
            for number, frame in enumerate(ImageSequence.Iterator(image), start=1):
                frame.load()
                frames.append((number, raster_drawing.upright_exif(frame.copy())))
        except Exception as exc:  # noqa: BLE001
            raise OcrUnavailable(f"Изображение не открылось: {exc}") from exc
        return frames

    def _pdf_pages(self, local_path: str, first_page: int = 1):
        """
        Генератор страниц PDF: рендерим пачками, лишнего в памяти не держим.

        Сбой одной пачки не обрывает документ: её страницы уходят в
        `failed_pages`, остальные читаются. Если число страниц неизвестно,
        сбой или пустая пачка считаются концом документа — иначе пачки за
        концом записывались бы ложными неудачами. Время ограничено
        `OCR_TIME_BUDGET`: дальше — честная пометка об усечении, а не обрыв
        задачи по таймауту Celery.
        """
        total = self._page_count(local_path)
        start = max(1, int(first_page))
        limit = max(1, settings.OCR_FULL_MAX_PAGES)
        last_page = min(total, start + limit - 1) if total else start + limit - 1
        if total and total > last_page:
            logger.warning("OCR %s усечён: страницы %d-%d из %d",
                           local_path, start, last_page, total)
            self.truncated_at = (last_page, total)
        batch = max(1, settings.OCR_BATCH_PAGES)
        until = time.monotonic() + deadline.bounded(settings.OCR_TIME_BUDGET)
        yielded, error = 0, None
        for first in range(start, last_page + 1, batch):
            last = min(first + batch - 1, last_page)
            if time.monotonic() > until:
                logger.warning("OCR %s остановлен по бюджету времени на странице %d", local_path, first)
                self.truncated_at = (first - 1, total)
                break
            try:
                images = convert_from_path(
                    local_path, first_page=first, last_page=last, dpi=settings.OCR_DPI
                )
            except SoftTimeLimitExceeded:
                raise
            except Exception as exc:  # noqa: BLE001
                error = exc
                if not total:
                    break
                logger.error("Страницы %d-%d не отрендерились: %s", first, last, exc)
                self.failed_pages.extend(range(first, last + 1))
                continue
            if not images:
                if not total:
                    break
                self.failed_pages.extend(range(first, last + 1))
                continue
            for index, image in enumerate(images):
                yielded += 1
                yield first + index, image
            if not total and len(images) < last - first + 1:
                break
        if not yielded and error is not None:
            # Не отрендерилось ничего — это сбой OCR, а не «в документе нет текста».
            raise OcrUnavailable(str(error)) from error

    def _ocr_single_image(self, path: str, page: int) -> List[ParsedBlock]:
        try:
            with Image.open(path) as image:
                return self._blocks_from_image(image, page)
        except Exception as exc:  # noqa: BLE001
            logger.error("OCR изображения %s не удался: %s", path, exc)
            return []

    @staticmethod
    def _fit(image: "Image.Image") -> "Image.Image":
        """
        Уменьшить страницу до рабочего размера распознавания.

        Скан A3 приходит листом в 6600 пикселей по длинной стороне: OCR на
        нём идёт минутами, а строки читаются не лучше — их высота и так
        кратно выше порога распознавания. Координаты остаются в долях, так
        что масштабирование ничего не ломает ниже по конвейеру.

        Граница есть и снизу. Tesseract работает по высоте строки, и на
        мелком растре она ниже порога: лист 80x50 не давал ни одного слова,
        тот же лист крупнее читается уверенностью около 0.65. Пустой
        результат на приёме означает карантин «документ нечитаем», поэтому
        мелкое увеличивается до рабочего размера.
        """
        limit = max(512, settings.OCR_MAX_SIDE)
        floor = min(limit, max(0, settings.OCR_MIN_SIDE))
        side = max(image.width, image.height)
        if not side:
            return image
        if side > limit:
            scale = limit / float(side)
        elif side < floor:
            scale = floor / float(side)
        else:
            return image
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        try:
            return image.resize(size, Image.LANCZOS)
        except Exception as exc:  # noqa: BLE001 — не вышло, читаем как есть
            logger.debug("Страница не приведена к рабочему размеру: %s", exc)
            return image

    def _blocks_from_image(self, image: "Image.Image", page: int) -> List[ParsedBlock]:
        """
        Блоки страницы по группам строк, а не один блок на весь лист.

        Раньше сюда уезжала вся страница одним блоком с рамкой во весь лист.
        Следствий три: нарезке нечего было делить, подсветка источника в RAG
        указывала на страницу целиком, а провал уверенности на отдельных
        строках растворялся в среднем по абзацам. Координаты и уверенность
        по строкам у Tesseract есть — их незачем было выбрасывать.
        """
        lines = self.ocr_lines(image, _page_psm())
        if lines:
            blocks: List[ParsedBlock] = []
            as_text_lines = [_text_line(l, page) for l in lines if l.text.strip()]
            vocab = ocr_cleanup.load_vocabulary() if settings.OCR_WORD_FIX_ENABLED else None
            if settings.OCR_SPLIT_WIDE_GAPS:
                groups = group_columns(column_lines(as_text_lines))
            else:
                groups = group_lines(as_text_lines)
            # Поворот текста страницы нужен только строкам распознавания.
            turn = page_turn(as_text_lines) if recognition_lines.enabled() else None
            for group in groups:
                text = "\n".join(l.text.strip() for l in group).strip()
                if vocab is not None and text:
                    text = ocr_cleanup.clean_text(text, vocab)[0]
                if not text:
                    continue
                blocks.append(ParsedBlock(
                    type="text",
                    text=text,
                    page=page,
                    bbox=merge_line_bboxes(group),
                    confidence=_weighted_lines(group),
                    is_fallback=True,
                    **recognition_lines.fields(
                        group, recognition_lines.SOURCE_TESSERACT,
                        page_size=getattr(image, "size", None), page_rotation=turn,
                    ),
                ))
            if blocks:
                return blocks

        # Разбивки по словам нет — остаётся простое распознавание, и тогда
        # уверенность честно помечается как неизмеренная.
        text = self._ocr_image(image)
        if not text or not text.strip():
            return []
        return [ParsedBlock(
            type="text",
            text=text.strip(),
            page=page,
            bbox=[0.0, 0.0, 1.0, 1.0],
            confidence=UNMEASURED_CONFIDENCE,
            is_fallback=True,
        )]

    def ocr_lines(self, image: "Image.Image", psm: int = PSM_BLOCK) -> List[OcrLine]:
        """
        Строки страницы; внутри `ocr_memo()` одна и та же страница читается
        один раз. Скан проходит лестницу дважды по одним и тем же страницам:
        уровень 4 (plain_ocr) и слой распознавания уровня 5 рендерят их с тем
        же DPI и читают тем же `_read_lines`, — второй проход дал бы тот же
        результат за те же секунды Tesseract на страницу.

        С `OCR_PER_LINE_LANGUAGE` страница читается каждой языковой моделью
        по отдельности, и для каждой строки остаётся чтение той модели,
        которая в ней уверена больше (`core/providers/per_line_language.py`).
        """
        languages = self.lang.split("+")
        if settings.OCR_PER_LINE_LANGUAGE and len(languages) > 1:
            return per_line_language.choose(
                [self._lines_by_lang(image, psm, lang) for lang in languages]
            )
        return self._lines_by_lang(image, psm, self.lang)

    def _lines_by_lang(
        self, image: "Image.Image", psm: int, lang: str
    ) -> List[OcrLine]:
        """Строки страницы одной языковой моделью, с памятью прохода."""
        memo = _MEMO.get()
        if memo is None:
            return self._read_lines(image, psm, lang)
        key = (_image_digest(image), lang, psm)
        with _MEMO_LOCK:
            cached = memo.get(key)
        if cached is None:
            # Читается вне замка: страницы идут параллельно. Одинаковые
            # листы, попавшие в работу одновременно, прочитаются дважды —
            # результат тот же, теряются только секунды.
            _READ_STATE.prepare_failed = False
            cached = self._read_lines(image, psm, lang)
            # Пустой ответ не запоминается: так же выглядит и сбой Tesseract,
            # а его стоит повторить следующим проходом. Чтение исходного
            # листа после сбоя подготовки — тоже: ключ — пиксели до
            # подготовки, и запомненный запасной ответ занял бы место
            # подготовленного во всех следующих проходах.
            if cached and not _READ_STATE.prepare_failed:
                with _MEMO_LOCK:
                    cached = memo.setdefault(key, cached)
        return [replace(line, bbox=list(line.bbox), parts=list(line.parts)) for line in cached]

    def _read_lines(
        self, image: "Image.Image", psm: int = PSM_BLOCK,
        lang: Optional[str] = None,
    ) -> List[OcrLine]:
        """
        Строки с координатами и уверенностью распознавания. Координаты в
        долях изображения — как и везде в конвейере.
        """
        original_side = max(image.width, image.height)
        image = self._fit(image)
        prepared = self._prepare(image, upscaled=max(image.width, image.height) > original_side)
        if prepared is not None:
            image = prepared.image
        try:
            languages = ocr_model.languages(lang or self.lang)
            config = f"--psm {psm}{ocr_model.tessdata_option()}"
            # OCR_REMOTE_ENDPOINT: тот же вызов на удалённом CPU; None — читаем здесь.
            data = ocr_remote.image_to_data(image, lang=languages, config=config)
            if data is None:
                data = pytesseract.image_to_data(
                    image, lang=languages, config=config,
                    output_type=pytesseract.Output.DICT,
                )
        except SoftTimeLimitExceeded:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("Ошибка OCR (разбивка по словам): %s", exc)
            return []

        width, height = image.size
        if not width or not height:
            return []
        # Лист читался повёрнутым по OSD, а рамки строк уходят в систему
        # исходного листа: там строки идут под этим углом. Без него
        # порядок чтения и место штампа считались бы по вертикальным строкам.
        orientation = prepared.orientation % 360 if prepared is not None else 0
        rotation = float(orientation - 360 if orientation > 180 else orientation)

        grouped: Dict[tuple, List[tuple]] = {}
        for index, raw in enumerate(data.get("text") or []):
            word = (raw or "").strip()
            if not word:
                continue
            try:
                confidence = float(data["conf"][index])
            except (KeyError, IndexError, TypeError, ValueError):
                confidence = -1.0
            if confidence < 0:
                continue
            # Урезанный или нестандартный вывод image_to_data не должен
            # ронять весь разбор: слово без геометрии просто пропускается.
            try:
                key = (
                    data["block_num"][index],
                    data["par_num"][index],
                    data["line_num"][index],
                )
                left, top = data["left"][index], data["top"][index]
                right = left + data["width"][index]
                bottom = top + data["height"][index]
            except (KeyError, IndexError, TypeError):
                continue
            grouped.setdefault(key, []).append(
                (left, top, right, bottom, word, confidence / 100.0)
            )

        def to_line(segment: Sequence[tuple]) -> OcrLine:
            left = min(w[0] for w in segment)
            top = min(w[1] for w in segment)
            right = max(w[2] for w in segment)
            bottom = max(w[3] for w in segment)
            bbox = [
                max(0.0, min(1.0, left / width)),
                max(0.0, min(1.0, top / height)),
                max(0.0, min(1.0, right / width)),
                max(0.0, min(1.0, bottom / height)),
            ]
            if prepared is not None:
                # Координаты — в долях исходного листа, иначе строки
                # повёрнутого скана не сошьются с рамками MinerU.
                bbox = prepared.to_source(bbox)
            weights = [max(1, len(w[4])) for w in segment]
            return OcrLine(
                text=" ".join(w[4] for w in segment),
                bbox=bbox,
                confidence=round(
                    sum(w[5] * k for w, k in zip(segment, weights)) / sum(weights), 3
                ),
                rotation=rotation,
            )

        split = settings.OCR_SPLIT_WIDE_GAPS
        lines: List[OcrLine] = []
        for key in sorted(grouped):
            words = grouped[key]
            line = to_line(words)
            if split:
                segments = _split_wide_gaps(words, width)
                if len(segments) > 1:
                    line.parts = [to_line(segment) for segment in segments]
            lines.append(line)
        return lines

    @staticmethod
    def _prepare(image: "Image.Image", upscaled: bool = False) -> Optional[PreparedPage]:
        """
        Поворот, выравнивание, очистка и снятие линий таблиц перед OCR.
        Сбой подготовки не должен лишать страницу распознавания: тогда
        читается исходный лист.
        """
        if not settings.OCR_PREPROCESS_ENABLED:
            return None
        try:
            prepared = prepare_page(image, upscaled=upscaled)
        except SoftTimeLimitExceeded:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Подготовка листа к OCR не удалась, читаем как есть: %s", exc)
            _READ_STATE.prepare_failed = True
            return None
        if prepared.orientation or prepared.skew:
            logger.info(
                "Лист повёрнут на %d°, выровнен на %.2f°",
                prepared.orientation, prepared.skew,
            )
        return prepared

    def _ocr_image(self, image: "Image.Image") -> str:
        original_side = max(image.width, image.height)
        image = self._fit(image)
        prepared = self._prepare(image, upscaled=max(image.width, image.height) > original_side)
        if prepared is not None:
            image = prepared.image
        try:
            languages = ocr_model.languages(self.lang)
            config = f"--psm {_page_psm()}{ocr_model.tessdata_option()}"
            text = ocr_remote.image_to_string(image, lang=languages, config=config)
            if text is not None:
                return text
            return pytesseract.image_to_string(image, lang=languages, config=config)
        except Exception as exc:  # noqa: BLE001
            logger.error("Ошибка OCR: %s", exc)
            return ""

    def _materialize(
        self, uri: str, data: Optional[bytes] = None, file_type: Optional[str] = None,
    ):
        """
        Возвращает (локальный путь, функция очистки).
        Для S3 файл выкачивается во временный, для локального — резолвится
        через StorageProvider (с проверкой path traversal). Переданные байты
        избавляют от повторной выкачки.

        Расширение временного файла — от известного `file_type`, иначе от
        URI: ключ вложения чата — голый uuid, и PNG под ним становился
        `tmpXXXX.pdf`.
        """
        noop = lambda: None  # noqa: E731

        if uri.startswith("s3://"):
            try:
                known = filetypes.normalize(file_type or "")
                ext = (
                    f".{known}" if known and filetypes.is_known(known)
                    else os.path.splitext(uri.split("/")[-1])[1] or ".pdf"
                )
                content = data if data is not None else self.storage.read_bytes(uri)
                # dir= задаётся явно: даже если TMPDIR кто-то перебил,
                # выкачанный из S3 исходник остаётся в томе сервиса.
                tmp = tempfile.NamedTemporaryFile(
                    delete=False, suffix=ext, dir=str(temp_dir())
                )
                tmp.write(content)
                tmp.close()
                return tmp.name, lambda: self._safe_unlink(tmp.name)
            except Exception as exc:  # noqa: BLE001
                logger.error("Не удалось выкачать файл из S3 %s: %s", uri, exc)
                return None, noop

        try:
            path = self.storage.get_accessible_uri(uri)
        except Exception as exc:  # noqa: BLE001
            logger.error("Не удалось разрешить путь %s: %s", uri, exc)
            return None, noop

        if not os.path.exists(path):
            logger.error("Файл не найден: %s", path)
            return None, noop
        return path, noop

    @staticmethod
    def _safe_unlink(path: str) -> None:
        try:
            os.unlink(path)
        except OSError:
            pass

    @staticmethod
    def _is_image(path: str) -> bool:
        return os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS

    @staticmethod
    def _treat_as_image(path: str, file_type: Optional[str] = None) -> bool:
        """Читать ли файл одной картинкой. Явный тип старше расширения."""
        if file_type:
            return filetypes.kind_of(file_type) == filetypes.KIND_IMAGE
        return TesseractFallbackProvider._is_image(path)


# Разрыв между словами строки, после которого это уже разные строки:
# столько высот строки и не меньше такой доли ширины листа.
_GAP_HEIGHTS = 2.5
_GAP_MIN_SHARE = 0.03


def _split_wide_gaps(words: Sequence[tuple], width: int) -> List[List[tuple]]:
    """
    Слова одной строки Tesseract -> куски, разделённые широким пробелом.

    В режиме `--psm 6` страница — один блок, и строка идёт через весь лист:
    на развороте паспорта в две колонки «...предназначены Сбор и заготовка
    цветных металлов...» склеивает строку левой колонки со строкой правой,
    в таблице — ячейки ряда. Куски по отдельности попадают в свои рамки
    MinerU и в свои колонки (`group_columns`).
    """
    ordered = sorted(words, key=lambda w: w[0])
    heights = sorted(w[3] - w[1] for w in ordered)
    typical = heights[len(heights) // 2] if heights else 0
    limit = max(typical * _GAP_HEIGHTS, width * _GAP_MIN_SHARE)
    segments: List[List[tuple]] = [[ordered[0]]] if ordered else []
    for word in ordered[1:]:
        if word[0] - segments[-1][-1][2] > limit:
            segments.append([word])
        else:
            segments[-1].append(word)
    return segments


def _text_line(line: OcrLine, page: int) -> TextLine:
    return TextLine(
        text=line.text, bbox=list(line.bbox), page=page, confidence=line.confidence,
        rotation=line.rotation, parts=tuple(_text_line(p, page) for p in line.parts),
    )


def _weighted_lines(lines: Sequence[Any]) -> float:
    """
    Средняя уверенность строк, взвешенная по длине текста. Годится и для
    `OcrLine`, и для `TextLine`: обеим нужны только `text` и `confidence`.
    """
    weights = [max(1, len(line.text)) for line in lines]
    total = sum(weights)
    if not total:
        return 0.0
    return round(
        sum(line.confidence * weight for line, weight in zip(lines, weights)) / total, 3
    )


# Память распознанных страниц на время разбора одного документа. Вне
# `ocr_memo()` её нет, и каждый вызов читает страницу заново.
_MEMO: "contextvars.ContextVar[Optional[Dict[tuple, List[OcrLine]]]]" = (
    contextvars.ContextVar("tesseract_page_memo", default=None)
)
# Память общая для потоков параллельного чтения страниц (`_map_pages`).
_MEMO_LOCK = threading.Lock()
# Сбой подготовки листа в текущем чтении этого потока: такое чтение
# в память не попадает (см. `_lines_by_lang`). Свой у каждого потока,
# потому что страницы читаются параллельно.
_READ_STATE = threading.local()


@contextlib.contextmanager
def ocr_memo():
    """
    Одна страница — одно распознавание в пределах блока. Ключ — содержимое
    картинки, а не номер страницы: выправленный уровнем 6 лист или другой
    документ дают другой ключ и читаются заново. Вложенный блок
    пользуется памятью внешнего.
    """
    if _MEMO.get() is not None:
        yield
        return
    token = _MEMO.set({})
    try:
        yield
    finally:
        _MEMO.reset(token)


def _image_digest(image: "Image.Image") -> str:
    """
    Отпечаток пикселей страницы. Лист A1 в 200 dpi — около 100 МБ, поэтому
    хешируется полосами, без второй полной копии в памяти.
    """
    digest = hashlib.blake2b(digest_size=20)
    digest.update(f"{image.mode}|{image.width}x{image.height}".encode("ascii"))
    palette = image.getpalette() if image.mode in ("P", "PA") else None
    if palette:
        digest.update(bytes(palette))
    step = 256
    for top in range(0, image.height, step):
        digest.update(image.crop((0, top, image.width, min(image.height, top + step))).tobytes())
    return digest.hexdigest()
