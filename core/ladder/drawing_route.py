"""
Спор чертёжного разбора и сплошного распознавания на листе-картинке.

Зачем отдельный шаг. Лестница сравнивает уровни по числу символов, а на скане
чертежа это число у структурного разбора почти нулевое: MinerU возвращает лист
одной картинкой, и надписи, штамп, таблицы и весь текст листа читает модель
позже, в `DrawingProcessor`. На момент сравнения непрочитанный лист
соревнуется со сплошным распознаванием и проигрывает всегда: 0 символов
против 1692. В индекс уезжали строки Tesseract по чертежу, документ считался
разобранным фоллбэком, а вырезки видов моделью не читались вовсе.

Поэтому решение разнесено на два шага (флаг `LADDER_DRAWING_OVER_OCR`):

1. В лестнице (`deferred`): лист-картинка, который растровый детектор считает
   чертежом, не проигрывает распознаванию из-за числа символов. Лучший
   результат распознавания остаётся в запасе (`ParseResult.fallback_reserve`).
   Работает только вместе с `DRAWING_IMAGE_FULL_READ`: без него лист целиком
   не переписывается, и сравнивать с распознаванием было бы нечего.
2. После чтения листа моделью (`settle`): объём считается по тому, что
   чертёжная ветка действительно принесла, — текст листа, поля, таблицы.
   Если она не прочитала ничего или принесла меньше `LADDER_CONTENT_KEEP_RATIO`
   от распознавания, текст распознавания возвращается в документ: бедный
   разбор не выдаётся за полный.

С `LADDER_STRUCTURE_OVER_LENGTH` победителя определяет состав прочитанного, а
не объём (`core/ladder/structure.py`), и ни один признак качества не зовёт
человека: лист, прочитанный плохо, нужно прочитать заново, а решают люди не
это (куда документ относится, как называется, какая редакция старше). Причины
повторного чтения собирает `reprocess_candidate`.

Объём считается осторожно. Поля и таблицы чертежа повторяют переписанный текст
листа, а вырезка вида повторяет лист, поэтому на страницу берётся одно лучшее
чтение, а не сумма всех: иначе один и тот же размер считался бы трижды.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

from core import filetypes
from core.config import settings
from core.ladder.base import text_chars
from core.ladder.context import GENRE_DRAWING, SOURCE_RASTER, DocumentContext
from core.ladder.structure import drawing_structure, picture_only
from core.models.contract import Fragment
from core.models.parse_result import ParseResult

logger = logging.getLogger(__name__)

# Предупреждение документа: чертёжный разбор листа беднее распознавания.
WARNING_THIN = "DRAWING_ROUTE_THINNER_THAN_OCR"

# Разбор уложился в допуск `LADDER_CONTENT_KEEP_RATIO`, но символов в нём
# всё равно меньше, чем выдало распознавание. Текст распознавания при этом
# не возвращается — иначе допуск не имел бы смысла, — поэтому недостача
# обязана быть видна: без неё лист, прочитанный наполовину, уходит как
# полный и молча.
WARNING_THIN_KEPT = "DRAWING_ROUTE_THINNER_KEPT"

_TITLE_BLOCK = "title_block"


@dataclass
class Volume:
    """Что принёс разбор листа — в тех единицах, в которых чертёж читают."""

    chars: int = 0             # символы без пробелов, лучшее чтение на страницу
    fields: int = 0            # поля чертежа: размеры, допуски, графы штампа
    tables: int = 0            # таблицы листа, прочитанные моделью
    table_rows: int = 0
    transcript_lines: int = 0  # строки переписанного текста листа

    @property
    def read(self) -> int:
        """Сколько единиц прочитала чертёжная ветка; ноль — лист не прочитан."""
        return self.fields + self.table_rows + self.transcript_lines

    def as_dict(self) -> Dict[str, int]:
        return {**asdict(self), "read": self.read}


def deferred(context: DocumentContext) -> bool:
    """
    Лист прочитает чертёжная ветка, и число символов у разбора с детекцией
    областей о потере текста не говорит. Только картинка: у скана PDF листов
    много, среди них бывают страницы текста, и там счёт символов — честная
    проверка сохранности.
    """
    # Без полного чтения листа-картинки модель читает только вырезки, текста
    # листа нет, и сверка почти всегда возвращала бы распознавание обратно.
    if not (settings.LADDER_DRAWING_OVER_OCR and settings.DRAWING_IMAGE_FULL_READ):
        return False
    if context.kind != filetypes.KIND_IMAGE:
        return False
    classification = context.classification
    return (classification.source == SOURCE_RASTER
            and classification.genre == GENRE_DRAWING)


# Уровни, которые растровый чертёж пропускает (LADDER_SKIP_OCR_ON_RASTER_DRAWING):
# сплошное распознавание и восстановление с повторным MinerU.
OCR_LEVELS = (4, 6)
_LAYOUT_LEVEL = 5


def skip_ocr_levels(context: DocumentContext, levels: List[int]) -> bool:
    """
    Пропустить уровни 4 и 6 (LADDER_SKIP_OCR_ON_RASTER_DRAWING): файл —
    растровый чертёж по классификации, чертёжная ветка прочитает его целиком
    (картинка — DRAWING_IMAGE_FULL_READ, скан PDF — DRAWING_PDF_FULL_READ),
    и уровень 5 в лестнице есть: без него разбору не из чего было бы выбрать.
    """
    if not settings.LADDER_SKIP_OCR_ON_RASTER_DRAWING:
        return False
    if _LAYOUT_LEVEL not in levels:
        return False
    classification = context.classification
    if classification.source != SOURCE_RASTER or classification.genre != GENRE_DRAWING:
        return False
    if context.kind == filetypes.KIND_IMAGE:
        return bool(settings.DRAWING_IMAGE_FULL_READ)
    if context.kind == filetypes.KIND_PDF:
        return bool(settings.DRAWING_PDF_FULL_READ)
    return False


def skipped_ocr_levels(context: DocumentContext) -> Tuple[int, ...]:
    """
    Какие уровни пропускает растровый чертёж, когда `skip_ocr_levels` да.
    Первая фаза (DRAWING_TWO_PHASE): лист моделью целиком не читается, и
    искать документ до второй фазы можно только по распознаванию — уровень 4
    (Tesseract, процессор) идёт; уровень 6 (повторный MinerU, видеокарта)
    пропускается и здесь.
    """
    if phase1_keeps_ocr(context.metadata):
        return (6,)
    return OCR_LEVELS


def phase1_keeps_ocr(metadata) -> bool:
    """
    Разбор первой фазы двухфазного чтения: уровни распознавания не
    пропускаются. Только с флагом и только когда задача пометила разбор
    (`metadata["drawing_phase"] == "partial"`). С LADDER_FAST_PASS лестница
    режется до уровня 4 раньше (`fast_pass`, `LadderRouter._parse`): пропуск
    распознавания без уровня 5 не действует, и лист читает только Tesseract
    (выше FAST_PASS_DRAWING_OCR_MAX_PIXELS — после штампа и только без него).
    """
    # Режим без модели (DRAWING_DEFER_VLM) — та же первая фаза: лист моделью не читается,
    # и распознавание растрового листа не пропускается.
    return bool((settings.DRAWING_TWO_PHASE or settings.DRAWING_DEFER_VLM)
                and settings.LADDER_SKIP_OCR_ON_RASTER_DRAWING
                and (metadata or {}).get("drawing_phase") == "partial")


# Уровни быстрого прохода (LADDER_FAST_PASS): текстовый слой, таблицы
# офиса и Tesseract. MinerU, восстановление и модель — полному чтению.
FAST_PASS_MAX_LEVEL = 4
# Фаза задачи «быстрый проход»: первая фаза плюс лестница до уровня 4.
# Ставится только по явному `drawing_reading="partial"` (`ingest/api.py`);
# наружу, в поле `drawing_reading`, выходит как "partial".
FAST_PHASE = "fast"

_fast_pass_warned = False


def fast_pass(metadata) -> bool:
    """
    Разбор быстрого прохода (LADDER_FAST_PASS): задача пометила его
    (`metadata["fast_pass"]`) только по явному `drawing_reading="partial"`
    первого приёма ревизии, и только вместе с первой фазой
    (`drawing_phase="partial"`, DRAWING_TWO_PHASE). Флаг без
    DRAWING_TWO_PHASE не действует — один раз на процесс об этом пишется
    предупреждение.
    """
    global _fast_pass_warned
    if not settings.LADDER_FAST_PASS:
        return False
    if not settings.DRAWING_TWO_PHASE:
        if not _fast_pass_warned:
            _fast_pass_warned = True
            logger.warning("LADDER_FAST_PASS включён без DRAWING_TWO_PHASE — быстрый проход не действует")
        return False
    metadata = metadata or {}
    return metadata.get("drawing_phase") == "partial" and metadata.get("fast_pass") is True


def _sheet_candidates(context: DocumentContext) -> List[int]:
    """
    Страницы-листы, штамп которых прочитает первая фаза ветки чертежей
    (тот же выбор, что `DrawingProcessor._sheet_page_list`): листы по
    страницам (DRAWING_SHEETS_PER_PAGE), иначе чертёжные страницы растрового
    чертежа. Пусто — штампа не будет, и Tesseract пропускать нельзя.
    """
    classification = context.classification
    if classification.source != SOURCE_RASTER:
        return []
    signals = classification.signals or {}
    if context.kind == filetypes.KIND_IMAGE:
        return [1] if classification.genre == GENRE_DRAWING else []
    if context.kind != filetypes.KIND_PDF:
        return []
    if settings.DRAWING_SHEETS_PER_PAGE and signals.get("raster_sheet_pages"):
        return [int(page) for page in signals["raster_sheet_pages"]]
    if classification.genre != GENRE_DRAWING:
        return []
    return [int(page) for page in (signals.get("raster_drawing_pages") or signals.get("drawing_pages") or [])]


def fast_pass_over_cap_pages(context: DocumentContext) -> List[int]:
    """
    Быстрый проход: страницы-листы крупнее FAST_PASS_DRAWING_OCR_MAX_PIXELS
    (картинка — свой размер, скан PDF — страница при `OCR_DPI`). Только они
    не идут в Tesseract — остальные страницы того же файла читаются как
    обычно. Лист, штамп которого потом не прочитается, задача дочитает
    распознаванием (`ingest/tasks.py::_fast_pass_skipped_pages`).
    """
    cap = int(settings.FAST_PASS_DRAWING_OCR_MAX_PIXELS or 0)
    if cap <= 0:
        return []
    candidates = _sheet_candidates(context)
    if not candidates:
        return []
    if context.kind == filetypes.KIND_IMAGE:
        signals = context.classification.signals or {}
        pixels = int(signals.get("width") or 0) * int(signals.get("height") or 0)
        return [1] if pixels > cap else []
    try:
        import pymupdf
    except ImportError:  # pragma: no cover
        try:
            import fitz as pymupdf
        except ImportError:
            return []
    scale = float(settings.OCR_DPI) / 72.0
    wanted = set(candidates)
    over: List[int] = []
    try:
        document = pymupdf.open(stream=context.data, filetype="pdf")
        try:
            for index, page in enumerate(document, start=1):
                if index not in wanted:
                    continue
                rect = page.rect
                if int(abs(rect.width) * scale) * int(abs(rect.height) * scale) > cap:
                    over.append(index)
        finally:
            document.close()
    except Exception as exc:  # noqa: BLE001 — размер не узнан: потолок не действует
        logger.debug("Размер листов %s не определён: %s", context.uri, exc)
        return []
    return over


def unread_frame_sheet(context: DocumentContext, result: ParseResult) -> bool:
    """
    Лист с рамкой формата, который разбор вернул картинкой, ничего не прочитав.

    Жанр листа ставит растровый детектор по числу длинных линий и полос
    строк, и плотный лист он называет страницей текста: у СМ1638 при рамке
    формата нашлось 2 длинных линии вместо трёх и 7 полос строк, род листа —
    `text_scan`, и `deferred` на него не включался.

    Но одной рамки мало. Рамку детектор находит и на обычной странице с
    таблицами — по аудиту прода на 595 листах из 4771, среди них договоры,
    банковские гарантии и программы обеспечения качества, — и лист
    фотографии письма с печатной рамкой выиграть спор не должен. Поэтому
    нужен второй признак, и приходит он от другого механизма: разбор с
    детекцией областей вернул лист одной картинкой и не взял с него ни
    строки (`structure.picture_only`). Страницу текста MinerU читает, а
    чертёж отдаёт картинкой — и только во втором случае счёт символов
    сравнивает непрочитанный лист с распознаванием.

    Читает такой лист всё равно чертёжная ветка, по той же рамке
    (`DrawingProcessor._full_read_image`): условие здесь то же, что у ветки,
    иначе два шага одного конвейера считают лист разным.
    """
    if not settings.LADDER_STRUCTURE_OVER_LENGTH:
        return False
    if not (settings.LADDER_DRAWING_OVER_OCR and settings.DRAWING_IMAGE_FULL_READ):
        return False
    if context.kind != filetypes.KIND_IMAGE:
        return False
    classification = context.classification
    if classification.source != SOURCE_RASTER or classification.genre == GENRE_DRAWING:
        return False
    return has_sheet_frame(classification) and picture_only(result)


def has_sheet_frame(classification) -> bool:
    """Растровый детектор видит на листе рамку формата."""
    signals = classification.signals or {}
    return bool(signals.get("frame") or signals.get("thin_line_frame"))


def volume(fragments: List[Fragment]) -> Volume:
    """Объём разобранного: текст и таблицы суммой, чертёж — лучшим чтением листа."""
    total = Volume()
    best_drawing: Dict[int, int] = {}
    for fragment in fragments:
        content = fragment.content
        text = _chars(content.text)
        if fragment.type != "drawing":
            total.chars += text
            if content.table_data is not None:
                total.chars += _chars(content.table_data.headers) + _chars(content.table_data.rows)
            continue

        fields = content.structured_drawing_fields or []
        payload = content.structured_payload or {}
        # Таблица штампа уже разложена по полям: второй раз не считается.
        tables = [t for t in payload.get("tables") or [] if t.get("kind") != _TITLE_BLOCK]
        rows = [row for table in tables for row in table.get("rows") or []]
        total.fields += len(fields)
        total.tables += len(tables)
        total.table_rows += len(rows)
        total.transcript_lines += int(payload.get("transcript_line_count") or 0)

        structured = sum(_chars(f.value) + _chars(f.tolerance) for f in fields) + _chars(rows)
        page = fragment.position.page if fragment.position is not None else 0
        best_drawing[page] = max(best_drawing.get(page, 0), text, structured)
    total.chars += sum(best_drawing.values())
    return total


def settle(
    fragments: List[Fragment],
    parse_result: ParseResult,
    metadata: Dict[str, Any],
    normalizer,
    phase1: bool = False,
) -> Tuple[List[Fragment], Dict[str, Dict[str, Any]]]:
    """
    Сверка после чтения листа моделью. Возвращает фрагменты документа и
    служебные пометки возвращённых фрагментов распознавания (по их id).

    Чертёжный разбор остаётся победителем, если прочитал хоть что-то и не
    потерял больше допустимого относительно распознавания. Иначе возвращается
    текст распознавания: добавляется к тому, что есть, ничего не заменяя, —
    итог не беднее того, что выдало бы распознавание само.

    `phase1` — первая фаза двухфазного чтения (DRAWING_TWO_PHASE): лист
    прочитан только штампом, сверять нечего — см. `_settle_phase1`.
    """
    if phase1:
        return _settle_phase1(fragments, parse_result, metadata, normalizer)
    reserve = parse_result.fallback_reserve
    if reserve is None:
        return fragments, {}

    got = volume(fragments)
    reserve_chars = text_chars(reserve)
    found = drawing_structure(fragments)
    # Нижняя граница объёма. Состав решает, кто старше, но отбрасывать
    # вдвое более богатое чтение из-за двух полей нельзя: порог на состав
    # можно перешагнуть и случайно — спасённая надпись, число, принятое за
    # размер. Граница ничего не отнимает: при её срабатывании чертёжный
    # разбор из документа не убирается, к нему добавляется текст
    # распознавания, то есть итог заведомо не беднее любого из двух чтений.
    # На корпусе прода (14 прочитанных листов) она не срабатывает ни разу:
    # разбор держит от 1.4 до 7 раз больше символов, чем запас.
    floor = reserve_chars * settings.LADDER_CONTENT_KEEP_RATIO
    enough_text = got.chars >= floor
    if settings.LADDER_STRUCTURE_OVER_LENGTH:
        # Решает состав прочитанного, а не объём. Плоский текст полей листа
        # не возвращает вовсе, поэтому чертёжный разбор с полями старше
        # распознавания почти при любом числе символов — но не ниже границы.
        won = found.structured and enough_text
    else:
        won = got.read > 0 and got.chars >= reserve_chars * settings.LADDER_CONTENT_KEEP_RATIO
    # Ключи исхода пишутся всегда, в том числе ложными значениями: по ним
    # качество разбора считают запросом к БД, а ключ, которого при хорошем
    # исходе нет, в запросе неотличим от разбора, где сверки не было вовсе.
    outcome: Dict[str, Any] = {
        "won": won,
        "volume": got.as_dict(),
        "structure": found.as_dict(),
        "reserve_strategy": reserve.parser_name,
        "reserve_chars": reserve_chars,
        # Лист опознан не полностью: ни штампа, ни обозначения.
        "thin_structure": bool(won and settings.LADDER_STRUCTURE_OVER_LENGTH
                               and not found.complete),
        # Разбор оставлен победителем, но символов в нём меньше, чем у
        # распознавания.
        "thinner_kept": bool(won and got.chars < reserve_chars),
        # Чертёжная ветка проиграла сверку: текст распознавания возвращён.
        "lost": not won,
        # Состав чертёжный, а символов меньше нижней границы объёма: разбор
        # остался в документе, но текст распознавания к нему возвращён.
        "below_content_floor": bool(settings.LADDER_STRUCTURE_OVER_LENGTH
                                    and found.structured and not enough_text),
    }
    parse_result.ladder["drawing_route"] = outcome
    parse_result.fallback_reserve = None
    if won:
        logger.info(
            "Лист прочитан чертёжной веткой: символов %d (полей %d, строк текста %d, "
            "строк таблиц %d) против %d у распознавания; состав: штамп %s, "
            "обозначение %s, величин %d, надписей видов %d",
            got.chars, got.fields, got.transcript_lines, got.table_rows, reserve_chars,
            found.title_block, found.designation, found.dimensions, found.view_titles,
        )
        if settings.LADDER_STRUCTURE_OVER_LENGTH and not found.complete:
            # Поля есть, а штампа и обозначения на листе прочитать не
            # удалось. Человеку такой лист показывать незачем: решать тут
            # нечего — либо штампа на листе нет (обрезанный лист, вырезка,
            # схема), либо модель его не нашла, и тогда нужен повторный
            # разбор, а не чужие глаза. Разбор принимается как есть, а
            # недочитанный штамп остаётся измеримым в `drawing_route`:
            # по нему видно, сколько таких листов в установке, и это повод
            # править чтение штампа, а не звать человека к каждому листу.
            logger.info(
                "Лист %s прочитан без штампа и обозначения: полей %d, величин %d, "
                "надписей видов %d — разбор принят",
                metadata.get("source_path") or "?", found.fields,
                found.dimensions, found.view_titles,
            )
            return fragments, {}
        if got.chars < reserve_chars:
            # Недостача в допуске: текст распознавания не возвращается, но
            # документ уходит на проверку с этой строкой в предупреждениях.
            note = (
                f"чертёжный разбор короче распознавания: {got.chars} символов "
                f"против {reserve_chars} у {reserve.parser_name} — "
                "оставлен разбор чертежа"
            )
            outcome["note"] = note
            parse_result.degraded = list(dict.fromkeys(
                list(parse_result.degraded) + [note]
            ))
            logger.warning(
                "Лист %s прочитан короче распознавания: %s",
                metadata.get("source_path") or "?", note,
            )
        return fragments, {}

    if outcome["below_content_floor"]:
        note = (
            f"чертёжный разбор ниже границы объёма: {got.chars} символов при "
            f"границе {floor:.0f} ({reserve_chars} у {reserve.parser_name}) — "
            "разбор чертежа оставлен, текст распознавания возвращён рядом"
        )
    elif settings.LADDER_STRUCTURE_OVER_LENGTH:
        note = (
            "чертёжный разбор без структуры: полей "
            f"{found.fields}, штамп {'есть' if found.title_block else 'нет'}, "
            f"обозначение {'есть' if found.designation else 'нет'}, величин "
            f"{found.dimensions} — текст распознавания "
            f"({reserve_chars} символов, {reserve.parser_name}) сохранён"
        )
    else:
        note = (
            f"чертёжный разбор беднее распознавания: {got.chars} символов "
            f"(прочитано единиц: {got.read}) против {reserve_chars} у {reserve.parser_name} — "
            "текст распознавания сохранён"
        )
    # Пометка деградации до нормализации запаса: с ней его фрагменты уходят
    # на проверку, как и при обычной победе фоллбэка.
    reserve.degraded = list(dict.fromkeys(list(reserve.degraded) + [note]))
    parse_result.degraded = list(dict.fromkeys(list(parse_result.degraded) + [note]))
    parse_result.ladder["fallback_won"] = True
    parse_result.ladder["degraded"] = list(parse_result.degraded)
    logger.warning("Разбор %s деградировал: %s", metadata.get("source_path") or "?", note)

    restored, flags = normalizer.normalize_with_flags(reserve, metadata)
    known = {fragment.fragment_id for fragment in fragments}
    extra_flags: Dict[str, Dict[str, Any]] = {}
    for fragment, flag in zip(restored, flags):
        if fragment.fragment_id in known:
            # Тот же текст на той же странице уже есть в документе.
            continue
        fragment.review_required = True
        fragments.append(fragment)
        extra_flags[fragment.fragment_id] = flag
    outcome["restored_fragments"] = len(extra_flags)
    return fragments, extra_flags


def _settle_phase1(
    fragments: List[Fragment],
    parse_result: ParseResult,
    metadata: Dict[str, Any],
    normalizer,
) -> Tuple[List[Fragment], Dict[str, Dict[str, Any]]]:
    """
    Первая фаза: текст лестницы (распознавание, текстовый слой) всегда
    остаётся в документе рядом с фрагментом штампа. Ни пометки деградации,
    ни предупреждений, ни вызова человека: лист не прочитан плохо, он ждёт
    полного чтения. Любое новое имя предупреждения потребитель (RAG,
    `completeness.py`) отправил бы на ручную проверку — каждый лист первой фазы.
    """
    outcome: Dict[str, Any] = {"phase1": True, "won": False, "lost": False}
    parse_result.ladder["drawing_route"] = outcome
    reserve = parse_result.fallback_reserve
    parse_result.fallback_reserve = None
    if reserve is None:
        return fragments, {}
    restored, flags = normalizer.normalize_with_flags(reserve, metadata)
    known = {fragment.fragment_id for fragment in fragments}
    extra_flags: Dict[str, Dict[str, Any]] = {}
    for fragment, flag in zip(restored, flags):
        if fragment.fragment_id in known:
            continue
        fragments.append(fragment)
        extra_flags[fragment.fragment_id] = flag
    outcome["restored_fragments"] = len(extra_flags)
    logger.info("Первая фаза %s: текст лестницы оставлен в документе (%s, фрагментов %d)",
                metadata.get("source_path") or "?", reserve.parser_name, len(extra_flags))
    return fragments, extra_flags


def phase1(parse_result: ParseResult) -> bool:
    """Лист прочитан первой фазой: исход сверки — не проигрыш, а отсрочка."""
    return bool((parse_result.ladder or {}).get("drawing_route", {}).get("phase1"))


def lost(parse_result: ParseResult) -> bool:
    """Чертёжная ветка получила лист и проиграла сверку: документ не полон."""
    route = (parse_result.ladder or {}).get("drawing_route", {})
    # Первая фаза пишет `won: false`, но не проиграла: лист ждёт полного чтения.
    return route.get("won") is False and not route.get("phase1")


def thinner_kept(parse_result: ParseResult) -> bool:
    """
    Разбор оставлен победителем, но символов в нём меньше, чем у распознавания.

    Недочитанный штамп эту недостачу поглощает: лист, который не опознан,
    и так записан на повторное чтение, а второе имя той же причины добавило
    бы документу предупреждение — то есть вернуло бы его человеку на стороне
    потребителя. В самом исходе оба факта лежат рядом и считаются оба.
    """
    route = (parse_result.ladder or {}).get("drawing_route", {})
    return bool(route.get("thinner_kept")) and not route.get("thin_structure")


# Признаки качества, которые лечатся повторным чтением листа, а не человеком:
# модель не прочитала лист, прочитала его короче распознавания, не нашла
# штампа, не успела в бюджет времени. Все четыре — про то, как прошло чтение,
# и ни один не требует решения, которое может принять только человек.
#: Причина повторного чтения, а не предупреждение документа: штамп и
#: обозначение на листе прочитать не удалось.
THIN_STRUCTURE = "DRAWING_ROUTE_THIN_STRUCTURE"

REPROCESS_WARNINGS = (
    WARNING_THIN,
    WARNING_THIN_KEPT,
    "DRAWING_NOT_RECOGNIZED",
    "DRAWING_SKIPPED_NO_TIME",
    "DRAWING_SHEETS_SKIPPED",
)


def reprocess_candidate(warnings: List[str], parse_result: ParseResult) -> List[str]:
    """
    Причины, по которым документ стоит прочитать заново.

    Пусто — перечитывать нечего. Непустое значение уезжает в
    `documents.extra_data.quality_reprocess`, и по нему документы отбираются
    на повторное чтение запросом к БД, а не руками: ни одна из причин не
    требует человека, и держать их в очереди проверки незачем.
    """
    found = [warning for warning in dict.fromkeys(warnings)
             if warning.startswith(REPROCESS_WARNINGS)]
    if thin_structure(parse_result):
        # Предупреждением документа недочитанный штамп не становится:
        # предупреждение уехало бы потребителю и вернулось бы человеком.
        found.append(THIN_STRUCTURE)
    return found


def thin_structure(parse_result: ParseResult) -> bool:
    """
    Разбор чертёжный, но штампа и обозначения на листе прочитать не удалось.

    Наблюдение, а не повод звать человека: смотреть ему тут нечего, решать
    нечего, а недочитанный штамп лечится повторным чтением листа. Признак
    нужен, чтобы такие листы можно было посчитать в установке.
    """
    route = (parse_result.ladder or {}).get("drawing_route", {})
    return bool(route.get("thin_structure"))


def _chars(value: Any) -> int:
    """Символы без пробелов в значении любой вложенности (строка, строки таблицы)."""
    if value is None:
        return 0
    if isinstance(value, dict):
        return sum(_chars(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_chars(item) for item in value)
    return len("".join(str(value).split()))
