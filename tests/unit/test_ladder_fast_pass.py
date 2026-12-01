"""
Быстрый проход загрузки (LADDER_FAST_PASS, карточка N1 SPEC-fast-pass-ingest).

Лестница фонового запроса первой фазы режется до уровней 1–4, срезанное
пишется в `ladder.fast_pass`, задача помечает документ `partial`; запрос
`full` идёт всей лестницей, офис не помечается, ключ кэша лестницы у
быстрого и полного разбора разный.
"""

from __future__ import annotations

import pytest

from core.config import settings
from core.ladder import result_cache
from core.ladder.base import Strategy
from core.ladder.context import (
    GENRE_DRAWING,
    GENRE_TEXT,
    SOURCE_RASTER,
    Classification,
    DocumentContext,
)
from core.ladder.router import LadderRouter
from core.ladder.strategies.recognition import LayoutStrategy, PlainOcrStrategy
from core.models.parse_result import ParsedBlock, ParseResult
from core.result_aggregator import get_request_state, init_request_state
from ingest import tasks
from tests.unit.test_tasks import pipeline, task_db  # noqa: F401 — фикстуры задачи

PARTIAL = {"drawing_phase": "partial"}


class Level(Strategy):
    """Уровень-заглушка: запоминает запуск, отдаёт одну страницу текста."""

    def __init__(self, level, ran, applies=True):
        self.level, self.name, self.method = level, f"level{level}", "stub"
        self.ran, self.applies = ran, applies

    def applicable(self, context):
        return self.applies

    def run(self, context):
        self.ran.append(self.level)
        block = ParsedBlock(type="text", text=f"уровень {self.level} " * 10, page=1, confidence=0.6)
        return self.build_result([block], source_kind="image", page_count=1,
                                 is_fallback=self.level == 4)


class FakeMinerU:
    """MinerU, которого быстрый проход не должен звать ни разу."""

    def __init__(self):
        self.calls = 0

    def parse(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("MinerU вызван в быстром проходе")

    def prefetch(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("MinerU вызван в быстром проходе")


class FakeTesseract:
    def __init__(self):
        self.calls = 0
        self.failed_pages = []

    def parse_all_pages(self, uri, file_type):
        self.calls += 1
        return [ParsedBlock(type="text", text="Текст скана страницы " * 5, page=1, confidence=0.7,
                            is_fallback=True)]


def _scan(genre=GENRE_TEXT, metadata=None, file_type="jpg", signals=None):
    context = DocumentContext(uri="documents/scan", file_type=file_type,
                              data=b"\xff\xd8\xff" + b"\0" * 64, metadata=metadata)
    context._classification = Classification(source=SOURCE_RASTER, genre=genre, raster_quality=0.8,
                                              signals=dict(signals or {}))
    return context


def _flags(monkeypatch, fast=True, two_phase=True):
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", two_phase)
    monkeypatch.setattr(settings, "LADDER_FAST_PASS", fast)


def _ladder(context, levels=(4, 5, 6, 7)):
    ran = []
    result = LadderRouter([Level(n, ran) for n in levels], threshold=0.99).parse(context)
    return ran, result


# --- лестница -----------------------------------------------------------------

@pytest.mark.parametrize("fast,two_phase", [(False, False), (False, True), (True, False)])
def test_flag_off_ladder_unchanged(monkeypatch, fast, two_phase):
    # Флаг выключен (или без DRAWING_TWO_PHASE): пометка фазы ничего не
    # меняет — те же уровни, тот же выбор, тот же отчёт, что без пометки.
    _flags(monkeypatch, fast=fast, two_phase=two_phase)
    ran_plain, plain = _ladder(_scan())
    ran_phase, phased = _ladder(_scan(metadata=PARTIAL))
    assert ran_plain == ran_phase == [4, 5, 6, 7]
    assert phased.model_dump() == plain.model_dump()
    assert "fast_pass" not in phased.ladder


def test_scan_runs_only_level4_and_never_mineru(monkeypatch):
    _flags(monkeypatch)
    monkeypatch.setattr(settings, "LADDER_PARALLEL_LAYOUT", True)
    mineru, tesseract = FakeMinerU(), FakeTesseract()
    router = LadderRouter(
        [PlainOcrStrategy(provider=tesseract), LayoutStrategy(provider=mineru)], threshold=0.99,
    )
    result = router.parse(_scan(metadata=PARTIAL))
    assert mineru.calls == 0
    assert tesseract.calls == 1
    assert [a["level"] for a in result.ladder["attempts"]] == [4]
    assert result.ladder["fast_pass"] == {"cut_levels": [5]}
    # Отказа MinerU не было: пометки LAYOUT_UNAVAILABLE и деградации нет.
    assert result.degraded == []


def test_scan_cut_levels_recorded(monkeypatch):
    _flags(monkeypatch)
    ran, result = _ladder(_scan(metadata=PARTIAL))
    assert ran == [4]
    assert result.ladder["fast_pass"] == {"cut_levels": [5, 6, 7]}


def test_mineru_down_level_still_counted_as_cut(monkeypatch):
    from core.providers.mineru_parser import MinerUParserProvider

    _flags(monkeypatch)
    monkeypatch.setattr(MinerUParserProvider, "_unavailable_until", 10 ** 12)
    monkeypatch.setattr(settings, "PARSE_LAYOUT_UNAVAILABLE_NOTE", True)
    router = LadderRouter([PlainOcrStrategy(provider=FakeTesseract()), LayoutStrategy(provider=FakeMinerU())],
                          threshold=0.99)
    result = router.parse(_scan(metadata=PARTIAL))
    assert result.ladder["fast_pass"] == {"cut_levels": [5]}
    assert result.degraded == []


def test_full_request_runs_whole_ladder(monkeypatch):
    _flags(monkeypatch)
    ran, result = _ladder(_scan(metadata={"drawing_phase": "full"}))
    assert ran == [4, 5, 6, 7]
    assert "fast_pass" not in result.ladder
    ran, _ = _ladder(_scan())
    assert ran == [4, 5, 6, 7]


def test_office_not_cut(monkeypatch):
    # DOCX: уровни выше 4 к нему не применимы — резать нечего, пометки нет.
    _flags(monkeypatch)
    ran = []
    context = DocumentContext(uri="documents/a.docx", file_type="docx", data=b"PK\x03\x04" + b"\0" * 64,
                              metadata=PARTIAL)
    router = LadderRouter([Level(2, ran), Level(5, ran, applies=False), Level(7, ran, applies=False)],
                          threshold=0.0)
    result = router.parse(context)
    assert ran == [2]
    assert "fast_pass" not in result.ladder


def test_only_high_levels_applicable_runs_them(monkeypatch):
    # Ни одного уровня до 4: быстрый проход не режет — документ не теряется.
    _flags(monkeypatch)
    ran, result = _ladder(_scan(metadata=PARTIAL), levels=(5, 7))
    assert ran == [5, 7]
    assert "fast_pass" not in result.ladder


# --- потолок пикселей листа (N2) -----------------------------------------------

def test_drawing_over_pixel_cap_skips_tesseract(monkeypatch):
    _flags(monkeypatch)
    monkeypatch.setattr(settings, "FAST_PASS_DRAWING_OCR_MAX_PIXELS", 1000)
    tesseract, mineru = FakeTesseract(), FakeMinerU()
    router = LadderRouter([PlainOcrStrategy(provider=tesseract), LayoutStrategy(provider=mineru)],
                          threshold=0.99)
    sheet = {"width": 100, "height": 50}
    result = router.parse(_scan(genre=GENRE_DRAWING, metadata=PARTIAL, signals=sheet))
    assert tesseract.calls == 0 and mineru.calls == 0
    assert result.blocks == []
    # Страница учтена, а не «не прочитана»: TEXT_NOT_READ и PAGE_COVERAGE_UNKNOWN
    # RAG отправил бы в неполные (ручная проверка или без полного чтения).
    assert result.unread_text_pages == [] and result.confirmed_blank_pages == [1]
    report = tasks.page_report(result)
    assert report["coverage_warnings"] == [] and not report["coverage_unknown"]
    assert tasks.build_warnings(result, report["failed_pages"]) == []
    assert result.degraded == []
    assert result.ladder["fast_pass"] == {"cut_levels": [5], "ocr_skipped_pixels": 5000}

    # Лист в пределах потолка — Tesseract читает, как без потолка.
    monkeypatch.setattr(settings, "FAST_PASS_DRAWING_OCR_MAX_PIXELS", 10_000)
    result = router.parse(_scan(genre=GENRE_DRAWING, metadata=PARTIAL, signals=sheet))
    assert tesseract.calls == 1 and result.blocks
    # 0 — без потолка.
    monkeypatch.setattr(settings, "FAST_PASS_DRAWING_OCR_MAX_PIXELS", 0)
    router.parse(_scan(genre=GENRE_DRAWING, metadata=PARTIAL, signals=sheet))
    assert tesseract.calls == 2


def test_pixel_cap_only_for_drawings(monkeypatch):
    _flags(monkeypatch)
    monkeypatch.setattr(settings, "FAST_PASS_DRAWING_OCR_MAX_PIXELS", 1000)
    ran, result = _ladder(_scan(metadata=PARTIAL, signals={"width": 100, "height": 50}))
    assert ran == [4]
    assert "ocr_skipped_pixels" not in result.ladder["fast_pass"]


# --- ключ кэша лестницы ---------------------------------------------------------

def test_cache_key_fast_differs_from_full(monkeypatch):
    partial = {"lang": "ru", **PARTIAL}
    full = {"lang": "ru"}
    key = lambda metadata: result_cache.cache_key("f" * 64, "pdf", metadata)  # noqa: E731
    base, base_partial = key(full), key(partial)
    # Флаг выключен — ключи прежние.
    monkeypatch.setattr(settings, "LADDER_FAST_PASS", True)
    assert key(full) == base and key(partial) == base_partial
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", True)
    assert key(full) == base
    assert key(partial) != key(full)
    fast = key(partial)
    # Потолок пикселей меняет быстрый результат — и его ключ, но не ключ полного.
    monkeypatch.setattr(settings, "FAST_PASS_DRAWING_OCR_MAX_PIXELS", 1000)
    assert key(partial) != fast and key(full) == base


# --- задача ---------------------------------------------------------------------

def _task(pipeline, monkeypatch, request_id, ladder, **kwargs):
    monkeypatch.setattr(tasks.DrawingProcessor, "enrich_fragments",
                        lambda self, fragments, metadata, phase=None: fragments)
    pipeline.result.ladder = ladder
    init_request_state(request_id, ["file-fp"])
    tasks.process_document(request_id, "file-fp", **kwargs)
    return get_request_state(request_id)["documents"][0]


@pytest.fixture
def stub_result(pipeline):
    assert isinstance(pipeline.result, ParseResult)
    return pipeline


def test_task_marks_cut_result_partial(stub_result, monkeypatch):
    _flags(monkeypatch)
    document = _task(stub_result, monkeypatch, "fp-1", {"fast_pass": {"cut_levels": [5, 6]}},
                     drawing_phase="partial")
    assert document["drawing_reading"] == "partial"
    # Новых имён предупреждений быстрый проход не приносит.
    assert document["warnings"] == []


def test_task_office_not_marked(stub_result, monkeypatch):
    _flags(monkeypatch)
    document = _task(stub_result, monkeypatch, "fp-2", {"chosen_level": 2}, drawing_phase="partial")
    assert "drawing_reading" not in document


def test_task_full_request_is_full(stub_result, monkeypatch):
    _flags(monkeypatch)
    document = _task(stub_result, monkeypatch, "fp-3", {"chosen_level": 5},
                     operation="update", drawing_phase="full")
    assert document["drawing_reading"] == "full"


def test_task_flag_off_not_marked(stub_result, monkeypatch):
    _flags(monkeypatch, fast=False)
    # Даже чужой отчёт со срезом без флага фазы не ставит (фаза не запрошена).
    document = _task(stub_result, monkeypatch, "fp-4", {"fast_pass": {"cut_levels": [5]}})
    assert "drawing_reading" not in document


# --- фаза по умолчанию: любой первый фоновый запрос RAG ------------------------

def _scan_pdf() -> bytes:
    fitz = pytest.importorskip("fitz")
    image = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 400, 300), 0)
    image.clear_with(255)
    document = fitz.open()
    page = document.new_page(width=595, height=842)
    page.insert_image(page.rect, pixmap=image)
    data = document.tobytes()
    document.close()
    return data


def test_scan_pdf_without_phase_is_cut_and_partial(pipeline, temp_storage, monkeypatch):
    # Первый фоновый запрос RAG (событие есть, `drawing_reading` не задан) —
    # первая фаза для любого файла, не только для чертежа: скан PDF идёт
    # уровнем 4 и помечается partial. Явный `full` — вся лестница.
    from core.models.api import BackgroundParseRequest
    from core.ladder.router import LadderParserProvider
    from ingest import api

    _flags(monkeypatch)
    temp_storage.write_file("documents/file-fp.pdf", _scan_pdf())
    ran = []
    router = LadderRouter([Level(n, ran) for n in (4, 5, 6, 7)], threshold=0.99)
    monkeypatch.setattr(tasks.DocumentParserFactory, "get_parser",
                        staticmethod(lambda storage=None: LadderParserProvider(storage, router=router)))
    monkeypatch.setattr(tasks.DrawingProcessor, "enrich_fragments",
                        lambda self, fragments, metadata, phase=None: fragments)

    first = BackgroundParseRequest.model_validate(
        {"request_id": "fp-s", "s3_fileid": ["file-fp"], "event_id": "ev-1"})
    phase = api.drawing_phase(first)
    assert phase == "partial"
    init_request_state("fp-s", ["file-fp"])
    tasks.process_document("fp-s", "file-fp", drawing_phase=phase)
    assert ran == [4]
    assert get_request_state("fp-s")["documents"][0]["drawing_reading"] == "partial"

    full = BackgroundParseRequest.model_validate(
        {"request_id": "fp-f", "s3_fileid": ["file-fp"], "event_id": "ev-2", "operation": "update",
         "drawing_reading": "full"})
    ran.clear()
    init_request_state("fp-f", ["file-fp"])
    tasks.process_document("fp-f", "file-fp", operation="update", drawing_phase=api.drawing_phase(full))
    assert ran == [4, 5, 6, 7]
    assert get_request_state("fp-f")["documents"][0]["drawing_reading"] == "full"
