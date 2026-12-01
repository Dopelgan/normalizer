"""
Быстрый проход загрузки (LADDER_FAST_PASS, карточки N1 и N2 SPEC-fast-pass-ingest).

Только первый приём ревизии (явный `drawing_reading="partial"` от RAG):
лестница режется до уровней 1–4, срезанное пишется в `ladder.fast_pass`,
задача помечает документ `partial`. Переобработка и запрос `full` идут всей
лестницей, офис не помечается, ключ кэша лестницы у быстрого и полного
разбора разный. Крупные листы не идут в Tesseract постранично; лист без
прочитанного штампа дочитывается распознаванием.
"""

from __future__ import annotations

import pytest

from core.config import settings
from core.ladder import drawing_route, result_cache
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

# Пометка задачи для быстрого прохода: первая фаза плюс `fast_pass`
# (только по явному `drawing_reading="partial"` первого приёма ревизии).
PARTIAL = {"drawing_phase": "partial", "fast_pass": True}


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
    """Tesseract по страницам: запоминает пропуски, читает остальные."""

    def __init__(self, pages=1):
        self.calls = 0
        self.skipped = []
        self.pages = pages
        self.failed_pages = []

    def parse_all_pages(self, uri, file_type, skip_pages=None):
        self.calls += 1
        skip = set(skip_pages or ())
        self.skipped.append(skip)
        return [ParsedBlock(type="text", text=f"Текст скана страницы {page} " * 5, page=page,
                            confidence=0.7, is_fallback=True)
                for page in range(1, self.pages + 1) if page not in skip]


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


def test_full_and_reprocess_run_whole_ladder(monkeypatch):
    _flags(monkeypatch)
    ran, result = _ladder(_scan(metadata={"drawing_phase": "full"}))
    assert ran == [4, 5, 6, 7]
    assert "fast_pass" not in result.ladder
    ran, _ = _ladder(_scan())
    assert ran == [4, 5, 6, 7]
    # Первая фаза без явного `drawing_reading="partial"` (переобработка,
    # update той же ревизии, повтор модератором) — вся лестница.
    ran, result = _ladder(_scan(metadata={"drawing_phase": "partial"}))
    assert ran == [4, 5, 6, 7] and "fast_pass" not in result.ladder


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
    assert mineru.calls == 0 and tesseract.skipped == [{1}]
    assert result.blocks == []
    # Страница ни прочитанной, ни пустой не названа: решает задача после штампа.
    assert result.unread_text_pages == [] and result.confirmed_blank_pages == []
    assert result.ladder["fast_pass"] == {"cut_levels": [5], "ocr_skipped_pages": [1]}

    # Лист в пределах потолка и без потолка — Tesseract читает его.
    monkeypatch.setattr(settings, "FAST_PASS_DRAWING_OCR_MAX_PIXELS", 10_000)
    assert router.parse(_scan(genre=GENRE_DRAWING, metadata=PARTIAL, signals=sheet)).blocks
    monkeypatch.setattr(settings, "FAST_PASS_DRAWING_OCR_MAX_PIXELS", 0)
    assert router.parse(_scan(genre=GENRE_DRAWING, metadata=PARTIAL, signals=sheet)).blocks
    assert tesseract.skipped[1:] == [set(), set()]


def test_pixel_cap_only_for_drawings(monkeypatch):
    _flags(monkeypatch)
    monkeypatch.setattr(settings, "FAST_PASS_DRAWING_OCR_MAX_PIXELS", 1000)
    ran, result = _ladder(_scan(metadata=PARTIAL, signals={"width": 100, "height": 50}))
    assert ran == [4]
    assert "ocr_skipped_pages" not in result.ladder["fast_pass"]


def _pdf(sizes) -> bytes:
    fitz = pytest.importorskip("fitz")
    document = fitz.open()
    for width, height in sizes:
        document.new_page(width=width, height=height)
    data = document.tobytes()
    document.close()
    return data


A4, A0 = (595, 842), (2384, 3370)


def test_pixel_cap_per_page_in_pdf(monkeypatch):
    # Три страницы, одна из них — лист A0: Tesseract не читает только A0,
    # остальные страницы того же PDF распознаются.
    _flags(monkeypatch)
    monkeypatch.setattr(settings, "FAST_PASS_DRAWING_OCR_MAX_PIXELS", 20_000_000)
    context = DocumentContext(uri="documents/set.pdf", file_type="pdf", data=_pdf([A4, A0, A4]),
                              metadata=PARTIAL)
    context._classification = Classification(
        source=SOURCE_RASTER, genre=GENRE_DRAWING, raster_quality=0.8,
        signals={"raster_drawing_pages": [1, 2, 3]})
    tesseract = FakeTesseract(pages=3)
    router = LadderRouter([PlainOcrStrategy(provider=tesseract), LayoutStrategy(provider=FakeMinerU())],
                          threshold=0.99)
    result = router.parse(context)
    assert tesseract.skipped == [{2}]
    assert result.pages() == [1, 3]
    assert result.ladder["fast_pass"]["ocr_skipped_pages"] == [2]


def test_tesseract_provider_skips_only_listed_pages(monkeypatch):
    from core.providers.tesseract_fallback import TesseractFallbackProvider

    class Img:
        def close(self):
            pass

    provider = TesseractFallbackProvider.__new__(TesseractFallbackProvider)
    monkeypatch.setattr(settings, "TESSERACT_PAGE_WORKERS", 1)
    monkeypatch.setattr(provider, "_materialize", lambda uri, file_type=None: ("x.pdf", lambda: None),
                        raising=False)
    monkeypatch.setattr(provider, "_treat_as_image", lambda path, file_type=None: False, raising=False)
    monkeypatch.setattr(provider, "_pdf_pages", lambda path: iter([(1, Img()), (2, Img()), (3, Img())]),
                        raising=False)
    read = []

    def blocks(image, page):
        read.append(page)
        return [ParsedBlock(type="text", text="т", page=page)]

    monkeypatch.setattr(provider, "_blocks_from_image", blocks, raising=False)
    assert [b.page for b in provider.parse_all_pages("x.pdf", "pdf", skip_pages={2})] == [1, 3]
    assert read == [1, 3]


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
    # Первая фаза без пометки быстрого прохода — ключ полной лестницы.
    assert key({"lang": "ru", "drawing_phase": "partial"}) == base
    fast = key(partial)
    # Потолок пикселей меняет быстрый результат — и его ключ, но не ключ полного.
    monkeypatch.setattr(settings, "FAST_PASS_DRAWING_OCR_MAX_PIXELS", 1000)
    assert key(partial) != fast and key(full) == base


# --- задача ---------------------------------------------------------------------

def _task(pipeline, monkeypatch, request_id, ladder, enrich=None, **kwargs):
    monkeypatch.setattr(tasks.DrawingProcessor, "enrich_fragments",
                        enrich or (lambda self, fragments, metadata, phase=None: fragments))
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
                     drawing_phase="fast")
    assert document["drawing_reading"] == "partial"
    # Новых имён предупреждений быстрый проход не приносит.
    assert document["warnings"] == []


def test_task_office_not_marked(stub_result, monkeypatch):
    _flags(monkeypatch)
    document = _task(stub_result, monkeypatch, "fp-2", {"chosen_level": 2}, drawing_phase="fast")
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


def test_task_fast_phase_marks_parse_metadata(stub_result, monkeypatch):
    seen = []
    original = tasks.result_cache.parse

    def parse(parser, storage, uri, file_type, metadata, cache_hash):
        seen.append((metadata.get("drawing_phase"), metadata.get("fast_pass")))
        return original(parser, storage, uri, file_type, metadata, cache_hash)

    monkeypatch.setattr(tasks.result_cache, "parse", parse)
    _flags(monkeypatch)
    _task(stub_result, monkeypatch, "fp-m1", {}, drawing_phase="fast")
    _task(stub_result, monkeypatch, "fp-m2", {}, operation="update", drawing_phase="partial")
    _flags(monkeypatch, fast=False)
    _task(stub_result, monkeypatch, "fp-m3", {}, operation="update", drawing_phase="fast")
    assert seen == [("partial", True), ("partial", None), ("partial", None)]


def _stamp(fragments, page=1):
    from core.models.contract import Content, Fragment, Position, Provenance

    return list(fragments) + [Fragment(
        fragment_id=f"doc-stamp-{page:03d}", type="drawing", content=Content(text="Штамп АБВГ.123456.001"),
        position=Position(page=page, bbox=[0.0, 0.0, 1.0, 1.0], order=0),
        confidence=0.9, completeness=0.5,
        provenance=Provenance(method="vlm_full_page", strategy_level=7, source="drawing"),
    )]


def _over_cap(stub_result):
    # Лестница быстрого прохода: единственный лист выше потолка, текста нет.
    stub_result.result.blocks = []
    return {"fast_pass": {"cut_levels": [5], "ocr_skipped_pages": [1]}}


def test_task_over_cap_with_stamp_is_counted(stub_result, monkeypatch):
    from core.providers.tesseract_fallback import TesseractFallbackProvider

    _flags(monkeypatch)
    calls = []
    monkeypatch.setattr(TesseractFallbackProvider, "parse_pages",
                        lambda self, *args, **kwargs: calls.append(args) or [])
    document = _task(stub_result, monkeypatch, "fp-5", _over_cap(stub_result),
                     enrich=lambda self, fragments, metadata, phase=None: _stamp(fragments),
                     drawing_phase="fast")
    assert calls == []
    assert document["drawing_reading"] == "partial"
    # Только прежняя пометка чертёжного фрагмента — в RAG она совещательная.
    assert set(document["warnings"]) <= {"DRAWING_COMPLETENESS_UNKNOWN"} and document["fragments"]
    assert stub_result.result.confirmed_blank_pages == [1]


def test_task_over_cap_failed_stamp_runs_tesseract(stub_result, monkeypatch):
    # Штамп не прочитан (модель не ответила, геометрия выключена): лист не
    # прячется пустым — Tesseract читает его, у документа есть фрагменты.
    from core.providers.tesseract_fallback import TesseractFallbackProvider

    _flags(monkeypatch)
    calls = []

    def parse_pages(self, uri, pages, file_type=None, data=None):
        calls.append(list(pages))
        return [ParsedBlock(type="text", text="Технические требования. Сталь 20. " * 3, page=pages[0],
                            bbox=[0.1, 0.1, 0.9, 0.5], confidence=0.7)]

    monkeypatch.setattr(TesseractFallbackProvider, "parse_pages", parse_pages)
    document = _task(stub_result, monkeypatch, "fp-6", _over_cap(stub_result), drawing_phase="fast")
    assert calls == [[1]]
    assert stub_result.result.confirmed_blank_pages == []
    assert any("Сталь 20" in (f["content"].get("text") or "") for f in document["fragments"])
    assert document["drawing_reading"] == "partial"
    assert not any(w.startswith(("PAGE_COVERAGE_UNKNOWN", "TEXT_NOT_READ")) for w in document["warnings"])


# --- фаза запроса: быстрый проход только по явному partial ---------------------

def _request(**body):
    from core.models.api import BackgroundParseRequest

    return BackgroundParseRequest.model_validate({"request_id": "r", "s3_fileid": ["b/a.pdf"], **body})


def test_api_fast_phase_only_on_explicit_partial(monkeypatch):
    from ingest import api

    assert api.FAST_PHASE == drawing_route.FAST_PHASE
    _flags(monkeypatch)
    # Первый приём ревизии: RAG явно просит partial — быстрый проход.
    assert api.drawing_phase(_request(event_id="ev", drawing_reading="partial")) == "fast"
    # Переобработка, update той же ревизии, повтор модератором: поля нет —
    # обычная первая фаза (вся лестница), как без флага.
    assert api.drawing_phase(_request(event_id="ev")) == "partial"
    assert api.drawing_phase(_request(event_id="ev", operation="update")) == "partial"
    assert api.drawing_phase(_request(event_id="ev", drawing_reading="full")) == "full"
    # Цепочка приёма (без события) — не первая фаза вовсе.
    assert api.drawing_phase(_request(drawing_reading="partial")) == ""
    _flags(monkeypatch, fast=False)
    assert api.drawing_phase(_request(event_id="ev", drawing_reading="partial")) == "partial"


def test_startup_note_names_rag_flags(monkeypatch):
    from core.celery_app import fast_pass_startup_note

    monkeypatch.setattr(settings, "LADDER_FAST_PASS", False)
    assert fast_pass_startup_note() == ""
    _flags(monkeypatch)
    note = fast_pass_startup_note()
    assert "ingestion.drawing_full_read_backlog" in note and "ingestion.drawing_full_read_replace" in note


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


def test_scan_pdf_first_intake_fast_reprocess_full(pipeline, temp_storage, monkeypatch):
    # Скан PDF: первый приём (`drawing_reading="partial"`) — уровень 4 и
    # partial; переобработка той же ревизии (поля нет) — вся лестница;
    # явный `full` — вся лестница и full.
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

    def run(request_id, body, operation="create"):
        ran.clear()
        phase = api.drawing_phase(_request(request_id=request_id, operation=operation, **body))
        init_request_state(request_id, ["file-fp"])
        tasks.process_document(request_id, "file-fp", operation=operation,
                               **({"drawing_phase": phase} if phase else {}))
        return list(ran), get_request_state(request_id)["documents"][0]

    levels, document = run("fp-s", {"event_id": "ev-1", "drawing_reading": "partial"})
    assert levels == [4] and document["drawing_reading"] == "partial"
    levels, document = run("fp-r", {"event_id": "ev-2"}, operation="update")
    assert levels == [4, 5, 6, 7] and "drawing_reading" not in document
    levels, document = run("fp-f", {"event_id": "ev-3", "drawing_reading": "full"}, operation="update")
    assert levels == [4, 5, 6, 7] and document["drawing_reading"] == "full"
