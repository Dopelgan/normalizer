"""Режим загрузки без модели (DRAWING_DEFER_VLM): ни одного вызова модели по чертежам,
документ уходит "partial" — RAG поставит его в очередь полного чтения."""

import pytest

from core.config import settings
from tests.unit.test_drawing_two_phase import (  # noqa: F401 — фикстуры задачи
    FULL_FLAGS,
    META,
    RecordingQwen,
    _crop_fragment,
    _ocr_fragment,
    _run,
    _storage,
    phased,
    pipeline,
    process_doc,
    task_db,
)
from core.result_aggregator import get_request_state, init_request_state

pytest.importorskip("PIL")

DEFER = {**FULL_FLAGS, "DRAWING_DEFER_VLM": True, "DRAWING_STAMP_ALL_PAGES": True}


def test_defer_makes_no_model_call_and_marks_deferred(temp_storage, monkeypatch):
    document, qwen, processor = _run(temp_storage, monkeypatch, DEFER, with_crop=True, phase="partial")
    assert qwen.calls == []
    assert processor.phase1_deferred is True
    by_id = {f["fragment_id"]: f for f in document["fragments"]}
    # Текст лестницы остаётся, вырезка ждёт полного чтения картинкой, без пометок.
    assert by_id["doc-frag-001"]["type"] == "text"
    assert by_id["doc-frag-002"]["type"] == "image"
    for fragment in document["fragments"]:
        assert not fragment["warnings"] and not fragment["review_required"]


def test_defer_raster_sheet_is_not_unrecognized(temp_storage, monkeypatch):
    from core.drawing_processor import DrawingProcessor

    for name, value in DEFER.items():
        monkeypatch.setattr(settings, name, value)
    qwen = RecordingQwen()
    processor = DrawingProcessor(_storage(temp_storage), qwen=qwen)
    fragments = processor.enrich_fragments([_ocr_fragment()], dict(META), phase="partial")
    assert qwen.calls == []
    assert processor.phase1_deferred is True
    assert not fragments[0].warnings and not fragments[0].review_required
    assert "DRAWING_NOT_RECOGNIZED" not in fragments[0].warnings


def test_defer_without_phase_reads_as_before(temp_storage, monkeypatch):
    # Без фазы (запрос без события) флаг не действует: прежнее чтение.
    _, qwen, processor = _run(temp_storage, monkeypatch, {**FULL_FLAGS, "DRAWING_DEFER_VLM": True},
                              with_crop=True)
    assert qwen.calls
    assert processor.phase1_deferred is False


def test_phase1_keeps_ocr_in_defer_mode(monkeypatch):
    from core.ladder import drawing_route

    monkeypatch.setattr(settings, "LADDER_SKIP_OCR_ON_RASTER_DRAWING", True)
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", False)
    monkeypatch.setattr(settings, "DRAWING_DEFER_VLM", False)
    assert drawing_route.phase1_keeps_ocr({"drawing_phase": "partial"}) is False
    monkeypatch.setattr(settings, "DRAWING_DEFER_VLM", True)
    assert drawing_route.phase1_keeps_ocr({"drawing_phase": "partial"}) is True
    assert drawing_route.phase1_keeps_ocr({}) is False


def _document(request_id):
    return get_request_state(request_id)["documents"][0]


def test_task_defer_marks_partial_for_rag_requests(phased, task_db, monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_DEFER_VLM", True)
    init_request_state("dv-1", ["file-tp"])
    process_doc("dv-1", event_id="evt-1")
    assert _document("dv-1")["drawing_reading"] == "partial"
    # Полный запрос при выключенной модели тоже откладывается.
    init_request_state("dv-2", ["file-tp"])
    process_doc("dv-2", event_id="evt-2", operation="update", drawing_phase="full")
    assert _document("dv-2")["drawing_reading"] == "partial"
    assert phased == ["partial", "partial"]


def test_task_defer_without_event_is_unchanged(phased, task_db, monkeypatch):
    # Без события (цепочка приёма) второй фазы никто не закажет: разбор как прежде.
    monkeypatch.setattr(settings, "DRAWING_DEFER_VLM", True)
    init_request_state("dv-3", ["file-tp"])
    process_doc("dv-3")
    assert "drawing_reading" not in _document("dv-3")
    assert phased == [None]


def test_task_flag_off_unchanged(phased, task_db):
    init_request_state("dv-4", ["file-tp"])
    process_doc("dv-4", event_id="evt-4")
    assert "drawing_reading" not in _document("dv-4")
    assert phased == [None]
