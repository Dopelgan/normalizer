"""Двухфазное чтение чертежей (DRAWING_TWO_PHASE): контракт, первая фаза, задача."""

import json

import pytest

from core.models.api import BackgroundParseRequest
from core.models.contract import DocumentMetadata, DocumentResult


def _doc(**kwargs) -> DocumentResult:
    return DocumentResult(
        s3_fileid="bucket/a.pdf",
        document_metadata=DocumentMetadata(doc_id="d1"),
        **kwargs,
    )


# --- контракт (N1) ---------------------------------------------------------

def test_document_without_drawing_reading_has_no_key():
    # Старый потребитель видит тот же JSON: ключа нет совсем.
    data = _doc().model_dump(mode="json")
    assert "drawing_reading" not in data
    assert "build_fingerprint" not in data


@pytest.mark.parametrize("value", ["partial", "full"])
def test_document_drawing_reading_round_trip(value):
    data = json.loads(_doc(drawing_reading=value).model_dump_json())
    assert data["drawing_reading"] == value
    assert DocumentResult.model_validate(data).drawing_reading == value


def test_document_rejects_unknown_drawing_reading():
    with pytest.raises(Exception):
        _doc(drawing_reading="half")


def test_fingerprint_still_omitted_and_kept():
    data = _doc(build_fingerprint={"release_sha": "x", "settings_sha256": "y"}).model_dump(mode="json")
    assert data["build_fingerprint"] == {"release_sha": "x", "settings_sha256": "y"}
    assert "drawing_reading" not in data


def test_background_request_drawing_reading():
    old = BackgroundParseRequest.model_validate({"request_id": "r", "s3_fileid": ["b/a.pdf"]})
    assert old.drawing_reading is None
    full = BackgroundParseRequest.model_validate(
        {"request_id": "r", "s3_fileid": ["b/a.pdf"], "operation": "update", "drawing_reading": "full"}
    )
    assert full.drawing_reading == "full"
    # "partial" — явный первый приём ревизии (быстрый проход, LADDER_FAST_PASS).
    first = BackgroundParseRequest.model_validate(
        {"request_id": "r", "s3_fileid": ["b/a.pdf"], "drawing_reading": "partial"}
    )
    assert first.drawing_reading == "partial"
    with pytest.raises(Exception):
        BackgroundParseRequest.model_validate(
            {"request_id": "r", "s3_fileid": ["b/a.pdf"], "drawing_reading": "fast"}
        )


# --- первая фаза ветки чертежей (N2) ---------------------------------------

from pathlib import Path  # noqa: E402

from core.config import settings  # noqa: E402
from core.models.contract import Content, Fragment, Position, Provenance  # noqa: E402
from core.providers.qwen_client import SheetReading  # noqa: E402

SHEET_URI = "assets/doc/sheet.png"
GOLDEN = Path(__file__).resolve().parent.parent / "fixtures" / "two_phase_golden.json"
META = {
    "doc_id": "doc", "s3_fileid": "bucket/sheet.png", "source_path": SHEET_URI, "file_type": "png",
    "classification": {"genre": "drawing", "source": "raster"},
}
# Флаги, при которых лист читается всеми проходами: лист целиком, весь текст,
# штамп отдельным проходом по графам, таблицы.
FULL_FLAGS = {
    "DRAWING_IMAGE_FULL_READ": True, "DRAWING_TITLE_BLOCK_PASS": True,
    "DRAWING_STAMP_FALLBACK": True,
}


class RecordingQwen:
    """Модель с заготовленными ответами; запоминает каждый вызов по имени."""

    def __init__(self):
        self.available = True
        self.model = "fake-vl"
        self.calls = []

    def _note(self, name, image=None):
        self.calls.append((name, getattr(image, "size", None)))

    def read_sheet(self, image, hint="", **kwargs):
        self._note("read_sheet", image)
        return SheetReading(sheet_type="detail", annotations=[
            {"category": "dimension", "value": "120", "bbox": [0.2, 0.2, 0.3, 0.25], "confidence": 0.9},
        ])

    def read_sheet_content(self, image):
        self._note("read_sheet_content", image)
        return None

    def transcribe(self, image):
        self._note("transcribe", image)
        return ["Технические требования", "1. Сталь 20"]

    def transcribe_sheet(self, image, until=None):
        self._note("transcribe_sheet", image)
        return None

    def read_title_block(self, image, max_side=None):
        self._note("read_title_block", image)
        return {"fields": {"Обозначение": "АБВГ.123456.001", "Масса": "12,35"}, "rows": []}

    def read_title_block_fields(self, image):
        from core.providers import title_block

        self._note("read_title_block_fields", image)
        return title_block.parse({"fields": {"Обозначение": "АБВГ.123456.001", "Наименование": "Кронштейн"}})

    def read_side_column(self, image):
        self._note("read_side_column", image)
        return None

    def read_table(self, image, *args, **kwargs):
        self._note("read_table", image)
        return {"headers": ["Поз.", "Наименование"], "rows": [["1", "Болт"]]}

    def __getattr__(self, name):
        # Прочие проходы (вырезки, переспросы) — пусто, но вызов виден.
        if name.startswith("read_") or name.startswith("transcribe"):
            def call(*args, **kwargs):
                self._note(name, args[0] if args else None)
                return None
            return call
        raise AttributeError(name)


def _ocr_fragment() -> Fragment:
    # Текст лестницы (распознавание листа): в первой фазе он остаётся в документе.
    return Fragment(
        fragment_id="doc-frag-001", type="text", content=Content(text="Кронштейн АБВГ.123456.001 Сталь 20"),
        position=Position(page=1, bbox=[0.0, 0.0, 1.0, 1.0], order=1),
        confidence=0.7, completeness=1.0,
        provenance=Provenance(method="tesseract", strategy_level=4, source="raster"),
    )


def _crop_fragment() -> Fragment:
    # Вырезка MinerU (картинка вида на странице): в первой фазе не читается.
    return Fragment(
        fragment_id="doc-frag-002", type="image", content=Content(image_ref=SHEET_URI),
        position=Position(page=1, bbox=[0.1, 0.1, 0.6, 0.6], order=2),
        confidence=0.9, completeness=1.0,
        provenance=Provenance(method="mineru_image", strategy_level=2, source="raster"),
    )


def _storage(temp_storage):
    from tests.fixtures import synthetic_sheet as sheet

    temp_storage.write_file(SHEET_URI, sheet.png_bytes())
    return temp_storage


def _run(temp_storage, monkeypatch, flags, with_crop=False, **kwargs):
    from core.drawing_processor import DrawingProcessor

    for name, value in flags.items():
        monkeypatch.setattr(settings, name, value)
    qwen = RecordingQwen()
    processor = DrawingProcessor(_storage(temp_storage), qwen=qwen)
    source = [_ocr_fragment()] + ([_crop_fragment()] if with_crop else [])
    fragments = processor.enrich_fragments(source, dict(META), **kwargs)
    document = DocumentResult(
        s3_fileid=META["s3_fileid"], document_metadata=DocumentMetadata(doc_id="doc"),
        fragments=fragments,
    ).model_dump(mode="json")
    return document, qwen, processor


GOLDEN_CASES = {
    "defaults": ({}, False),
    "crop": ({}, True),
    "full": (FULL_FLAGS, False),
    "full_crop": (FULL_FLAGS, True),
}


def _golden_snapshot(temp_storage, monkeypatch):
    snapshot = {}
    for name, (flags, with_crop) in GOLDEN_CASES.items():
        with monkeypatch.context() as patch:
            document, qwen, _ = _run(temp_storage, patch, flags, with_crop=with_crop)
        snapshot[name] = {"document": document, "calls": [call for call, _ in qwen.calls]}
    return snapshot


pytest.importorskip("PIL")


def test_flag_off_matches_golden(temp_storage, monkeypatch):
    # Снимок снят на коде до двухфазного чтения (база 0336916): без флага —
    # те же фрагменты и те же вызовы модели, байт в байт.
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert _golden_snapshot(temp_storage, monkeypatch) == golden


def test_phase_without_flag_is_ignored(temp_storage, monkeypatch):
    # Фаза без флага не действует: тот же результат, что и без неё.
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["full_crop"]
    document, qwen, processor = _run(temp_storage, monkeypatch, FULL_FLAGS, with_crop=True, phase="partial")
    assert document == golden["document"]
    assert [call for call, _ in qwen.calls] == golden["calls"]
    assert processor.phase1_deferred is False


@pytest.mark.parametrize("flags", [FULL_FLAGS, {**FULL_FLAGS, "DRAWING_TITLE_BLOCK_PASS": False}])
def test_phase1_reads_only_stamp(temp_storage, monkeypatch, flags):
    document, qwen, processor = _run(
        temp_storage, monkeypatch, {**flags, "DRAWING_TWO_PHASE": True}, with_crop=True, phase="partial",
    )
    calls = [call for call, _ in qwen.calls]
    expected = (["read_title_block_fields", "read_side_column"] if flags["DRAWING_TITLE_BLOCK_PASS"]
                else ["read_title_block"])
    assert calls == expected
    assert processor.phase1_deferred is True
    by_id = {f["fragment_id"]: f for f in document["fragments"]}
    stamp = by_id["doc-stamp-001"]
    assert stamp["type"] == "drawing"
    assert stamp["content"]["structured_payload"]["stamp_only"] is True
    # Текст лестницы остаётся, вырезка ждёт второй фазы картинкой, без пометок.
    assert by_id["doc-frag-001"]["type"] == "text"
    assert by_id["doc-frag-002"]["type"] == "image"
    # У штампа — только прежняя пометка любого чертёжного фрагмента (та же у
    # полного чтения и у DRAWING_STAMP_ALL_PAGES); новых имён нет.
    assert stamp["warnings"] == ["DRAWING_COMPLETENESS_UNKNOWN"]
    assert not by_id["doc-frag-001"]["warnings"] and not by_id["doc-frag-002"]["warnings"]
    assert not by_id["doc-frag-002"]["review_required"]


def test_phase1_stamp_crop_equals_full_read(temp_storage, monkeypatch):
    # Вырезка штампа первой фазы — та же, что у полного чтения: ответ
    # второй фазы берётся из кэша модели.
    flags = {**FULL_FLAGS, "DRAWING_TWO_PHASE": True}
    _, full, _ = _run(temp_storage, monkeypatch, flags)
    _, partial, _ = _run(temp_storage, monkeypatch, flags, phase="partial")
    stamp_calls = lambda qwen: [c for c in qwen.calls if c[0] in ("read_title_block_fields", "read_side_column")]  # noqa: E731
    assert stamp_calls(partial) == stamp_calls(full) and stamp_calls(partial)


@pytest.mark.parametrize("extra", [
    {},
    # Сетка штампа не найдена: запасное место по ГОСТ по разрешению листа —
    # то, чем прежний `_stamp_page` отличался от `_process`.
    {"DRAWING_VISION_ENABLED": False, "DRAWING_STAMP_FALLBACK_GOST": True},
])
def test_phase1_stamp_cache_key_equal(temp_storage, monkeypatch, extra):
    # Ключ кэша ответов модели — байты вырезки и подсказка: вырезка штампа
    # первой фазы байт в байт та же, что у полного чтения листа.
    from core.drawing_processor import DrawingProcessor

    for name, value in {**FULL_FLAGS, "DRAWING_TWO_PHASE": True, **extra}.items():
        monkeypatch.setattr(settings, name, value)
    crops = {}
    for phase in (None, "partial"):
        qwen = RecordingQwen()
        captured = []
        original = qwen.read_title_block_fields

        def fields(image, captured=captured, original=original):
            captured.append(image.tobytes())
            return original(image)

        qwen.read_title_block_fields = fields
        processor = DrawingProcessor(_storage(temp_storage), qwen=qwen)
        processor.enrich_fragments([_ocr_fragment()], dict(META), phase=phase)
        crops[phase] = captured
    assert crops["partial"] and crops["partial"] == crops[None]


def test_phase1_transcribe_on_poor_scan(temp_storage, monkeypatch):
    flags = {**FULL_FLAGS, "DRAWING_TWO_PHASE": True, "DRAWING_PHASE1_TRANSCRIBE": True,
             "DRAWING_PHASE1_TRANSCRIBE_MIN_CHARS": 1000}
    document, qwen, _ = _run(temp_storage, monkeypatch, flags, phase="partial")
    assert "transcribe" in [call for call, _ in qwen.calls]
    stamp = next(f for f in document["fragments"] if f["fragment_id"] == "doc-stamp-001")
    assert stamp["content"]["structured_payload"]["transcript_line_count"] == 2
    # Текста хватает — весь текст не читается.
    flags["DRAWING_PHASE1_TRANSCRIBE_MIN_CHARS"] = 5
    _, qwen, _ = _run(temp_storage, monkeypatch, flags, phase="partial")
    assert "transcribe" not in [call for call, _ in qwen.calls]


def test_phase1_no_stamp_is_not_unrecognized(temp_storage, monkeypatch):
    # Штамп не прочитан: лист ждёт второй фазы, DRAWING_NOT_RECOGNIZED нет.
    from core.drawing_processor import DrawingProcessor

    for name, value in {**FULL_FLAGS, "DRAWING_TWO_PHASE": True}.items():
        monkeypatch.setattr(settings, name, value)
    qwen = RecordingQwen()
    qwen.read_title_block_fields = lambda image: None
    processor = DrawingProcessor(_storage(temp_storage), qwen=qwen)
    fragments = processor.enrich_fragments([_ocr_fragment()], dict(META), phase="partial")
    assert processor.phase1_deferred is True
    assert [f.fragment_id for f in fragments] == ["doc-frag-001"]
    assert not fragments[0].warnings and not fragments[0].review_required


# --- быстрый проход (LADDER_FAST_PASS, карточка N2) --------------------------

FAST_FLAGS = {**FULL_FLAGS, "DRAWING_TWO_PHASE": True, "LADDER_FAST_PASS": True,
              "DRAWING_PHASE1_TRANSCRIBE": True, "DRAWING_PHASE1_TRANSCRIBE_MIN_CHARS": 10_000}


def test_fast_pass_reads_only_stamp(temp_storage, monkeypatch):
    # Журнал вызовов модели: только проходы штампа, даже когда «весь текст
    # листа» первой фазы включён и текста лестницы мало.
    document, qwen, processor = _run(temp_storage, monkeypatch, FAST_FLAGS, with_crop=True, phase="fast")
    assert [call for call, _ in qwen.calls] == ["read_title_block_fields", "read_side_column"]
    assert processor.phase1_deferred is True
    stamp = next(f for f in document["fragments"] if f["fragment_id"] == "doc-stamp-001")
    assert stamp["content"]["structured_payload"]["stamp_only"] is True
    assert stamp["warnings"] == ["DRAWING_COMPLETENESS_UNKNOWN"]
    # Флаг включён, но запрос — обычная первая фаза (не первый приём
    # ревизии): «весь текст листа» читается, как без быстрого прохода.
    _, qwen, _ = _run(temp_storage, monkeypatch, FAST_FLAGS, phase="partial")
    assert "transcribe" in [call for call, _ in qwen.calls]


def test_fast_pass_stamp_without_layout_falls_back_to_gost(temp_storage, monkeypatch):
    # Геометрия штампа не найдена и запасное место выключено: первая фаза
    # штамп не читает, быстрый проход берёт место по ГОСТ — карточка есть.
    flags = {**FULL_FLAGS, "DRAWING_TWO_PHASE": True, "DRAWING_VISION_ENABLED": False,
             "DRAWING_STAMP_FALLBACK": False}
    document, qwen, _ = _run(temp_storage, monkeypatch, flags, phase="partial")
    assert not any(f["fragment_id"] == "doc-stamp-001" for f in document["fragments"])
    document, qwen, _ = _run(temp_storage, monkeypatch, {**flags, "LADDER_FAST_PASS": True}, phase="fast")
    assert any(f["fragment_id"] == "doc-stamp-001" for f in document["fragments"])
    assert {call for call, _ in qwen.calls} <= {"read_title_block_fields", "read_side_column"}


def test_fast_pass_sheet_over_cap_keeps_stamp_card(temp_storage, monkeypatch):
    # Лист выше потолка: лестница не дала текста (Tesseract не звали), а
    # карточка штампа всё равно есть.
    from core.drawing_processor import DrawingProcessor

    for name, value in {**FAST_FLAGS, "FAST_PASS_DRAWING_OCR_MAX_PIXELS": 1}.items():
        monkeypatch.setattr(settings, name, value)
    qwen = RecordingQwen()
    processor = DrawingProcessor(_storage(temp_storage), qwen=qwen)
    fragments = processor.enrich_fragments([], dict(META), phase="fast")
    assert [f.fragment_id for f in fragments] == ["doc-stamp-001"]
    assert fragments[0].type == "drawing"
    assert [call for call, _ in qwen.calls] == ["read_title_block_fields", "read_side_column"]


def test_fast_pass_flag_without_two_phase_matches_golden(temp_storage, monkeypatch):
    # LADDER_FAST_PASS без DRAWING_TWO_PHASE не действует: тот же снимок.
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["full_crop"]
    document, qwen, _ = _run(temp_storage, monkeypatch, {**FULL_FLAGS, "LADDER_FAST_PASS": True},
                             with_crop=True, phase="fast")
    assert document == golden["document"]
    assert [call for call, _ in qwen.calls] == golden["calls"]


# --- сверка первой фазы (drawing_route.settle) ------------------------------

class _Normalizer:
    def normalize_with_flags(self, reserve, metadata):
        restored = _ocr_fragment()
        restored.fragment_id = "doc-ocr-001"
        return [restored], [{"from": "reserve"}]


def _parse_result(with_reserve=True):
    from core.models.parse_result import ParseResult

    result = ParseResult(parser_name="mineru", pages_count=1) if "pages_count" in ParseResult.model_fields \
        else ParseResult(parser_name="mineru")
    if with_reserve:
        result.fallback_reserve = ParseResult(parser_name="tesseract")
    return result


def test_settle_phase1_keeps_reserve_without_degradation():
    from core.ladder import drawing_route

    parse_result = _parse_result()
    fragments, flags = drawing_route.settle([], parse_result, {"source_path": "x"}, _Normalizer(), phase1=True)
    assert [f.fragment_id for f in fragments] == ["doc-ocr-001"]
    assert not fragments[0].review_required
    assert flags == {"doc-ocr-001": {"from": "reserve"}}
    route = parse_result.ladder["drawing_route"]
    assert route["phase1"] is True and route["won"] is False and route["lost"] is False
    assert parse_result.degraded == []
    assert not parse_result.ladder.get("fallback_won")
    assert parse_result.fallback_reserve is None
    assert drawing_route.lost(parse_result) is False
    assert drawing_route.thinner_kept(parse_result) is False
    assert drawing_route.reprocess_candidate([], parse_result) == []


def test_settle_without_phase1_unchanged():
    from core.ladder import drawing_route

    parse_result = _parse_result(with_reserve=False)
    assert drawing_route.settle([], parse_result, {}, _Normalizer()) == ([], {})
    assert "drawing_route" not in parse_result.ladder


# --- задача и ручка (N3) ---------------------------------------------------

from core.repositories import DocumentRepository  # noqa: E402
from core.result_aggregator import get_request_state, init_request_state  # noqa: E402
from ingest import tasks  # noqa: E402
from tests.unit.test_tasks import pipeline, task_db  # noqa: E402,F401 — фикстуры задачи


@pytest.fixture
def phased(pipeline, monkeypatch):
    """Ветка чертежей задачи: первая фаза откладывает чтение и пишет это."""
    seen = []

    def enrich(self, fragments, metadata, phase=None):
        seen.append(phase)
        self.phase1_deferred = phase == "partial"
        return fragments

    monkeypatch.setattr(tasks.DrawingProcessor, "enrich_fragments", enrich)
    return seen


def _extra(task_db, doc_id):
    session = task_db()
    try:
        return dict(DocumentRepository(session).get(doc_id).extra_data or {})
    finally:
        session.close()


def _document(request_id):
    return get_request_state(request_id)["documents"][0]


def test_task_flag_off_has_no_key(phased, task_db):
    init_request_state("tp-0", ["file-tp"])
    doc_id = process_doc("tp-0")["doc_id"]
    assert "drawing_reading" not in _document("tp-0")
    assert "drawing_reading" not in _extra(task_db, doc_id)
    assert phased == [None]


def test_task_phase_without_flag_is_ignored(phased, task_db):
    init_request_state("tp-0", ["file-tp"])
    doc_id = process_doc("tp-0", drawing_phase="partial")["doc_id"]
    assert "drawing_reading" not in _document("tp-0")
    assert "drawing_reading" not in _extra(task_db, doc_id)


def test_task_partial_then_full_then_create(phased, task_db, monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", True)
    init_request_state("tp-1", ["file-tp"])
    doc_id = process_doc("tp-1", drawing_phase="partial")["doc_id"]
    assert _document("tp-1")["drawing_reading"] == "partial"
    assert _document("tp-1")["warnings"] == []
    assert _extra(task_db, doc_id)["drawing_reading"] == "partial"
    assert "drawing_reading" in tasks.PARSE_EXTRA_KEYS

    # Сохранённый partial не закрывает запрос полного чтения: update разбирает заново.
    init_request_state("tp-2", ["file-tp"])
    assert process_doc("tp-2", operation="update", drawing_phase="full")["status"] == "success"
    assert _document("tp-2")["drawing_reading"] == "full"
    assert _extra(task_db, doc_id)["drawing_reading"] == "full"

    # Сохранённый full отвечает на следующий create первой фазы — без отката к partial.
    init_request_state("tp-3", ["file-tp"])
    assert process_doc("tp-3", drawing_phase="partial")["status"] == "already_processed"
    assert _document("tp-3")["drawing_reading"] == "full"
    assert phased == ["partial", None]


def test_task_partial_without_deferred_work_is_plain(pipeline, task_db, monkeypatch):
    # Первая фаза ничего не отложила (чертежей нет): документ — как прежде.
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", True)
    monkeypatch.setattr(tasks.DrawingProcessor, "enrich_fragments",
                        lambda self, fragments, metadata, phase=None: fragments)
    init_request_state("tp-4", ["file-tp"])
    process_doc("tp-4", drawing_phase="partial")
    assert "drawing_reading" not in _document("tp-4")


def test_task_legacy_reparse_clears_stale_phase(phased, task_db, monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", True)
    init_request_state("tp-5", ["file-tp"])
    doc_id = process_doc("tp-5", drawing_phase="partial")["doc_id"]
    init_request_state("tp-6", ["file-tp"])
    process_doc("tp-6", operation="update")
    assert _extra(task_db, doc_id)["drawing_reading"] is None
    assert "drawing_reading" not in _document("tp-6")


def process_doc(request_id, **kwargs):
    return tasks.process_document(request_id, "file-tp", **kwargs)


def _background(**body):
    return BackgroundParseRequest.model_validate({"request_id": "r", "s3_fileid": ["b/a.pdf"], **body})


def test_api_phase_and_queue(monkeypatch):
    from ingest import api

    monkeypatch.setattr(settings, "CELERY_DEFERRED_QUEUE", "ml_gpu_deferred")
    ml = settings.CELERY_ML_QUEUE
    # Флаг выключен: фазы нет, очередь прежняя; "full" называется всегда.
    assert api.drawing_phase(_background(event_id="ev")) == ""
    assert api.drawing_phase(_background(drawing_reading="full")) == "full"
    assert api.background_queue("full") == ml
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", True)
    assert api.drawing_phase(_background(event_id="ev")) == "partial"
    # Цепочка приёма (без события) первой фазой не читается.
    assert api.drawing_phase(_background()) == ""
    assert api.drawing_phase(_background(event_id="ev", operation="update", drawing_reading="full")) == "full"
    assert api.background_queue("full") == "ml_gpu_deferred"
    assert api.background_queue("partial") == ml
    monkeypatch.setattr(settings, "CELERY_DEFERRED_QUEUE", "")
    assert api.background_queue("full") == ml


def test_api_dispatch_kwargs(monkeypatch, mocker):
    from core.models.intake import IntakeFile
    from ingest import api

    apply = mocker.patch("ingest.tasks.process_document.apply_async")
    item = IntakeFile(s3_fileid="b/a.pdf", operation="create")
    api._dispatch("r", [item], "", "ev", queue="ml_gpu")
    assert "drawing_phase" not in apply.call_args.kwargs["kwargs"]
    api._dispatch("r", [item], "", "ev", queue="q", drawing_phase="partial")
    assert apply.call_args.kwargs["kwargs"]["drawing_phase"] == "partial"
    assert apply.call_args.kwargs["queue"] == "q"


def test_api_full_request_routed_and_resend_is_noop(fake_redis, mocker, monkeypatch):
    from fastapi.testclient import TestClient

    from core.result_aggregator import put_document_result
    from ingest.api import app

    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", True)
    monkeypatch.setattr(settings, "CELERY_DEFERRED_QUEUE", "ml_gpu_deferred")
    dispatched = mocker.patch("ingest.api._dispatch")
    body = {"request_id": "drawfull-abc", "event_id": "drawfull:a:1", "operation": "update",
            "s3_fileid": ["b/a.pdf"], "drawing_reading": "full"}
    with TestClient(app) as client:
        assert client.post("/internal/v1/parse/background", json=body).status_code == 202
        assert dispatched.call_args.kwargs == {"queue": "ml_gpu_deferred", "drawing_phase": "full"}
        put_document_result("drawfull-abc", "b/a.pdf", _doc(drawing_reading="full").model_dump(mode="json"))
        # Повтор того же запроса — тот же 202 без новой постановки.
        assert client.post("/internal/v1/parse/background", json=body).status_code == 202
    assert dispatched.call_count == 1


# --- правки координатора: распознавание в первой фазе, повтор запроса -------

def _router_levels(metadata):
    from core.ladder.router import LadderRouter
    from tests.unit.test_drawing_coverage_flags import Level, sheet_context

    ran = []
    context = sheet_context()
    context.metadata = dict(metadata)
    LadderRouter([Level(n, ran) for n in (4, 5, 6)], threshold=0.99).parse(context)
    return ran


def test_phase1_router_keeps_ocr_levels(monkeypatch):
    monkeypatch.setattr(settings, "LADDER_SKIP_OCR_ON_RASTER_DRAWING", True)
    monkeypatch.setattr(settings, "DRAWING_IMAGE_FULL_READ", True)
    # Без флага пометка фазы ничего не меняет: пропуск как прежде.
    assert _router_levels({"drawing_phase": "partial"}) == [5]
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", True)
    # Полное чтение (вторая фаза, обычный разбор) — прежний пропуск.
    assert _router_levels({}) == [5]
    # Первая фаза: распознавание растрового чертежа идёт.
    # Первая фаза: распознавание (уровень 4, процессор) идёт, повторный
    # MinerU (уровень 6, видеокарта) — нет.
    levels = _router_levels({"drawing_phase": "partial"})
    assert 4 in levels and 6 not in levels


def test_phase1_ladder_cache_key_separate(monkeypatch):
    from core.ladder import result_cache

    partial = {"lang": "ru", "drawing_phase": "partial"}
    base = result_cache.cache_key("f" * 64, "png", {"lang": "ru"})
    # Флаг выключен — ключ прежний.
    assert result_cache.cache_key("f" * 64, "png", partial) == base
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", True)
    # Без пропуска распознавания результаты одинаковы — ключ общий (намеренно).
    monkeypatch.setattr(settings, "LADDER_SKIP_OCR_ON_RASTER_DRAWING", False)
    assert result_cache.cache_key("f" * 64, "png", partial) == result_cache.cache_key("f" * 64, "png", {"lang": "ru"})
    # С пропуском — у первой фазы своя лестница, вторая её не берёт.
    monkeypatch.setattr(settings, "LADDER_SKIP_OCR_ON_RASTER_DRAWING", True)
    assert result_cache.cache_key("f" * 64, "png", partial) != result_cache.cache_key("f" * 64, "png", {"lang": "ru"})


def test_task_marks_parse_metadata_only_in_phase1(phased, monkeypatch):
    seen = []
    original = tasks.result_cache.parse

    def parse(parser, storage, uri, file_type, metadata, cache_hash):
        seen.append(metadata.get("drawing_phase"))
        return original(parser, storage, uri, file_type, metadata, cache_hash)

    monkeypatch.setattr(tasks.result_cache, "parse", parse)
    init_request_state("tm-1", ["file-tp"])
    process_doc("tm-1", drawing_phase="partial")          # флаг выключен
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", True)
    init_request_state("tm-2", ["file-tp"])
    process_doc("tm-2", operation="update", drawing_phase="partial")
    init_request_state("tm-3", ["file-tp"])
    process_doc("tm-3", operation="update", drawing_phase="full")
    assert seen == [None, "partial", None]


def test_api_resend_with_other_drawing_reading_conflicts(fake_redis, mocker):
    from fastapi.testclient import TestClient

    from core.result_aggregator import put_document_result
    from ingest.api import app

    mocker.patch("ingest.api._dispatch")
    body = {"request_id": "rq-1", "event_id": "ev", "operation": "update", "s3_fileid": ["b/a.pdf"]}
    with TestClient(app) as client:
        assert client.post("/internal/v1/parse/background", json=body).status_code == 202
        assert "drawing_reading" not in get_request_state("rq-1")
        put_document_result("rq-1", "b/a.pdf", _doc().model_dump(mode="json"))
        response = client.post("/internal/v1/parse/background", json={**body, "drawing_reading": "full"})
        assert response.status_code == 409
        full = {**body, "request_id": "rq-2", "drawing_reading": "full"}
        assert client.post("/internal/v1/parse/background", json=full).status_code == 202
        put_document_result("rq-2", "b/a.pdf", _doc(drawing_reading="full").model_dump(mode="json"))
        assert client.post("/internal/v1/parse/background", json=body | {"request_id": "rq-2"}).status_code == 409
        assert client.post("/internal/v1/parse/background", json=full).status_code == 202


# --- N4: подпул мест второй фазы, приоритет, ожидание ночи ------------------

from datetime import datetime, timezone  # noqa: E402

from core import deadline  # noqa: E402
from core.providers import gpu_gate  # noqa: E402

DAY = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
NIGHT = datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc)


@pytest.fixture
def gate(monkeypatch):
    fakeredis = pytest.importorskip("fakeredis")
    client = fakeredis.FakeRedis()
    gpu_gate.set_client(client)
    monkeypatch.setattr(settings, "GPU_GATE_ENABLED", True)
    monkeypatch.setattr(settings, "GPU_GATE_YIELD_ON_WAITING", False)
    monkeypatch.setattr(gpu_gate, "_POLL_SECONDS", 0.01)
    yield client
    gpu_gate.set_client(None)


def test_deferred_limit_day_zero_night_six():
    assert gpu_gate.limit(gpu_gate.VLM_DEFERRED, DAY) == 0
    assert gpu_gate.limit(gpu_gate.VLM_DEFERRED, NIGHT) == 6
    # Общий пул по-прежнему не меньше одного.
    assert gpu_gate.limit(gpu_gate.VLM, DAY) >= 1


def test_ordinary_call_does_not_touch_deferred_pool(gate):
    with gpu_gate.slot(gpu_gate.VLM, lease=5):
        assert gpu_gate.holders(gpu_gate.VLM) == 1
        assert gpu_gate.holders(gpu_gate.VLM_DEFERRED) == 0


def test_deferred_call_holds_both_pools_at_night(gate, monkeypatch):
    monkeypatch.setattr(gpu_gate, "is_busy", lambda now=None: False)
    with gpu_gate.deferred_scope() as state:
        with gpu_gate.slot(gpu_gate.VLM, lease=5):
            assert gpu_gate.holders(gpu_gate.VLM) == 1
            assert gpu_gate.holders(gpu_gate.VLM_DEFERRED) == 1
    assert gpu_gate.holders(gpu_gate.VLM_DEFERRED) == 0
    assert state["starved"] is False


def test_deferred_has_no_escape_near_deadline(gate, monkeypatch):
    # Днём мест подпула 0: у срока задачи вызов не идёт без места, а бросает лист.
    monkeypatch.setattr(gpu_gate, "is_busy", lambda now=None: True)
    ran = []
    with deadline.scope(3), gpu_gate.deferred_scope() as state:
        with pytest.raises(gpu_gate.DeferredNoSlot):
            with gpu_gate.slot(gpu_gate.VLM, lease=10):
                ran.append(1)
    assert ran == [] and state["starved"] is True
    assert isinstance(gpu_gate.DeferredNoSlot(), deadline.Cancelled)
    # Общий пул у срока задачи по-прежнему идёт без места.
    with deadline.scope(3):
        with gpu_gate.slot(gpu_gate.VLM, lease=10):
            ran.append(2)
    assert ran == [2]


def test_deferred_priority(monkeypatch):
    from tests.unit.test_gpu_gate import Session, _client, _image

    monkeypatch.setattr(settings, "QWEN_REQUEST_PRIORITY", 1)
    monkeypatch.setattr(settings, "QWEN_REQUEST_PRIORITY_DEFERRED", 9)
    session = Session()
    _client(session).transcribe(_image())
    with gpu_gate.deferred_scope():
        _client(session).transcribe(_image())
    assert [body["priority"] for body in session.bodies] == [1, 9]
    # Не задан — вторая фаза с общим приоритетом.
    monkeypatch.setattr(settings, "QWEN_REQUEST_PRIORITY_DEFERRED", None)
    with gpu_gate.deferred_scope():
        _client(session).transcribe(_image())
    assert session.bodies[-1]["priority"] == 1


def test_seconds_until_free():
    assert gpu_gate.seconds_until_free(NIGHT) == 0
    assert gpu_gate.seconds_until_free(DAY) == 5 * 3600


def test_task_day_hold(phased, monkeypatch, mocker):
    apply = mocker.patch.object(tasks.process_document, "apply_async")
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", True)
    monkeypatch.setattr(tasks.gpu_gate, "seconds_until_free", lambda now=None: 7200.0)
    # Без флага — разбор сразу.
    init_request_state("th-1", ["file-tp"])
    assert process_doc("th-1", operation="update", drawing_phase="full")["status"] == "success"
    monkeypatch.setattr(settings, "DEFERRED_DAY_HOLD", True)
    init_request_state("th-2", ["file-tp"])
    assert process_doc("th-2", operation="update", drawing_phase="full")["status"] == "held_until_night"
    call = apply.call_args.kwargs
    assert call["countdown"] == 1800 and call["kwargs"]["hold_count"] == 1
    assert call["kwargs"]["drawing_phase"] == "full"
    # Первая фаза и обычный разбор не откладываются; предел счётчика — идёт как есть.
    init_request_state("th-3", ["file-tp"])
    assert process_doc("th-3", operation="update")["status"] == "success"
    init_request_state("th-4", ["file-tp"])
    assert process_doc("th-4", operation="update", drawing_phase="full",
                       hold_count=settings.DEFERRED_DAY_HOLD_MAX)["status"] == "success"
    assert apply.call_count == 1


def test_task_starved_deferred_is_partial(pipeline, monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_TWO_PHASE", True)

    def enrich(self, fragments, metadata, phase=None):
        # Вызов модели второй фазы не дождался места.
        with pytest.raises(gpu_gate.DeferredNoSlot):
            with deadline.scope(0.0):
                gpu_gate._deferred.get()["starved"] = True
                raise gpu_gate.DeferredNoSlot("нет места")
        return fragments

    monkeypatch.setattr(tasks.DrawingProcessor, "enrich_fragments", enrich)
    init_request_state("ts-1", ["file-tp"])
    process_doc("ts-1", operation="update", drawing_phase="full")
    assert _document("ts-1")["drawing_reading"] == "partial"
