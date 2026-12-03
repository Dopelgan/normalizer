"""
LADDER_PAGE_ROUTE: смешанный цифровой PDF делится по страницам — текстовые
из слоя, в MinerU частичный PDF из остальных; номера страниц исходные.
"""

import json

import pytest

from core.config import settings
from core.ladder import page_route
from core.ladder.context import DocumentContext
from core.ladder.router import LadderRouter
from core.ladder.strategies.native_text import PdfTextLayerStrategy
from core.ladder.strategies.recognition import LayoutStrategy
from core.models.parse_result import ParsedBlock, ParseResult
from core.providers.mineru_parser import MinerUParserProvider

from tests.unit.test_ladder_text_layer_route import (
    TEXT, _text, drawing_pdf, scan_pdf, stamp_pdf, table_pdf,
)

fitz = pytest.importorskip("fitz")


class Storage:
    def __init__(self, files=None):
        self.files = dict(files or {})

    def read_bytes(self, uri):
        return self.files[uri]

    def write_file(self, uri, data, *args, **kwargs):
        self.files[uri] = data
        return uri

    def delete_file(self, uri):
        self.files.pop(uri, None)


class MinerUStub:
    """Как MinerU: блок на страницу присланного PDF, номера — его собственные."""

    def __init__(self, storage):
        self.storage = storage
        self.calls = []

    def parse(self, uri, file_type, metadata=None):
        data = self.storage.read_bytes(uri)
        self.calls.append((uri, data))
        document = fitz.open(stream=data, filetype="pdf")
        blocks = []
        for index, page in enumerate(document):
            text = " ".join(page.get_text().split()) or f"[image page {index + 1}]"
            blocks.append(ParsedBlock(
                type="text", text=text, page=index + 1, bbox=[0.1, 0.1, 0.9, 0.2],
                method="mineru_ocr",
                lines=[{"text": text[:20], "bbox": [0.1, 0.1, 0.9, 0.2], "source": "mineru",
                        "page": index + 1}],
            ))
        return ParseResult(blocks=blocks, parser_name="mineru", source_kind="vector_pdf",
                           page_count=document.page_count, confirmed_blank_pages=[])


def mixed_document():
    """Стр. 1 — текст с таблицей, 2 — чертёж, 3 — скан, 4 — штамп ЭП, 5 — текст."""
    document = fitz.open()
    for part in (table_pdf(), drawing_pdf(), scan_pdf(), stamp_pdf()):
        source = fitz.open(stream=part, filetype="pdf")
        document.insert_pdf(source, from_page=0, to_page=0)
    page = document.new_page()
    _text(page, rows=30)
    return document.tobytes()


def run(data):
    storage = Storage({"documents/x": data})
    stub = MinerUStub(storage)
    router = LadderRouter(
        strategies=[PdfTextLayerStrategy(), LayoutStrategy(provider=stub, storage=storage)],
        enabled_levels=[1, 2, 3, 4, 5, 6, 7],
    )
    context = DocumentContext(uri="documents/x", file_type="pdf", metadata={}, storage=storage,
                              data=data)
    return router.parse(context), stub, context


@pytest.fixture(autouse=True)
def mineru_up(monkeypatch):
    monkeypatch.setattr(MinerUParserProvider, "is_available", classmethod(lambda cls: True))


@pytest.fixture
def flags_on(monkeypatch):
    monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", True)
    monkeypatch.setattr(settings, "LADDER_PAGE_ROUTE", True)


@pytest.fixture
def flags_off(monkeypatch):
    monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", False)
    monkeypatch.setattr(settings, "LADDER_PAGE_ROUTE", False)


def original_text(data, page):
    document = fitz.open(stream=data, filetype="pdf")
    return " ".join(document[page - 1].get_text().split())


class TestMixedDocument:
    def test_each_page_goes_its_way(self, flags_on):
        data = mixed_document()
        result, stub, context = run(data)
        plan = page_route.plan(context)
        assert plan.text_pages == [1, 5]
        assert plan.mineru_pages == [2, 3, 4]
        assert result.ladder["page_routes"] == {
            "1": "text", "2": "mineru", "3": "mineru", "4": "mineru", "5": "text"}
        # MinerU получил одним запросом только три страницы.
        ((uri, sent),) = stub.calls
        assert uri != "documents/x"
        assert fitz.open(stream=sent, filetype="pdf").page_count == 3

    def test_merged_output_keeps_page_order_and_numbers(self, flags_on):
        result, _, _ = run(mixed_document())
        pages = [b.page for b in result.blocks]
        assert pages == sorted(pages)
        assert set(pages) == {1, 2, 3, 4, 5}
        assert [b.order for b in result.blocks] == list(range(len(result.blocks)))
        assert result.page_count == 5 and result.source_page_count == 5
        methods = {b.page: b.method for b in result.blocks}
        assert methods[1] == "text_layer" and methods[5] == "text_layer"
        assert {methods[2], methods[3], methods[4]} == {"mineru_ocr"}
        assert any(b.type == "table" and b.page == 1 for b in result.blocks)
        assert set(result.text_layer_chars) == {1, 2, 3, 4, 5}

    def test_citation_points_to_original_page(self, flags_on):
        data = mixed_document()
        result, _, _ = run(data)
        for block in result.blocks:
            if block.method != "mineru_ocr":
                continue
            # Текст, прочитанный MinerU со страницы частичного PDF, — это
            # текст той же страницы исходного файла, на которую указывает блок.
            expected = original_text(data, block.page) or f"[image page {block.page - 1}]"
            if block.page == 3:  # скан: текста в файле нет
                assert block.text.startswith("[image page")
            else:
                assert block.text == expected
            assert all(line["page"] == block.page for line in block.lines)
        text_page = [b for b in result.blocks if b.page == 5]
        assert f"{TEXT} 29" in " ".join(b.text or "" for b in text_page)

    def test_drawing_scan_stamp_never_text(self, flags_on):
        _, _, context = run(mixed_document())
        plan = page_route.plan(context)
        assert not {2, 3, 4} & set(plan.text_pages)


class TestOtherDocuments:
    def test_all_text_document_does_not_split(self, flags_on):
        result, stub, _ = run(table_pdf())
        assert stub.calls == [] and "page_routes" not in result.ladder

    def test_all_drawing_document_goes_whole(self, flags_on):
        result, stub, context = run(drawing_pdf())
        assert page_route.plan(context) is None
        ((uri, _),) = stub.calls
        assert uri == "documents/x"

    def test_page_route_needs_text_layer_route(self, monkeypatch):
        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", False)
        monkeypatch.setattr(settings, "LADDER_PAGE_ROUTE", True)
        _, stub, context = run(mixed_document())
        assert page_route.plan(context) is None
        ((uri, _),) = stub.calls
        assert uri == "documents/x"


class TestFlagsOff:
    def test_output_is_byte_identical(self, flags_off, monkeypatch):
        data = mixed_document()
        result, stub, _ = run(data)
        ((uri, _),) = stub.calls
        assert uri == "documents/x"
        before = result.model_dump_json()
        # Тот же разбор с вырезанным из кода маршрутом.
        monkeypatch.setattr(page_route, "plan", lambda context: None)
        again, _, _ = run(data)
        assert again.model_dump_json() == before
        assert "page_routes" not in json.loads(before)["ladder"]


class TestCacheKey:
    def test_page_route_in_key_only_when_on(self, monkeypatch):
        from core.ladder import result_cache

        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", True)
        monkeypatch.setattr(settings, "LADDER_PAGE_ROUTE", False)
        assert "LADDER_PAGE_ROUTE" not in result_cache.settings_snapshot()
        monkeypatch.setattr(settings, "LADDER_PAGE_ROUTE", True)
        assert result_cache.settings_snapshot()["LADDER_PAGE_ROUTE"] is True


# ---------------------------------------------------------------- доработки
from core.ladder.base import Strategy  # noqa: E402
from core.ladder import result_cache  # noqa: E402
from tests.unit.test_ladder_text_layer_route import gost_text_pdf  # noqa: E402


class Failing(MinerUStub):
    def __init__(self, storage, exc):
        super().__init__(storage)
        self.exc = exc

    def parse(self, uri, file_type, metadata=None):
        self.calls.append((uri, self.storage.read_bytes(uri)))
        raise self.exc


class FullOcr(Strategy):
    """Заглушка уровня 4: плоское распознавание каждой страницы."""

    level = 4
    name = "plain_ocr"
    method = "tesseract"
    exhaustive = False

    def applicable(self, context):
        return True

    def run(self, context):
        document = fitz.open(stream=context.data, filetype="pdf")
        blocks = [ParsedBlock(type="text", text=f"ocr page {i + 1} " * 30, page=i + 1,
                              confidence=0.8, is_fallback=True)
                  for i in range(document.page_count)]
        return self.build_result(blocks, source_kind="scanned_pdf", is_fallback=True,
                                 page_count=document.page_count)


def run_with(data, mineru, with_ocr=False):
    storage = mineru.storage
    storage.files["documents/x"] = data
    strategies = [PdfTextLayerStrategy(), LayoutStrategy(provider=mineru, storage=storage)]
    if with_ocr:
        strategies.insert(1, FullOcr())
    router = LadderRouter(strategies=strategies, enabled_levels=[1, 2, 3, 4, 5, 6, 7])
    context = DocumentContext(uri="documents/x", file_type="pdf",
                              metadata={"asset_prefix": "assets/doc-1/"}, storage=storage, data=data)
    return router.parse(context), context


def concat(*parts):
    document = fitz.open()
    for part in parts:
        document.insert_pdf(fitz.open(stream=part, filetype="pdf"), from_page=0, to_page=0)
    return document.tobytes()


def text_page():
    document = fitz.open()
    _text(document.new_page(), rows=30)
    return document.tobytes()


class TestDemotedDrawingSheet:
    def test_framed_sheet_with_dense_text_goes_to_mineru(self, flags_on):
        # Лист в рамке со штампом, плотным текстом и мелким эскизом: прежний
        # детектор считает его чертежом, `analyse_page` — текстом.
        document = fitz.open(stream=gost_text_pdf(pages=1), filetype="pdf")
        page = document[0]
        for k in range(6):
            page.draw_line((400 + k * 10, 600), (410 + k * 10, 600))
        sheet = document.tobytes()
        data = concat(table_pdf(), sheet, text_page())
        result, context = run_with(data, MinerUStub(Storage()))
        assert context.drawing_verdicts[2].is_drawing
        assert page_route.plan(context).mineru_pages == [2]
        assert result.ladder["page_routes"]["2"] == "mineru"


class TestSubsetFile:
    def test_no_file_left_after_success(self, flags_on):
        storage = Storage()
        stub = MinerUStub(storage)
        run_with(mixed_document(), stub)
        ((uri, _),) = stub.calls
        assert uri.startswith("assets/doc-1/page-route/")
        assert set(storage.files) == {"documents/x"}

    def test_no_file_left_after_failure(self, flags_on):
        storage = Storage()
        stub = Failing(storage, RuntimeError("MinerU упал"))
        run_with(mixed_document(), stub)
        assert stub.calls and set(storage.files) == {"documents/x"}

    def test_level6_restored_file_is_removed(self, monkeypatch):
        from core.ladder.strategies import recognition
        from core.ladder import restoration

        storage = Storage()

        class Layout:
            def run(self, context):
                assert context.uri in storage.files
                raise ValueError("разбор не удался")

        monkeypatch.setattr(restoration, "restore", lambda data, pdf=False: (b"png", ["deskew"]))
        monkeypatch.setattr(recognition.RestoreThenLayoutStrategy, "_quality_after",
                            staticmethod(lambda sample, signals: 0.9))
        strategy = recognition.RestoreThenLayoutStrategy(layout=Layout())
        context = DocumentContext(uri="documents/x.png", file_type="png", metadata={},
                                  storage=storage, data=b"\x89PNG\r\n\x1a\n")
        context._classification = type("C", (), {"raster_quality": 0.1, "signals": {}})()
        with pytest.raises(ValueError):
            strategy.run(context)
        assert storage.files == {}


class TestSplitFailure:
    def test_broken_subset_falls_back_to_whole_file(self, flags_on, monkeypatch):
        storage = Storage()
        stub = MinerUStub(storage)
        data = mixed_document()

        def broken(data, pages):
            raise RuntimeError("файл не делится (зашифрован)")

        monkeypatch.setattr(page_route, "subset_pdf", broken)
        result, _ = run_with(data, stub)
        ((uri, _),) = stub.calls
        assert uri == "documents/x"
        assert "page_routes" not in result.ladder
        assert {b.page for b in result.blocks} == {1, 2, 3, 4, 5}

    def test_no_text_layer_falls_back(self, flags_on):
        storage = Storage({"documents/x": b"not a pdf"})
        stub = MinerUStub(storage)
        stub.parse = lambda uri, file_type, metadata=None: (stub.calls.append(uri), ParseResult())[1]
        context = DocumentContext(uri="documents/x", file_type="pdf", metadata={}, storage=storage,
                                  data=b"not a pdf")
        plan = page_route.PagePlan(text_pages=[1], blank_pages=[], mineru_pages=[2])
        page_route.run(context, plan, stub.parse)
        assert stub.calls == ["documents/x"]


class TestRemap:
    def test_non_contiguous_pages_and_outside_blocks(self):
        mapping = {1: 1, 2: 4, 3: 7}
        result = ParseResult(
            blocks=[ParsedBlock(type="text", text=f"p{p}", page=p,
                                lines=[{"text": "x", "bbox": [0, 0, 1, 1], "source": "m", "page": p}])
                    for p in (1, 3, 5)],
            failed_pages=[9], unread_text_pages=[3], text_layer_chars={1: 10, 2: 0, 3: 5},
        )
        page_route.remap(result, mapping)
        assert [b.page for b in result.blocks] == [1, 7]
        assert [b.lines[0]["page"] for b in result.blocks] == [1, 7]
        # Блок со стр. 5 выброшен; стр. 2 частичного PDF (исходная 4) без блоков.
        assert result.failed_pages == [4]
        assert result.unread_text_pages == [7]
        assert result.text_layer_chars == {1: 10, 4: 0, 7: 5}

    def test_pages_1_4_7_end_to_end(self, flags_on):
        data = concat(drawing_pdf(), text_page(), text_page(), scan_pdf(), text_page(),
                      text_page(), stamp_pdf())
        storage = Storage()
        stub = MinerUStub(storage)
        result, context = run_with(data, stub)
        assert page_route.plan(context).mineru_pages == [1, 4, 7]
        assert fitz.open(stream=stub.calls[0][1], filetype="pdf").page_count == 3
        mineru = [b for b in result.blocks if b.method == "mineru_ocr"]
        assert [b.page for b in mineru] == [1, 4, 7]
        assert [line["page"] for b in mineru for line in b.lines] == [1, 4, 7]
        assert result.failed_pages == []
        assert [b.page for b in result.blocks] == sorted(b.page for b in result.blocks)


class TestMinerUFailures:
    def test_timeout_is_degraded_complete_and_not_cached(self, flags_on):
        import requests

        storage = Storage()
        result, _ = run_with(mixed_document(), Failing(storage, requests.exceptions.Timeout("timeout")),
                             with_ocr=True)
        assert any(a.get("level") == 5 and a.get("error") for a in result.ladder["attempts"])
        assert result.degraded
        assert {b.page for b in result.blocks} == {1, 2, 3, 4, 5}
        assert not result_cache.cacheable(result)

    def test_exception_fails_level5_and_coverage_shows_it(self, flags_on):
        storage = Storage()
        result, _ = run_with(mixed_document(), Failing(storage, RuntimeError("500")))
        assert any(a.get("level") == 5 and a.get("error") for a in result.ladder["attempts"])
        # Скан (стр. 3) никто не прочитал: страница не покрыта.
        assert 3 not in set(result.pages()) | set(result.confirmed_blank_pages)
        assert not result_cache.cacheable(result)


class TestCacheKeyNeedsTextRoute:
    def test_page_route_hidden_without_text_layer_route(self, monkeypatch):
        monkeypatch.setattr(settings, "LADDER_PAGE_ROUTE", True)
        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", False)
        assert "LADDER_PAGE_ROUTE" not in result_cache.settings_snapshot()
        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", True)
        assert result_cache.settings_snapshot()["LADDER_PAGE_ROUTE"] is True


class TestRestoredFilePerJob:
    def test_two_jobs_same_file_both_succeed(self, monkeypatch):
        import threading

        from core.ladder import restoration
        from core.ladder.strategies import recognition

        storage = Storage()
        barrier = threading.Barrier(2)
        seen = []

        class Layout:
            def run(self, context):
                barrier.wait(timeout=5)
                # Обе задачи держат свой файл одновременно; ни одна не
                # удалила вход другой.
                assert storage.read_bytes(context.uri) == b"png"
                barrier.wait(timeout=5)
                seen.append(context.uri)
                return ParseResult(blocks=[ParsedBlock(type="text", text="x", page=1)])

        monkeypatch.setattr(restoration, "restore", lambda data, pdf=False: (b"png", ["deskew"]))
        monkeypatch.setattr(recognition.RestoreThenLayoutStrategy, "_quality_after",
                            staticmethod(lambda sample, signals: 0.9))
        errors = []

        def job(doc):
            try:
                context = DocumentContext(uri=f"documents/{doc}.png", file_type="png",
                                          metadata={"asset_prefix": f"assets/{doc}/"},
                                          storage=storage, data=b"\x89PNG\r\n\x1a\n")
                context._classification = type("C", (), {"raster_quality": 0.1, "signals": {}})()
                recognition.RestoreThenLayoutStrategy(layout=Layout()).run(context)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=job, args=("same",)) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        assert len(set(seen)) == 2
        assert storage.files == {}
