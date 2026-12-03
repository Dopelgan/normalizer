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

        monkeypatch.setattr(settings, "LADDER_PAGE_ROUTE", False)
        assert "LADDER_PAGE_ROUTE" not in result_cache.settings_snapshot()
        monkeypatch.setattr(settings, "LADDER_PAGE_ROUTE", True)
        assert result_cache.settings_snapshot()["LADDER_PAGE_ROUTE"] is True
