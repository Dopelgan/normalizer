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


def prose_pdf(pages=1):
    """Сплошная проза без таблиц и формул."""
    document = fitz.open()
    for _ in range(pages):
        _text(document.new_page(), rows=30)
    return document.tobytes()


def mixed_document():
    """Стр. 1 — текст, 2 — чертёж, 3 — скан, 4 — штамп ЭП, 5 — текст."""
    document = fitz.open()
    for part in (prose_pdf(), drawing_pdf(), scan_pdf(), stamp_pdf()):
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
def stamp_ocr_unavailable(monkeypatch):
    """
    OCR штампа по умолчанию не работает: страница со штампом идёт в MinerU,
    и тесты не зависят от Tesseract в окружении. Тесты штампа подменяют
    `_crop_ocr` сами.
    """
    def unavailable(image):
        raise RuntimeError("OCR недоступен в тесте")

    from core.ladder import text_layer_route as route

    monkeypatch.setattr(route, "_crop_ocr", unavailable)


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
        routes = result.ladder["page_routes"]
        assert routes["1"] == "text" and routes["5"] == "text"
        assert routes["2"].startswith("mineru:")
        assert routes["3"].startswith("mineru:") and routes["4"] == "mineru:stamp_ocr_failed"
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
        result, stub, _ = run(prose_pdf(pages=2))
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


class SheetStub(MinerUStub):
    """MinerU, вернувший лист картинкой: у результата есть структура."""

    def parse(self, uri, file_type, metadata=None):
        result = super().parse(uri, file_type, metadata)
        for page in {b.page for b in result.blocks}:
            result.blocks.append(ParsedBlock(type="image", page=page, image_ref="assets/x.png"))
        return result


class TestDemotedDrawingSheet:
    def test_framed_sheet_with_dense_text_goes_to_mineru(self, flags_on):
        # Лист в рамке со штампом, плотным текстом и мелким эскизом: прежний
        # детектор считает его чертежом, `analyse_page` — текстом.
        document = fitz.open(stream=gost_text_pdf(pages=1), filetype="pdf")
        page = document[0]
        for k in range(6):
            page.draw_line((400 + k * 10, 600), (410 + k * 10, 600))
        sheet = document.tobytes()
        data = concat(prose_pdf(), sheet, text_page())
        result, context = run_with(data, SheetStub(Storage()))
        assert context.drawing_verdicts[2].is_drawing
        assert page_route.plan(context).mineru_pages == [2]
        assert result.ladder["page_routes"]["2"] == "mineru:drawing"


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



# ------------------------------------------------- таблицы, формулы, картинки
from core.ladder import text_layer_route  # noqa: E402


def one_page(draw):
    document = fitz.open()
    page = document.new_page()
    draw(page)
    return document.tobytes()


def page_verdict(data):
    context = DocumentContext(uri="documents/x", file_type="pdf", metadata={},
                              storage=Storage({"documents/x": data}), data=data)
    return text_layer_route.analyse(context, context.drawing_verdicts).pages[0]


def _prose(page):
    _text(page, rows=40)


def _formula_font(page):
    _text(page, rows=30)
    page.insert_text((60, 700), "a+b<=c", fontname="symb", fontsize=11)


def _math_symbols(page):
    _text(page, rows=30)
    page.insert_text((60, 700), "x ± 2 × y ÷ 3 = 5 µm", fontsize=11)


def _scripts(page):
    _text(page, rows=30)
    for row in range(3):
        y = 640 + row * 20
        page.insert_text((60, y), "E = mc", fontsize=11)
        page.insert_text((96, y - 4), "2", fontsize=6)


def _weak_drawing_many_chars(page):
    _text(page, rows=45)
    for k in range(10):
        page.draw_line((300 + k * 8, 700), (330 + k * 8, 740))


def _weak_drawing_few_chars(page):
    page.insert_text((60, 60), "Scheme of the pump unit, general arrangement view", fontsize=11)
    page.insert_text((60, 80), "Sheet 1 of 1, see notes on the next sheet", fontsize=11)
    for k in range(10):
        page.draw_line((300 + k * 8, 700), (330 + k * 8, 740))


def _image(page, rect, px=200, shade=180):
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, px, px), False)
    pix.clear_with(shade)
    page.insert_image(fitz.Rect(*rect), pixmap=pix)


def _small_image(page):
    """Значок 20×20 пт — украшение, не в счёт."""
    _text(page, rows=30)
    _image(page, (500, 780, 520, 800), px=80)


def _stamp_image(page):
    """Картинка размером со штамп (~2 % листа) на свободном месте."""
    _text(page, rows=30)
    _image(page, (420, 700, 520, 800))


def _large_image(page):
    _text(page, rows=10)
    _image(page, (100, 400, 500, 780))


def _image_under_text(page):
    _text(page, rows=30)
    _image(page, (50, 60, 150, 160))


def logo_document(pages=3):
    """Логотип в шапке каждой страницы и проза."""
    document = fitz.open()
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 300, 120), False)
    pix.clear_with(90)
    for _ in range(pages):
        page = document.new_page()
        _text(page, rows=30)
        page.insert_image(fitz.Rect(420, 700, 570, 760), pixmap=pix)
    return document.tobytes()


def all_verdicts(data):
    context = DocumentContext(uri="documents/x", file_type="pdf", metadata={},
                              storage=Storage({"documents/x": data}), data=data)
    return text_layer_route.analyse(context, context.drawing_verdicts)


class TestPageRouteRules:
    @pytest.mark.parametrize("draw, reason", [
        (lambda page: _empty_grid_page(page), "grid_no_table"),
        (_formula_font, "formula"),
        (_math_symbols, "formula"),
        (_scripts, "formula"),
        (_weak_drawing_many_chars, "drawing"),
        (_weak_drawing_few_chars, "drawing"),
        (_large_image, "image_large"),
        (_image_under_text, "image_under_text"),
    ])
    def test_goes_to_mineru(self, flags_on, draw, reason):
        verdict = page_verdict(one_page(draw))
        assert verdict.route == "mineru"
        assert page_route.reason_code(verdict.reason) == reason

    def test_plain_prose_stays_on_text_layer(self, flags_on):
        assert page_verdict(one_page(_prose)).route == "text"

    def test_decorative_icon_is_ignored(self, flags_on):
        verdict = page_verdict(one_page(_small_image))
        assert verdict.route == "text" and verdict.signals["images_decorative"] == 1

    def test_logo_on_every_page_is_ignored(self, flags_on):
        verdict = all_verdicts(logo_document(3))
        assert [p.route for p in verdict.pages] == ["text"] * 3
        assert all(p.signals["images_repeated"] == 1 for p in verdict.pages)

    def test_same_image_on_one_page_only_is_not_a_logo(self, flags_on):
        assert page_verdict(logo_document(1)).route == "mineru"

    def test_whole_document_route_unchanged_without_page_route(self, monkeypatch):
        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", True)
        monkeypatch.setattr(settings, "LADDER_PAGE_ROUTE", False)
        for draw in (_grid_page, _math_symbols, _scripts, _weak_drawing_many_chars, _small_image):
            assert page_verdict(one_page(draw)).route == "text"


def _grid_page(page):
    from tests.unit.test_ladder_text_layer_route import _grid

    _text(page, rows=12)
    _grid(page)


def _empty_grid_page(page):
    """Сетка линий без текста в клетках: find_tables таблицы не даёт."""
    _text(page, rows=12)
    for k in range(5):
        page.draw_line((60, 300 + k * 24), (420, 300 + k * 24))
        page.draw_line((60 + k * 90, 300), (60 + k * 90, 396))


class FakeTextPage:
    def __init__(self, spans):
        self.spans = spans

    def get_text(self, kind):
        return {"blocks": [{"lines": [{"spans": [{"text": "x", "bbox": b} for b in self.spans]}]}]}


class TestTableCompleteness:
    def test_table_with_all_text_in_cells_stays_on_text_layer(self, flags_on):
        verdict = page_verdict(one_page(_grid_page))
        assert verdict.route == "text" and verdict.signals["tables"] == 1

    def test_incomplete_table_goes_to_mineru(self, flags_on, monkeypatch):
        monkeypatch.setattr(text_layer_route, "_tables_complete", lambda page, cells: False)
        verdict = page_verdict(one_page(_grid_page))
        assert verdict.route == "mineru"
        assert page_route.reason_code(verdict.reason) == "table_incomplete"

    def test_span_outside_any_cell_is_incomplete(self):
        table = ([0, 0, 100, 100], [[0, 0, 50, 50], [50, 0, 100, 50], [0, 50, 50, 100]])
        assert text_layer_route._tables_complete(FakeTextPage([[10, 10, 20, 20], [200, 200, 210, 210]]), [table])
        assert not text_layer_route._tables_complete(FakeTextPage([[60, 60, 80, 80]]), [table])

    def test_table_without_cells_is_incomplete(self):
        assert not text_layer_route._tables_complete(FakeTextPage([]), [([0, 0, 1, 1], [])])


class TestReportAgreesWithRouter:
    def test_same_per_page_decision(self, tmp_path, flags_on):
        import importlib.util
        from pathlib import Path

        script = Path(__file__).resolve().parents[2] / "tools" / "textlayer_route_report.py"
        spec = importlib.util.spec_from_file_location("textlayer_route_report", script)
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        fixtures = {
            "mixed": mixed_document(), "prose": prose_pdf(2),
            "grid": one_page(_grid_page), "scripts": one_page(_scripts),
            "weak": one_page(_weak_drawing_many_chars), "icon": one_page(_small_image),
            "logo": logo_document(3), "stamp": one_page(_stamp_image),
        }
        for name, data in fixtures.items():
            (tmp_path / f"{name}.pdf").write_bytes(data)
            entry = report.report_one(tmp_path / f"{name}.pdf", None)
            context = DocumentContext(uri="documents/x", file_type="pdf", metadata={},
                                      storage=Storage({"documents/x": data}), data=data)
            pages = text_layer_route.analyse(context, context.drawing_verdicts).pages
            assert [(p["page"], p["route"]) for p in entry["page_route_pages"]] == \
                [(p.page, p.route) for p in pages]
            for page in pages:
                if page.route == "text":
                    assert not text_layer_route.page_route_unsafe(page.signals)


class TestReportReasons:
    def test_reason_counts_per_page_and_document(self):
        import importlib.util
        from pathlib import Path

        script = Path(__file__).resolve().parents[2] / "tools" / "textlayer_route_report.py"
        spec = importlib.util.spec_from_file_location("textlayer_route_report", script)
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)

        def page(no, route, reason="", **signals):
            return {"page": no, "route": route, "reason": reason, "signals": signals}

        documents = [
            {"file": "a", "pages": [{}, {}, {}], "page_route_pages": [
                page(1, "text", "текст", images_repeated=1),
                page(4, "text", "текст", stamp_ocr="ok"),
                page(2, "mineru", "картинка крупнее штампа"),
                page(3, "mineru", "картинка крупнее штампа"),
            ]},
            {"file": "b", "pages": [{}, {}], "page_route_pages": [
                page(1, "mineru", "признак чертежа: наклонные отрезки и кривые"),
                page(2, "mineru", "формула"),
            ]},
            {"file": "c", "page_count": 4},
        ]
        totals = report._page_route_totals(documents)
        assert totals["mineru_reasons"] == {"whole_document": 4, "image_large": 2, "drawing": 1, "formula": 1}
        assert totals["mineru_reasons_documents"] == {
            "image_large": 1, "drawing": 1, "formula": 1, "whole_document": 1}
        assert totals["pages_kept_repeated_image"] == 1
        assert totals["pages_kept_stamp_ocr"] == 1


class TestStampOcr:
    def test_stamp_is_read_and_page_stays_on_text_layer(self, flags_on, monkeypatch):
        monkeypatch.setattr(text_layer_route, "_crop_ocr", lambda image: "ВЕРНО  Иванов")
        verdict = all_verdicts(one_page(_stamp_image))
        page = verdict.pages[0]
        assert page.route == "text" and page.signals["stamp_ocr"] == "ok"
        (block,) = verdict.image_blocks[1]
        assert block.text == "ВЕРНО Иванов" and block.method == "image_ocr" and block.page == 1

    def test_stamp_block_reaches_output(self, flags_on, monkeypatch):
        monkeypatch.setattr(text_layer_route, "_crop_ocr", lambda image: "ВЕРНО Иванов")
        result, stub, _ = run(one_page(_stamp_image))
        assert not stub.calls
        stamp = [b for b in result.blocks if b.method == "image_ocr"]
        assert [b.text for b in stamp] == ["ВЕРНО Иванов"]
        assert result.blocks[-1].method == "image_ocr"

    def test_ocr_failure_sends_page_to_mineru(self, flags_on, monkeypatch):
        def broken(image):
            raise RuntimeError("Tesseract process timeout")

        monkeypatch.setattr(text_layer_route, "_crop_ocr", broken)
        page = all_verdicts(one_page(_stamp_image)).pages[0]
        assert page.route == "mineru" and page.signals["stamp_ocr"] == "failed"
        assert page_route.reason_code(page.reason) == "stamp_ocr_failed"

    def test_stamp_image_without_page_route_keeps_old_rule(self, monkeypatch):
        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", True)
        monkeypatch.setattr(settings, "LADDER_PAGE_ROUTE", False)
        verdict = all_verdicts(one_page(_stamp_image))
        assert verdict.pages[0].route == "mineru" and not verdict.image_blocks


def test_drawing_reason_mentioning_tables_is_drawing():
    assert page_route.reason_code("признак чертежа: короткие отрезки вне таблиц") == "drawing"
