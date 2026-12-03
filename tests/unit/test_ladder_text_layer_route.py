"""
LADDER_TEXT_LAYER_ROUTE: цифровой PDF с таблицами остаётся на уровне 2,
таблицы собираются из векторной сетки файла, MinerU не зовётся. Чертёж,
скан, повёрнутый лист и крупная картинка идут прежним путём; офисные файлы
MinerU не вызывают ни с флагом, ни без.
"""

import io

import pytest

from core import filetypes
from core.config import settings
from core.ladder import text_layer_route
from core.ladder.base import Strategy
from core.ladder.context import DocumentContext
from core.ladder.router import LadderRouter
from core.ladder.strategies.native_text import DocxStrategy, PdfTextLayerStrategy
from core.ladder.strategies.tabular import SpreadsheetStrategy

fitz = pytest.importorskip("fitz")

TEXT = "plain running text of the document body line number"


class Layout(Strategy):
    """Заглушка уровня 5: считает обращения к MinerU и отказывает."""

    level = 5
    name = "mineru_layout"
    method = "layout"
    exhaustive = False

    def __init__(self):
        self.calls = 0

    def applicable(self, context):
        return context.kind in (filetypes.KIND_PDF, filetypes.KIND_IMAGE)

    def run(self, context):
        self.calls += 1
        raise RuntimeError("MinerU в тесте не нужен")


def _text(page, top=60, rows=12):
    for row in range(rows):
        page.insert_text((50, top + row * 14), f"{TEXT} {row}", fontsize=10)


def _grid(page, x0=60, y0=300, cols=3, rows=4, w=120, h=24):
    for r in range(rows + 1):
        page.draw_line((x0, y0 + r * h), (x0 + cols * w, y0 + r * h))
    for c in range(cols + 1):
        page.draw_line((x0 + c * w, y0), (x0 + c * w, y0 + rows * h))
    for r in range(rows):
        for c in range(cols):
            label = f"head {c}" if r == 0 else f"cell {r}-{c}"
            page.insert_text((x0 + c * w + 6, y0 + r * h + 16), label, fontsize=10)


def table_pdf(blank_page=False, rotate=0, picture=None):
    document = fitz.open()
    page = document.new_page()
    _text(page)
    _grid(page)
    if picture:
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 40, 40), False)
        pix.clear_with(200)
        page.insert_image(fitz.Rect(50, 500, 50 + picture[0], 500 + picture[1]), pixmap=pix)
    if rotate:
        page.set_rotation(rotate)
    if blank_page:
        document.new_page()
    second = document.new_page()
    _text(second)
    return document.tobytes()


def drawing_pdf():
    document = fitz.open()
    w, h = 2384, 1684
    page = document.new_page(width=w, height=h)
    page.draw_rect(fitz.Rect(57, 14, w - 14, h - 14), width=1.5)
    x0, y0 = w - 14 - 525, h - 14 - 155
    for k in range(9):
        page.draw_line((x0, y0 + k * 155 / 8), (w - 14, y0 + k * 155 / 8))
    for k in range(8):
        page.draw_line((x0 + k * 75, y0), (x0 + k * 75, h - 14))
    for k in range(150):
        page.draw_line((100 + k * 9, 100), (300 + k * 9, 900))
    page.insert_text((x0 + 10, y0 + 40), "Housing assembly drawing scale 1:2", fontsize=14)
    _grid(page, x0=200, y0=1100)
    return document.tobytes()


def scan_pdf():
    source = fitz.open(stream=table_pdf(), filetype="pdf")
    document = fitz.open()
    pix = source[0].get_pixmap(dpi=72)
    page = document.new_page()
    page.insert_image(page.rect, pixmap=pix)
    return document.tobytes()


def docx_bytes(table=True):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph(TEXT)
    if table:
        grid = document.add_table(rows=2, cols=2)
        for r in range(2):
            for c in range(2):
                grid.cell(r, c).text = f"c{r}{c}"
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def run(data, file_type="pdf"):
    layout = Layout()
    router = LadderRouter(
        strategies=[PdfTextLayerStrategy(), DocxStrategy(), SpreadsheetStrategy(), layout],
        enabled_levels=[1, 2, 3, 4, 5, 6, 7],
    )
    context = DocumentContext(uri="documents/x", file_type=file_type, metadata={}, data=data)
    try:
        result = router.parse(context)
    except Exception:  # noqa: BLE001 — скан без MinerU разобрать нечем
        result = None
    return result, layout.calls, context


def tables(result):
    return [b for b in result.blocks if b.type == "table"]


@pytest.fixture
def route_on(monkeypatch):
    monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", True)


@pytest.fixture
def route_off(monkeypatch):
    monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", False)


class TestFlagOff:
    def test_ruled_table_goes_to_mineru_as_before(self, route_off):
        result, calls, context = run(table_pdf())
        assert context.classification.genre == "mixed"
        assert calls == 1
        assert result.parser_name == "pdf_text_layer" and not tables(result)

    def test_level_two_output_unchanged(self, route_off, monkeypatch):
        before, _, _ = run(table_pdf())
        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", True)
        monkeypatch.setattr(text_layer_route, "verdict",
                            lambda context: text_layer_route.RouteVerdict(False, "тест"))
        after, _, _ = run(table_pdf())
        assert [b.model_dump() for b in before.blocks] == [b.model_dump() for b in after.blocks]


class TestFlagOn:
    def test_born_digital_table_stays_on_text_layer(self, route_on):
        result, calls, _ = run(table_pdf())
        assert calls == 0
        assert result.ladder["chosen_level"] == 2
        (table,) = tables(result)
        assert table.table_data["headers"] == ["head 0", "head 1", "head 2"]
        assert table.table_data["rows"][0] == ["cell 1-0", "cell 1-1", "cell 1-2"]
        # Текст ячеек не повторяется абзацем рядом с таблицей.
        flat = " ".join(b.text or "" for b in result.blocks if b.type == "text")
        assert "cell 1-0" not in flat and f"{TEXT} 0" in flat

    def test_table_sits_between_paragraphs_in_reading_order(self, route_on):
        result, _, _ = run(table_pdf())
        first_page = [b for b in result.blocks if b.page == 1]
        kinds = [b.type for b in first_page]
        assert kinds[0] == "text" and "table" in kinds

    def test_blank_page_is_confirmed_not_escalated(self, route_on):
        result, calls, _ = run(table_pdf(blank_page=True))
        assert calls == 0
        assert result.confirmed_blank_pages == [2]

    def test_office_never_calls_mineru(self, route_on):
        for table in (True, False):
            result, calls, _ = run(docx_bytes(table), "docx")
            assert calls == 0 and result.parser_name == "docx"

    def test_office_without_flag_never_calls_mineru(self, route_off):
        _, calls, _ = run(docx_bytes(), "docx")
        assert calls == 0


class TestStillMinerU:
    def test_drawing_sheet(self, route_on):
        _, calls, context = run(drawing_pdf())
        assert context.classification.genre == "drawing"
        assert calls == 1
        assert not text_layer_route.verdict(context).eligible

    def test_scan(self, route_on):
        _, calls, context = run(scan_pdf())
        assert context.text_layer is None
        assert calls == 1

    def test_rotated_page(self, route_on):
        # find_tables на /Rotate меняет местами строки и колонки.
        result, calls, _ = run(table_pdf(rotate=90))
        assert calls == 1 and not tables(result)

    def test_large_picture(self, route_on):
        _, calls, context = run(table_pdf(picture=(400, 300)))
        assert calls == 1
        assert "картинка" in text_layer_route.verdict(context).reason

    def test_small_picture_is_fine(self, route_on):
        _, calls, _ = run(table_pdf(picture=(60, 40)))
        assert calls == 0


class TestCacheKey:
    def test_route_settings_in_key_only_when_on(self, monkeypatch):
        from core.ladder import result_cache

        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", False)
        off = result_cache.settings_snapshot()
        assert "LADDER_TEXT_LAYER_ROUTE" not in off
        assert "LADDER_TEXT_LAYER_ROUTE_MAX_IMAGE_SHARE" not in off
        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", True)
        on = result_cache.settings_snapshot()
        assert on["LADDER_TEXT_LAYER_ROUTE"] is True
        assert on["LADDER_TEXT_LAYER_ROUTE_MAX_IMAGE_SHARE"] == settings.LADDER_TEXT_LAYER_ROUTE_MAX_IMAGE_SHARE
