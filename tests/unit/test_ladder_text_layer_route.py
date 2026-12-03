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


def _gost_frame(page, title_rows=8, title_cols=7):
    """Рамка формата, сетка основной надписи и графы полей подшивки (ГОСТ 2.104)."""
    w, h = page.rect.width, page.rect.height
    page.draw_rect(fitz.Rect(57, 14, w - 14, h - 14), width=1.2)
    x0, y0 = w - 14 - 525 * 0.95, h - 14 - 155
    for k in range(title_rows + 1):
        page.draw_line((x0, y0 + k * 155 / title_rows), (w - 14, y0 + k * 155 / title_rows))
    for k in range(title_cols + 1):
        page.draw_line((x0 + k * 70, y0), (x0 + k * 70, h - 14))
    page.insert_text((x0 + 80, y0 + 60), "Пояснительная записка", fontsize=12, fontname="helv")
    for k, label in enumerate(("Инв. N подл.", "Подп. и дата", "Взам. инв. N")):
        page.insert_text((30, h - 40 - k * 120), label, fontsize=8, rotate=90)


def gost_text_pdf(pages=2):
    """Текстовый документ по ГОСТ 2.105: рамка, штамп, проза."""
    document = fitz.open()
    for _ in range(pages):
        page = document.new_page()
        _gost_frame(page)
        _text(page, top=40, rows=40)
    return document.tobytes()


def _drawing_content(page, x0=80, y0=60):
    """Вид детали: контур короткими отрезками, окружности, штриховка, размеры."""
    for k in range(30):
        page.draw_line((x0 + k * 8, y0 + 200), (x0 + k * 8 + 8, y0 + 200))
        page.draw_line((x0 + k * 8, y0 + 260), (x0 + k * 8, y0 + 268))
    for k in range(12):
        page.draw_line((x0 + k * 10, y0 + 300), (x0 + k * 10 + 30, y0 + 330))
    page.draw_circle((x0 + 300, y0 + 150), 40)
    page.draw_circle((x0 + 300, y0 + 150), 20)
    for k, dim in enumerate(("Ø40", "R5", "120±0,5", "45°", "M12x1,5", "Ø20 H7/f7", "80")):
        page.insert_text((x0 + 40 + k * 50, y0 + 190), dim, fontsize=9)
    page.insert_text((x0, y0 + 420), "1. Неуказанные предельные отклонения размеров H14, h14.",
                     fontsize=9)


def drawing_pdf():
    """Лист-чертёж A4 в рамке: короткие отрезки, кривые, размерные надписи."""
    document = fitz.open()
    page = document.new_page()
    _gost_frame(page)
    _drawing_content(page)
    return document.tobytes()


def drawing_without_frame_pdf():
    """Как случай с прода: без рамки, штамп маленький, размеры и резьба текстом."""
    document = fitz.open()
    page = document.new_page()
    _text(page, top=500, rows=6)
    _drawing_content(page)
    return document.tobytes()


def stamp_pdf():
    """Текстовая страница и маленький штамп ЭП картинкой с текстом."""
    document = fitz.open()
    page = document.new_page()
    _text(page, rows=30)
    stamp = fitz.open()
    sp = stamp.new_page(width=200, height=80)
    sp.draw_rect(sp.rect, color=(0, 0, 1))
    sp.insert_text((10, 30), "SIGNED ELECTRONICALLY", fontsize=10, color=(0, 0, 1))
    pix = sp.get_pixmap(dpi=72)
    page.insert_image(fitz.Rect(380, 740, 500, 788), pixmap=pix)
    return document.tobytes()


def mixed_pdf():
    """Две страницы текста и одна страница-чертёж."""
    document = fitz.open(stream=table_pdf(), filetype="pdf")
    document.insert_pdf(fitz.open(stream=drawing_pdf(), filetype="pdf"))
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


class TestGost:
    def test_gost_text_page_goes_to_text_layer(self, route_on):
        result, calls, context = run(gost_text_pdf())
        assert calls == 0
        verdict = text_layer_route.verdict(context)
        assert [p.route for p in verdict.pages] == ["text", "text"]
        flat = " ".join(b.text or "" for b in result.blocks)
        assert f"{TEXT} 39" in flat

    def test_gost_text_page_without_flag_unchanged(self, route_off):
        _, _, context = run(gost_text_pdf())
        assert "text_layer_route_demoted" not in context.classification.signals


# Жёсткая проверка безопасности: лист с чертежом и лист со штампом-картинкой
# никогда не идут только по слою — ни сами, ни в составе документа.
SAFETY = {
    "drawing_in_frame": drawing_pdf,
    "drawing_without_frame": drawing_without_frame_pdf,
    "stamp_image": stamp_pdf,
    "mixed_with_drawing_page": mixed_pdf,
}


class TestStillMinerU:
    @pytest.mark.parametrize("name", sorted(SAFETY))
    def test_never_text_only(self, route_on, name):
        result, calls, context = run(SAFETY[name]())
        verdict = text_layer_route.analyse(context, context.drawing_verdicts)
        assert not verdict.eligible
        assert verdict.mineru_pages
        assert calls == 1

    def test_drawing_page_reasons(self, route_on):
        _, _, context = run(drawing_pdf())
        (page,) = text_layer_route.analyse(context, context.drawing_verdicts).pages
        assert page.route == "mineru" and page.drawing_signal

    def test_mixed_doc_is_routed_per_page_but_sent_whole(self, route_on):
        _, _, context = run(mixed_pdf())
        verdict = text_layer_route.analyse(context, context.drawing_verdicts)
        assert verdict.mineru_pages == [3]
        assert 1 in verdict.text_pages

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

    def test_tiny_icon_is_fine(self, route_on):
        # 40×40 пикселей на 12×12 пт: меньше 1 % листа, текста в ней не прочесть.
        _, calls, _ = run(table_pdf(picture=(12, 12)))
        assert calls == 0


class TestCacheKey:
    def test_route_settings_in_key_only_when_on(self, monkeypatch):
        from core.ladder import result_cache

        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", False)
        off = result_cache.settings_snapshot()
        assert "LADDER_TEXT_LAYER_ROUTE" not in off
        assert "LADDER_TEXT_LAYER_ROUTE_IMAGE_SHARE" not in off
        assert "LADDER_TEXT_LAYER_ROUTE_IMAGE_PX" not in off
        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", True)
        on = result_cache.settings_snapshot()
        assert on["LADDER_TEXT_LAYER_ROUTE"] is True
        assert on["LADDER_TEXT_LAYER_ROUTE_IMAGE_SHARE"] == settings.LADDER_TEXT_LAYER_ROUTE_IMAGE_SHARE
        assert on["LADDER_TEXT_LAYER_ROUTE_IMAGE_PX"] == settings.LADDER_TEXT_LAYER_ROUTE_IMAGE_PX


class TestReport:
    def test_report_on_synthetic_folder(self, tmp_path, monkeypatch, capsys):
        import importlib.util
        from pathlib import Path

        script = Path(__file__).resolve().parents[2] / "tools" / "textlayer_route_report.py"
        spec = importlib.util.spec_from_file_location("textlayer_route_report", script)
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        monkeypatch.setattr(settings, "LADDER_TEXT_LAYER_ROUTE", False)

        for name, make in {"gost": gost_text_pdf, "table": table_pdf, "drawing": drawing_pdf,
                           "stamp": stamp_pdf, "mixed": mixed_pdf, "scan": scan_pdf}.items():
            (tmp_path / f"{name}.pdf").write_bytes(make())
        (tmp_path / "gost.md").write_text(f"{TEXT} 0 {TEXT} 1", encoding="utf-8")
        out = tmp_path / "route.json"
        code = report.main([str(tmp_path), "--out", str(out), "--compare-mineru-dir", str(tmp_path)])
        assert code == 0
        data = __import__("json").loads(out.read_text(encoding="utf-8"))
        totals = data["totals"]
        assert totals["documents"] == 6 and totals["errors"] == 0
        assert totals["drawing_signal_pages_routed_text"] == 0
        eligible = {Path(d["file"]).stem for d in data["documents"] if d["eligible"]}
        assert eligible == {"gost", "table"}
        assert totals["pages_text_layer"] == 4
        assert totals["word_loss_vs_mineru"]["max"] == 0.0

    def test_guard_flags_drawing_signals(self):
        import importlib.util
        from pathlib import Path

        script = Path(__file__).resolve().parents[2] / "tools" / "textlayer_route_report.py"
        spec = importlib.util.spec_from_file_location("textlayer_route_report", script)
        report = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(report)
        docs = [{"file": "x.pdf", "eligible": True, "pages": [
            {"page": 1, "route": "text", "reason": "", "signals": {"dim_lines": 9}},
            {"page": 2, "route": "text", "reason": "", "signals": {"chars": 900}},
        ]}]
        totals = report.summarise(docs)
        assert totals["drawing_signal_pages_routed_text"] == 1
