"""
Проход по областям надписей (DRAWING_REGION_CROPS): склейка строк детектора в
области, чтение вырезок моделью, слияние со строками листа.

Детектор и модель поддельные: проверяется договор прохода (что спрашивается,
что попадает в строки листа, что пишется в payload, что без флага ничего не
меняется), а не качество распознавания.
"""

import pytest

from core.config import settings
from core.drawing_processor import DrawingProcessor
from core.providers import qwen_client, text_regions
from core.providers.qwen_client import QwenVisionClient, SheetReading

pytest.importorskip("numpy")
pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from tests.fixtures import synthetic_sheet as sheet  # noqa: E402

SHEET_URI = "assets/doc-1/sheet.png"


class FakeQwen:
    def __init__(self, region_lines):
        self.available = True
        self.model = "fake-vl"
        self.region_lines = region_lines
        self.region_boxes = None

    def read_sheet(self, image, hint="", **_):
        return SheetReading(sheet_type="detail", annotations=[])

    def read_title_block(self, image):
        return None

    def read_table(self, image):
        return None

    def transcribe(self, image):
        return ["ТАДУ 302389.001", "Масса 3,74"]

    def read_regions(self, image, boxes, until=None):
        self.region_boxes = list(boxes)
        return self.region_lines, 0


@pytest.fixture
def storage(temp_storage):
    temp_storage.write_file(SHEET_URI, sheet.png_bytes())
    return temp_storage


class TestGroup:
    def test_neighbouring_lines_merge_into_one_region(self):
        lines = [[100, 100, 200, 120], [100, 125, 220, 145], [100, 150, 180, 170]]
        assert text_regions.group(lines, 700) == [[100, 100, 220, 170]]

    def test_distant_lines_stay_apart(self):
        lines = [[100, 100, 200, 120], [900, 900, 1000, 920]]
        assert len(text_regions.group(lines, 700)) == 2

    def test_region_side_is_capped(self):
        # Строки вплотную, но вместе шире предела: склеиваются только до него.
        lines = [[x, 100, x + 190, 120] for x in range(0, 1000, 200)]
        found = text_regions.group(lines, 500)
        assert len(found) > 1
        assert all(r[2] - r[0] <= 500 for r in found)

    def test_empty(self):
        assert text_regions.group([], 700) == []


class TestRegions:
    def test_fractions_with_margin_and_cap(self, monkeypatch):
        image = Image.new("RGB", (1000, 500), "white")
        lines = [[100, 100, 200, 120], [600, 300, 610, 305], [800, 400, 900, 450]]
        monkeypatch.setattr(text_regions, "detect_lines", lambda img: lines)
        monkeypatch.setattr(settings, "DRAWING_REGION_MARGIN", 10)
        monkeypatch.setattr(settings, "DRAWING_REGION_MAX_SIDE", 50)
        boxes = text_regions.regions(image, limit=2)
        # Самая крупная область (100×50 px) отброшена — мелкие выноски
        # остаются; порядок — сверху вниз.
        assert boxes == [[0.09, 0.18, 0.21, 0.26, False], [0.59, 0.58, 0.62, 0.63, False]]

    def test_upright_lines_mark_region_vertical(self, monkeypatch):
        image = Image.new("RGB", (1000, 1000), "white")
        monkeypatch.setattr(text_regions, "detect_lines",
                            lambda img: [[100, 100, 120, 300], [500, 500, 700, 520]])
        monkeypatch.setattr(settings, "DRAWING_REGION_MARGIN", 0)
        flags = [box[4] for box in text_regions.regions(image)]
        assert flags == [True, False]

    def test_column_of_short_lines_is_not_vertical(self, monkeypatch):
        # Столбец номеров позиций: область высокая, но строки в ней лежат.
        image = Image.new("RGB", (1000, 1000), "white")
        column = [[100, y, 140, y + 20] for y in range(100, 400, 25)]
        monkeypatch.setattr(text_regions, "detect_lines", lambda img: column)
        assert [box[4] for box in text_regions.regions(image)] == [False]

    def test_detector_failure_gives_no_regions(self, monkeypatch):
        def boom(img):
            raise RuntimeError("onnx")
        monkeypatch.setattr(text_regions, "detect_lines", boom)
        assert text_regions.regions(Image.new("RGB", (10, 10))) == []

    def test_missing_model_gives_no_lines(self, monkeypatch):
        monkeypatch.setattr(text_regions, "_session", None)
        monkeypatch.setattr(text_regions, "_failed", False)
        monkeypatch.setattr(settings, "DRAWING_REGION_DET_MODEL", "/nonexistent/det.onnx")
        assert text_regions.detect_lines(Image.new("RGB", (64, 64))) == []


class TestProcessorPass:
    def _process(self, storage, monkeypatch, enabled, region_lines, **kwargs):
        monkeypatch.setattr(settings, "DRAWING_REGION_CROPS", enabled)
        monkeypatch.setattr(settings, "DRAWING_TRANSCRIBE_TILES", False)
        monkeypatch.setattr(text_regions, "regions", lambda image: [[0.1, 0.1, 0.3, 0.2]])
        qwen = FakeQwen(region_lines)
        kwargs.setdefault("transcribe", True)
        result = DrawingProcessor(storage, qwen=qwen).process(SHEET_URI, {}, **kwargs)
        return result["payload"], qwen

    def test_region_lines_join_sheet_lines_without_repeats(self, storage, monkeypatch):
        payload, qwen = self._process(
            storage, monkeypatch, True, [["Масса 3,74", "HL7"], ["п.11", "HL7"]],
        )
        assert payload["transcript_lines"] == ["ТАДУ 302389.001", "Масса 3,74", "HL7", "п.11"]
        assert payload["region_crops"] == {"regions": 1, "unread": 0, "added_lines": 2}
        assert qwen.region_boxes == [[0.1, 0.1, 0.3, 0.2]]

    def test_flag_off_changes_nothing(self, storage, monkeypatch):
        payload, qwen = self._process(storage, monkeypatch, False, [["HL7"]])
        assert payload["transcript_lines"] == ["ТАДУ 302389.001", "Масса 3,74"]
        assert "region_crops" not in payload
        assert qwen.region_boxes is None


    def test_not_run_on_view_crops(self, storage, monkeypatch):
        # Вырезки видов MinerU и картинки идут через process без transcribe.
        _payload, qwen = self._process(storage, monkeypatch, True, [["HL7"]], transcribe=False)
        assert qwen.region_boxes is None

    def test_not_run_on_text_only_rescan(self, storage, monkeypatch):
        _payload, qwen = self._process(storage, monkeypatch, True, [["HL7"]], text_only=True)
        assert qwen.region_boxes is None

    def test_failure_keeps_sheet_lines(self, storage, monkeypatch):
        def boom(image, boxes, until=None):
            raise RuntimeError("worker died")
        monkeypatch.setattr(FakeQwen, "read_regions", boom)
        payload, _qwen = self._process(storage, monkeypatch, True, [])
        assert payload["transcript_lines"] == ["ТАДУ 302389.001", "Масса 3,74"]
        assert "region_crops" not in payload

    def test_deadline_keeps_reserve_for_title_block(self, storage, monkeypatch):
        seen = {}

        def capture(self, image, boxes, until=None):
            seen["until"] = until
            return [], 0
        monkeypatch.setattr(FakeQwen, "read_regions", capture)
        monkeypatch.setattr(settings, "DRAWING_TIME_BUDGET", 420)
        monkeypatch.setattr(settings, "DRAWING_SHEET_TILE_RESERVE", 120)
        import time
        before = time.monotonic()
        self._process(storage, monkeypatch, True, [])
        assert before + 300 - 5 <= seen["until"] <= time.monotonic() + 300


class TestClientReadRegions:
    def test_reads_each_crop_and_rotates_vertical(self, monkeypatch):
        client = QwenVisionClient(endpoint="http://vl.invalid", model="fake")
        seen = []

        def piece(image):
            seen.append(image.size)
            return ["line %d" % len(seen)], False

        monkeypatch.setattr(client, "_transcribe_piece", piece)
        monkeypatch.setattr(qwen_client, "enlarge_small", lambda image, side: image)
        image = Image.new("RGB", (1000, 1000), "white")
        parts, unread = client.read_regions(
            image, [[0.0, 0.0, 0.2, 0.1, False], [0.5, 0.0, 0.55, 0.3, True]],
        )
        assert unread == 0
        assert len(parts) == 2
        # Вторая вырезка 50×300 помечена вертикальной: модель видит её повёрнутой.
        assert sorted(seen) == [(200, 100), (300, 50)]

    def test_vertical_crop_turns_clockwise(self, monkeypatch):
        # Размер вдоль вертикальной линии читается снизу вверх: верх текста
        # смотрит влево. После поворота по часовой стрелке левый край
        # вырезки (чёрный) должен оказаться сверху.
        client = QwenVisionClient(endpoint="http://vl.invalid", model="fake")
        seen = []
        monkeypatch.setattr(client, "_transcribe_piece", lambda image: (seen.append(image) or ["x"], False))
        monkeypatch.setattr(qwen_client, "enlarge_small", lambda image, side: image)
        image = Image.new("RGB", (100, 300), "white")
        image.paste((0, 0, 0), (0, 0, 20, 300))
        client.read_regions(image, [[0.0, 0.0, 1.0, 1.0, True]])
        turned = seen[0]
        assert turned.size == (300, 100)
        assert turned.getpixel((150, 5)) == (0, 0, 0)
        assert turned.getpixel((150, 95)) == (255, 255, 255)

    def test_unanswered_region_is_counted(self, monkeypatch):
        client = QwenVisionClient(endpoint="http://vl.invalid", model="fake")
        monkeypatch.setattr(client, "_transcribe_piece", lambda image: (None, False))
        parts, unread = client.read_regions(Image.new("RGB", (100, 100)), [[0, 0, 0.5, 0.5]])
        assert parts == [] and unread == 1
