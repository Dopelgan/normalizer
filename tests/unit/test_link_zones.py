"""
Зоны, где величина не связывается с деталью (DRAWING_LINK_ZONES_BY_CELLS).

Ложная «таблица» поверх вида (сетка из размерных линий и штриховки) и
«штамп» в половину листа больше не выключают связывание размеров вида;
значение в ячейке настоящей таблицы по-прежнему не связывается.
"""

from types import SimpleNamespace

import pytest

from core.config import settings
from core.providers import dimension_links as DL
from core.providers import drawing_vision


def region(kind, bbox, cells=()):
    return SimpleNamespace(kind=kind, bbox=list(bbox), cells=[list(c) for c in cells])


def size(value, bbox):
    return {"category": "size", "value": value, "bbox": list(bbox)}


# «Таблица» на половину листа с крупными ячейками: сетка из линий вида.
FAKE_TABLE = region("table", [0.1, 0.1, 0.7, 0.5],
                    cells=[[0.1, 0.1, 0.4, 0.3], [0.4, 0.1, 0.7, 0.3],
                           [0.1, 0.3, 0.4, 0.5], [0.4, 0.3, 0.7, 0.5]])
# Размер, надпись которого пересекает линию сетки.
DIMENSION = size("⌀19", [0.38, 0.2, 0.42, 0.22])
# Настоящая таблица исполнений и значение в её ячейке.
REAL_TABLE = region("table", [0.6, 0.6, 0.9, 0.7],
                    cells=[[0.6, 0.6, 0.75, 0.65], [0.75, 0.6, 0.9, 0.65]])
CELL_VALUE = size("1248", [0.62, 0.61, 0.66, 0.64])


@pytest.fixture
def by_cells(monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_LINK_ZONES_BY_CELLS", True)


def layout(*regions):
    return SimpleNamespace(regions=list(regions), signals={}, frame=None, image=None)


class TestFlagOff:
    def test_dimension_inside_fake_table_is_excluded_as_before(self, monkeypatch):
        monkeypatch.setattr(settings, "DRAWING_LINK_ZONES_BY_CELLS", False)
        zones = DL.forbidden_regions(layout(FAKE_TABLE))
        assert zones == [[0.1, 0.1, 0.7, 0.5]]
        assert not DL.linkable(DIMENSION, zones)


class TestByCells:
    def test_dimension_over_fake_grid_is_linkable(self, by_cells):
        assert DL.linkable(DIMENSION, DL.forbidden_regions(layout(FAKE_TABLE)))

    def test_value_in_real_table_cell_stays_excluded(self, by_cells):
        assert not DL.linkable(CELL_VALUE, DL.forbidden_regions(layout(REAL_TABLE)))

    def test_region_without_cells_is_excluded_by_its_box(self, by_cells):
        side = region("side_column", [0.0, 0.1, 0.05, 0.9])
        assert not DL.linkable(size("12", [0.01, 0.4, 0.04, 0.45]), DL.forbidden_regions(layout(side)))

    def test_tall_title_block_is_replaced_by_gost_stamp(self, by_cells, monkeypatch):
        # Штамп на нижнюю половину листа: сетка захватила и вид над ним.
        stamp = region("title_block", [0.06, 0.5, 0.96, 0.96], cells=[[0.06, 0.5, 0.96, 0.96]])
        monkeypatch.setattr(drawing_vision, "stamp_bbox", lambda lay: [0.5, 0.85, 0.96, 0.96])
        zones = DL.forbidden_regions(layout(stamp))
        assert zones == [[0.5, 0.85, 0.96, 0.96]]
        assert DL.linkable(size("18*", [0.5, 0.6, 0.53, 0.62]), zones)
        assert not DL.linkable(size("3,74", [0.8, 0.9, 0.83, 0.92]), zones)

    def test_tall_title_block_without_frame_sets_no_zone(self, by_cells, monkeypatch):
        stamp = region("title_block", [0.06, 0.5, 0.96, 0.96])
        monkeypatch.setattr(drawing_vision, "stamp_bbox", lambda lay: None)
        assert DL.forbidden_regions(layout(stamp)) == []

    def test_normal_title_block_keeps_its_cells(self, by_cells):
        stamp = region("title_block", [0.5, 0.8, 0.96, 0.96], cells=[[0.5, 0.8, 0.7, 0.88]])
        assert DL.forbidden_regions(layout(stamp)) == [[0.5, 0.8, 0.7, 0.88]]

    def test_row_under_table_grid_is_excluded_too(self, by_cells):
        # Нижняя линия таблицы ушла в рамку: строки «-04» в сетке нет.
        below = size("1322", [0.77, 0.66, 0.81, 0.69])
        assert not DL.linkable(below, DL.forbidden_regions(layout(REAL_TABLE)))
