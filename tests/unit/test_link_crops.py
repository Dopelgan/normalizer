"""
Связь размеров по частям листа (DRAWING_DIMENSION_LINKS_CROPS_GRID).

Модель видит вырезку части листа в полном разрешении и отвечает в долях
вырезки; ответ переводится в доли листа и проверяется теми же правилами,
что ответ по всему листу.
"""

import pytest

from core.config import settings
from core.providers import dimension_links as dl

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

SIZE = (2000, 1400)
# ⌀20 в левой верхней четверти, 505±10 — в правой нижней.
HOLE = {"category": "size", "value": "⌀20", "bbox": [0.20, 0.15, 0.225, 0.165]}
LENGTH = {"category": "size", "value": "505±10", "bbox": [0.70, 0.80, 0.74, 0.815]}


def to_crop(tile, x, y):
    """Точка листа -> тысячные вырезки `tile`."""
    return [round((x - tile[0]) / (tile[2] - tile[0]) * 1000),
            round((y - tile[1]) / (tile[3] - tile[1]) * 1000)]


class Model:
    """Отвечает на каждую вырезку верной связью для отмеченной величины 1."""

    def __init__(self, tiles):
        self.tiles = tiles
        self.calls = []

    def __call__(self, image, prompt, count):
        self.calls.append((image.size, prompt, count))
        tile = self.tiles[len(self.calls) - 1]
        if "⌀20" in prompt:
            # Отверстие ниже-левее надписи, выноска от надписи к нему.
            box = to_crop(tile, 0.15, 0.19) + to_crop(tile, 0.18, 0.22)
            leader = [to_crop(tile, 0.20, 0.165), to_crop(tile, 0.178, 0.192)]
            return {"links": [{"id": 1, "target": "диаметр отверстия", "target_bbox": box,
                               "leader": leader}]}
        return {"links": []}


@pytest.fixture
def grid2(monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_CROPS_GRID", 2)


def test_each_quarter_with_values_is_asked_once(grid2):
    tiles = dl._crop_tiles(2)
    fields = [dict(HOLE), dict(LENGTH)]
    model = Model([tiles[0], tiles[3]])
    stats = dl.apply(fields, image=Image.new("RGB", SIZE, "white"), ask=model)
    assert stats["vlm_crops"] == 2
    # Вырезка — четверть листа с перекрытием, в полном разрешении.
    assert model.calls[0][0] == (1150, 805)
    assert "⌀20" in model.calls[0][1] and "505" not in model.calls[0][1]


def test_answer_in_crop_thousandths_lands_on_the_sheet(grid2):
    tiles = dl._crop_tiles(2)
    fields = [dict(HOLE), dict(LENGTH)]
    stats = dl.apply(fields, image=Image.new("RGB", SIZE, "white"), ask=Model([tiles[0], tiles[3]]))
    assert stats["linked_vlm"] == 1
    link = fields[0]["link"]
    assert link["method"] == "vlm"
    assert link["target_bbox"] == pytest.approx([0.15, 0.19, 0.18, 0.22], abs=0.002)
    assert link["leader"][0] == pytest.approx([0.20, 0.165], abs=0.002)
    assert "link" not in fields[1]


def test_flag_off_asks_the_whole_sheet(monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_CROPS_GRID", 0)
    seen = []

    def ask(image, prompt, count):
        seen.append(image.size)
        return {"links": []}

    dl.apply([dict(HOLE), dict(LENGTH)], image=Image.new("RGB", SIZE, "white"), ask=ask)
    assert seen == [SIZE]


def test_label_wider_than_any_part_is_not_asked(grid2):
    wide = {"category": "size", "value": "1200", "bbox": [0.05, 0.5, 0.95, 0.52]}
    stats = dl.apply([wide], image=Image.new("RGB", SIZE, "white"), ask=lambda *a: {"links": []})
    assert stats["dropped"] == {"no_tile": 1}
    assert stats.get("vlm_crops") == 0


def test_flat_leader_list_is_mapped_too():
    tile = [0.5, 0.5, 1.0, 1.0]
    data = dl._answer_to_sheet({"links": [{"id": 1, "leader": [0, 0, 1000, 1000],
                                           "target_bbox": [0, 0, 500, 500]}]}, tile)
    row = data["links"][0]
    assert row["leader"] == [[0.5, 0.5], [1.0, 1.0]]
    assert row["target_bbox"] == [0.5, 0.5, 0.75, 0.75]
