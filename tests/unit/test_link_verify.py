"""
Связь размера с подтверждением второй проверкой (DRAWING_DIMENSION_LINKS_VERIFY).

Модель предлагает связи (по всему листу и по частям), затем каждая цель
проверяется вопросом «да/нет» на вырезке; ставится первая подтверждённая.
"""

import pytest

from core.config import settings
from core.providers import dimension_links as dl

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

SIZE = (2000, 1400)
HOLE = {"category": "size", "value": "⌀20", "bbox": [0.20, 0.15, 0.225, 0.165]}
GOOD = [150, 190, 180, 220]      # отверстие, тысячные листа


def answer(box):
    return {"links": [{"id": 1, "target": "диаметр отверстия", "target_bbox": box,
                       "leader": [[200, 165], [178, 192]]}]}


@pytest.fixture
def verify_on(monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_VERIFY", 1)
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_CROPS_GRID", 0)


def run(ask, verify):
    fields = [dict(HOLE)]
    stats = dl.apply(fields, image=Image.new("RGB", SIZE, "white"), ask=ask, verify=verify)
    return fields[0], stats


def test_confirmed_link_is_set(verify_on):
    seen = []

    def verify(image, prompt):
        seen.append((image.size, prompt))
        return True

    field, stats = run(lambda *a: answer(GOOD), verify)
    assert field["link"]["confidence"] == dl.VLM_CONFIDENCE_VERIFIED
    assert field["link"]["target_bbox"] == pytest.approx([0.15, 0.19, 0.18, 0.22], abs=1e-3)
    assert "⌀20" in seen[0][1] and stats["linked_vlm"] == 1


def test_rejected_link_is_not_set(verify_on):
    field, stats = run(lambda *a: answer(GOOD), lambda image, prompt: False)
    assert "link" not in field
    assert stats["dropped"]["verify_no"] == 1


def test_failed_verification_is_no_link(verify_on):
    def boom(image, prompt):
        raise RuntimeError("timeout")

    field, stats = run(lambda *a: answer(GOOD), boom)
    assert "link" not in field and stats["dropped"]["verify_failed"] == 1


def test_crop_proposal_is_used_when_the_sheet_gives_none(monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_VERIFY", 2)
    tiles = dl._crop_tiles(2)
    tile = tiles[0]

    def to_crop(box):
        x1, y1, x2, y2 = (v / 1000 for v in box)
        w, h = tile[2] - tile[0], tile[3] - tile[1]
        return [round((x1 - tile[0]) / w * 1000), round((y1 - tile[1]) / h * 1000),
                round((x2 - tile[0]) / w * 1000), round((y2 - tile[1]) / h * 1000)]

    def ask(image, prompt, count):
        # По всему листу модель связи не дала, по вырезке 2×2 — дала.
        if image.size == SIZE:
            return {"links": []}
        return {"links": [{"id": 1, "target": "диаметр отверстия", "target_bbox": to_crop(GOOD)}]}

    field, stats = run(ask, lambda image, prompt: True)
    assert field["link"]["target_bbox"] == pytest.approx([0.15, 0.19, 0.18, 0.22], abs=2e-3)
    assert stats["vlm_calls"] == 3  # лист, одна часть с величиной, одна проверка


def test_flag_off_keeps_the_old_path(monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_VERIFY", 0)
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_CROPS_GRID", 0)
    called = []
    field, _ = run(lambda *a: answer(GOOD), lambda image, prompt: called.append(1))
    assert called == [] and field.get("link", {}).get("confidence") != dl.VLM_CONFIDENCE_VERIFIED


def test_verify_image_marks_label_and_target():
    image = Image.new("RGB", SIZE, "white")
    crop = dl.verify_image(image, HOLE["bbox"], [0.15, 0.19, 0.18, 0.22])
    colours = {crop.getpixel((x, y)) for x in range(crop.width) for y in range(crop.height)}
    assert any(b > 200 and r < 60 for r, g, b in colours)   # синяя рамка надписи
    assert any(r > 200 and b < 60 for r, g, b in colours)   # красная рамка цели
