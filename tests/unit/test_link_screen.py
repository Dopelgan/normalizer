"""
Отсев связей модели правилами (DRAWING_DIMENSION_LINKS_STRICT).

Линейный размер остаётся при согласии масштаба с другими величинами листа;
диаметр, радиус, угол и фаска — при непустой цели не на своей надписи;
позиции, шероховатость и резьба не связываются.
"""

import math

import pytest

from core.config import settings
from core.providers import dimension_link_screen as screen
from core.providers import dimension_links as dl

pytest.importorskip("PIL")

from PIL import Image, ImageDraw  # noqa: E402

SIZE = (2000, 1400)


def sheet(*inked):
    """Белый лист с закрашенными рамками (доли листа)."""
    image = Image.new("RGB", SIZE, "white")
    draw = ImageDraw.Draw(image)
    for box in inked:
        draw.rectangle([box[0] * SIZE[0], box[1] * SIZE[1], box[2] * SIZE[0], box[3] * SIZE[1]], fill="black")
    return image


def linear(value, row, length_px, category="size"):
    """Размер с надписью в строке `row` и целью — горизонтальным отрезком длиной `length_px`."""
    y = 0.1 + 0.1 * row
    x2 = 0.1 + length_px / SIZE[0]
    return {"category": category, "value": value, "bbox": [0.1, y - 0.02, 0.12, y - 0.005],
            "link": dl._link("длина участка", [0.1, y, x2, y + 0.002], [[0.1, y], [x2, y]], dl.METHOD_VLM, 0.6)}


def with_link(category, value, target, label=(0.5, 0.5, 0.52, 0.515), method=dl.METHOD_VLM):
    return {"category": category, "value": value, "bbox": list(label),
            "link": dl._link("элемент", target, [], method, 0.45)}


@pytest.mark.parametrize("category, value, kind", [
    ("size", "245", screen.KIND_LINEAR),
    ("size", "3x318=954", screen.KIND_LINEAR),
    ("size", "89+3*", screen.KIND_LINEAR),
    ("size", "⌀24,5+0,20+0,05", screen.KIND_DIAMETER),
    ("size", "2 отв. ⌀19", screen.KIND_DIAMETER),
    ("radius", "R5", screen.KIND_RADIUS),
    ("size", "30°±2°", screen.KIND_ANGLE),
    ("size", "0,5×45°", screen.KIND_CHAMFER),
    ("size", "3х45°", screen.KIND_CHAMFER),
    ("thread", "M18x1,5-7H", screen.KIND_UNCHECKED),
    ("size", "М20х1,5", screen.KIND_UNCHECKED),
    ("position", "12", screen.KIND_UNCHECKED),
    ("roughness", "Ra 3,2", screen.KIND_UNCHECKED),
    ("size", "12 пазов", screen.KIND_UNCHECKED),
])
def test_kind_of(category, value, kind):
    assert screen.kind_of({"category": category, "value": value}) == kind


@pytest.mark.parametrize("value, number", [
    ("245", 245.0), ("337,5", 337.5), ("3x318=954", 954.0), ("5х340=1700", 1700.0),
    ("2 отв. ⌀19", 19.0), ("⌀24,5+0,20+0,05", 24.5), ("18*", 18.0), ("15±5*", 15.0),
    ("L±10", None), ("(X+12)*", None), ("", None),
])
def test_nominal(value, number):
    assert screen.nominal(value) == number


def test_span_follows_the_dimension_line():
    box = dl._link("высота", [0.1, 0.1, 0.2, 0.4], [[0.15, 0.1], [0.15, 0.4]], dl.METHOD_VLM, 0.6)
    assert screen.span_px(box, SIZE) == pytest.approx(0.3 * SIZE[1])
    bare = dl._link("высота", [0.1, 0.1, 0.2, 0.4], [], dl.METHOD_VLM, 0.45)
    assert screen.span_px(bare, SIZE) == pytest.approx(0.3 * SIZE[1])
    across = dl._link("длина", [0.1, 0.1, 0.2, 0.4], [[0.1, 0.2], [0.2, 0.2]], dl.METHOD_VLM, 0.6)
    assert screen.span_px(across, SIZE) == pytest.approx(0.1 * SIZE[0])


def test_scale_needs_three_agreeing_values():
    assert screen.scale_centres([0.76, 0.75]) == []
    centres = screen.scale_centres([0.76, 0.75, 0.77, 1.9])
    assert [round(math.exp(c), 2) for c in centres] == [0.76]


def test_second_scale_must_be_far_from_the_first():
    main = [0.75, 0.76, 0.76, 0.77]
    # Выносной вид 2:1 — свой масштаб; группа «чуть длиннее» — одна и та же ошибка.
    assert len(screen.scale_centres(main + [1.50, 1.52, 1.55])) == 2
    assert len(screen.scale_centres(main + [0.86, 0.88, 0.89])) == 1


def test_linear_off_scale_is_dropped():
    fields = [linear("100", 0, 100), linear("200", 1, 200), linear("300", 2, 300), linear("500", 3, 100)]
    dropped = screen.screen(fields, sheet())
    assert dropped == {"off_scale": 1}
    assert [("link" in item) for item in fields] == [True, True, True, False]


def test_linear_without_sheet_scale_is_dropped():
    fields = [linear("100", 0, 100), linear("200", 1, 200)]
    assert screen.screen(fields, sheet()) == {"no_scale": 2}
    assert all("link" not in item for item in fields)


def test_chain_overshoot_group_is_not_a_scale():
    good = [linear(str(v), n, v) for n, v in enumerate((100, 200, 300, 400))]
    long = [linear(str(v), n + 4, round(v * 1.15)) for n, v in enumerate((500, 600, 700))]
    dropped = screen.screen(good + long, sheet())
    assert dropped == {"off_scale": 3}
    assert all("link" in item for item in good)


def test_radius_needs_ink_in_target():
    hole = (0.3, 0.3, 0.35, 0.35)
    fields = [with_link("radius", "R5", hole), with_link("radius", "R8", (0.7, 0.7, 0.75, 0.75))]
    assert screen.screen(fields, sheet(hole)) == {"empty_target": 1}
    assert "link" in fields[0] and "link" not in fields[1]


def test_diameter_on_its_own_label_is_dropped():
    label = (0.5, 0.5, 0.52, 0.515)
    on_label = (0.495, 0.495, 0.53, 0.53)
    hole = (0.3, 0.3, 0.35, 0.35)
    fields = [with_link("size", "⌀20", on_label, label), with_link("size", "⌀18", hole, label)]
    assert screen.screen(fields, sheet(on_label, hole)) == {"target_on_label": 1}
    assert "link" not in fields[0] and "link" in fields[1]


def test_diameter_in_sheet_scale_is_kept_without_ink():
    fields = [linear("100", 0, 100), linear("200", 1, 200), linear("300", 2, 300), linear("⌀50", 3, 50)]
    assert screen.screen(fields, sheet()) == {}


def test_position_roughness_thread_are_not_linked():
    hole = (0.3, 0.3, 0.35, 0.35)
    fields = [with_link("position", "12", hole), with_link("roughness", "Ra 3,2", hole),
              with_link("thread", "M18x1,5", hole)]
    assert screen.screen(fields, sheet(hole)) == {"kind_unchecked": 3}


def test_vector_link_is_untouched():
    fields = [with_link("position", "12", (0.3, 0.3, 0.35, 0.35), method=dl.METHOD_VECTOR)]
    assert screen.screen(fields, sheet()) == {}
    assert fields[0]["link"]["method"] == dl.METHOD_VECTOR


def _answer():
    rows = []
    for number, length in enumerate((50, 100, 150, 50), start=1):   # тысячные листа
        y = 100 * number
        rows.append({"id": number, "target": "длина участка", "target_bbox": [100, y, 100 + length, y + 2],
                     "leader": [[100, y], [100 + length, y]]})
    return {"links": rows}


def _fields():
    return [{"category": "size", "value": value, "bbox": [0.1, 0.1 * n - 0.02, 0.12, 0.1 * n - 0.005]}
            for n, value in enumerate(("100", "200", "300", "500"), start=1)]


def test_apply_drops_off_scale_link_under_flag(monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_VERIFY", 0)
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_CROPS_GRID", 0)
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_STRICT", True)
    fields = _fields()
    stats = dl.apply(fields, image=sheet(), ask=lambda *a: _answer())
    assert [("link" in item) for item in fields] == [True, True, True, False]
    assert stats["strict_dropped"] == {"off_scale": 1}
    assert stats["linked_vlm"] == 3 and stats["linked"] == 3 and stats["vlm_unlinked"] == 1


def test_apply_keeps_all_links_without_flag(monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_VERIFY", 0)
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_CROPS_GRID", 0)
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_STRICT", False)
    fields = _fields()
    stats = dl.apply(fields, image=sheet(), ask=lambda *a: _answer())
    assert all("link" in item for item in fields)
    assert "strict_dropped" not in stats and stats["linked_vlm"] == 4


# --- возврат связи проверкой модели (DRAWING_DIMENSION_LINKS_STRICT_RESCUE) ---

def answers(yes=True, value="100"):
    """Пара вызовов модели: прямой «да/нет» и чтение надписи у цели; `seen` — заданные вопросы."""
    seen = []

    def verify(image, prompt):
        seen.append(("verify", prompt))
        return yes

    def read(image, prompt):
        seen.append(("read", prompt))
        return None if value is None else '{"value": "%s"}' % value

    return verify, read, seen


def test_same_value_compares_what_the_model_read():
    assert screen.same_value("337.5", "337,5") and screen.same_value("954", "3x318=954")
    assert screen.same_value("⌀19", "2 отв. ⌀19") and screen.same_value("18", "18*")
    assert not screen.same_value("10", "100") and not screen.same_value(None, "5")
    assert screen.read_value('{"value": null}') is None
    assert screen.read_value('```json\n{"value": "12,5"}\n```') == "12,5"


def test_rescue_returns_linear_link_on_sheet_without_scale():
    fields = [linear("100", 0, 100), linear("200", 1, 200)]
    verify, read, seen = answers(value="100")
    dropped = screen.screen(fields, sheet(), screen.confirmer(sheet(), verify, read), screen.RESCUE_LINEAR)
    assert dropped == {"rescued": 1, "no_scale": 1}
    assert fields[0]["link"]["confidence"] == screen.RESCUED_CONFIDENCE and "link" not in fields[1]
    # Обратный вопрос величину не называет: согласиться по подсказке нельзя.
    assert [kind for kind, _ in seen] == ["verify", "read", "verify", "read"]
    assert "«100»" in seen[0][1] and "100" not in seen[1][1]


def test_rescue_needs_both_answers():
    for yes, value in ((False, "100"), (True, "250"), (True, None)):
        fields = [linear("100", 0, 100)]
        verify, read, seen = answers(yes, value)
        dropped = screen.screen(fields, sheet(), screen.confirmer(sheet(), verify, read), screen.RESCUE_LINEAR)
        assert dropped == {"no_scale": 1} and "link" not in fields[0]
        assert len(seen) == (1 if not yes else 2)


def test_rescue_skips_link_off_the_found_scale():
    fields = [linear("100", 0, 100), linear("200", 1, 200), linear("300", 2, 300), linear("500", 3, 100)]
    verify, read, seen = answers(value="500")
    dropped = screen.screen(fields, sheet(), screen.confirmer(sheet(), verify, read), screen.RESCUE_POSITION)
    assert dropped == {"off_scale": 1} and seen == []


def test_rescue_of_position_needs_level_two_and_ink():
    part = (0.3, 0.3, 0.35, 0.35)
    for level, target, kept in ((screen.RESCUE_LINEAR, part, False), (screen.RESCUE_POSITION, part, True),
                                (screen.RESCUE_POSITION, (0.7, 0.7, 0.75, 0.75), False)):
        fields = [with_link("position", "12", target)]
        verify, read, seen = answers(value="12")
        image = sheet(part)
        dropped = screen.screen(fields, image, screen.confirmer(image, verify, read), level)
        assert ("link" in fields[0]) == kept
        assert dropped == ({"rescued": 1} if kept else {"kind_unchecked": 1})
        assert bool(seen) == kept and (not kept or "позиции «12»" in seen[0][1])


def test_rescue_stops_at_call_budget_and_survives_failure():
    fields = [linear("100", 0, 100), linear("200", 1, 200)]
    verify, read, seen = answers(value="100")
    screen.screen(fields, sheet(), screen.confirmer(sheet(), verify, read, budget=3), screen.RESCUE_LINEAR)
    assert len(seen) == 2 and "link" in fields[0] and "link" not in fields[1]

    def boom(image, prompt):
        raise RuntimeError("timeout")

    fields = [linear("100", 0, 100)]
    assert screen.screen(fields, sheet(), screen.confirmer(sheet(), boom, read), screen.RESCUE_LINEAR) == {"no_scale": 1}


def test_rescue_image_marks_target_and_label():
    label, target = (0.5, 0.5, 0.52, 0.515), (0.3, 0.3, 0.35, 0.35)
    both = screen.rescue_image(sheet(), label, target, True)
    only = screen.rescue_image(sheet(), label, target, False)

    def count(image, colour):
        return sum(1 for pixel in image.getdata() if pixel == colour)

    assert count(both, (0, 0, 230)) > 0 and count(only, (0, 0, 230)) == 0
    assert count(both, (230, 0, 0)) > 0 and count(only, (230, 0, 0)) > 0
    assert max(both.size) <= 1400


def test_apply_rescues_under_sub_flag(monkeypatch):
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_VERIFY", 0)
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_CROPS_GRID", 0)
    monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_STRICT", True)

    def run(level):
        monkeypatch.setattr(settings, "DRAWING_DIMENSION_LINKS_STRICT_RESCUE", level)
        fields = _fields()[:2]
        verify, read, _ = answers(value="100")
        two = {"links": _answer()["links"][:2]}
        return fields, dl.apply(fields, image=sheet(), ask=lambda *a: two, verify=verify, read=read)

    fields, stats = run(0)
    assert all("link" not in item for item in fields) and "strict_rescued" not in stats
    fields, stats = run(1)
    assert "link" in fields[0] and "link" not in fields[1]
    assert stats["strict_rescued"] == 1 and stats["strict_dropped"] == {"no_scale": 1}
    assert stats["linked_vlm"] == 1 and stats["linked"] == 1
