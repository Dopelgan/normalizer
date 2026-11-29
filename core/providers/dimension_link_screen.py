"""
Отсев сомнительных связей модели правилами (`DRAWING_DIMENSION_LINKS_STRICT`).

Зачем. Связь «величина → элемент» на сканах ставит модель, и около трети её
связей неверны: рамка цели шире или уже своего участка, стоит на соседнем
размере, на пустом месте или на самой надписи. Вторая проверка вопросом
«да/нет» (`DRAWING_DIMENSION_LINKS_VERIFY`) поднимает точность, но теряет
половину верных связей. Здесь связи одного листа проверяются друг другом и
растром, без новых вызовов модели.

Правила по виду величины.

1. **Линейный размер — согласие масштаба.** Чертёж выполнен в масштабе:
   у верных связей отношение «длина цели в пикселях / число на надписи» одно
   и то же. Связь остаётся, только если её отношение совпадает (±8 %) ещё
   хотя бы с двумя другими величинами листа. Второй масштаб (выносной вид)
   принимается так же, но не ближе 1,25 раза к уже принятому: соседние
   масштабы ЕСКД отличаются сильнее, а близкая группа — это связи с одной и
   той же ошибкой (цепочка размеров от общей базы, взятая «до конца линии»).
   На листе без трёх согласных размеров линейная связь не ставится.
2. **Диаметр** — в масштабе листа либо цель не пуста и не стоит на своей
   надписи (перекрытие с надписью меньше 20 % рамки цели).
3. **Радиус, угол, фаска** — цель не пуста (доля тёмного в рамке от 2 %).
4. **Позиция, шероховатость, резьба, допуск, текст** — связь не ставится:
   на эталоне правилами они не отделяются (позиции — 12 верных на 10
   неверных), для них нужна проверка моделью.

Замер на 22 эталонных листах (три независимых прогона прода, 573 связи
оценены глазами): точность 0,70 → 0,93 при полноте 0,43 → 0,33; на половинах
листов — 0,92 и 0,95.

Модуль работает на PIL — новых зависимостей нет.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

KIND_LINEAR = "linear"
KIND_DIAMETER = "diameter"
KIND_RADIUS = "radius"
KIND_ANGLE = "angle"
KIND_CHAMFER = "chamfer"
KIND_UNCHECKED = "unchecked"

_SCALE_TOL = 1.08        # отношения «пиксели / число» ближе этого — один масштаб
_SCALE_MIN = 3           # столько разных величин держат масштаб
_SCALE_APART = 1.25      # второй масштаб листа не ближе этого к принятому
_AXIS_SLOPE = 3.0        # размерная линия вдоль оси: наклон не больше 1:3
_INK_LEVEL = 150         # темнее — линия
_INK_MIN = 0.02          # доля тёмного в рамке цели, меньше — пустое место
_ON_LABEL = 0.2          # доля рамки цели на собственной надписи

_DIAMETER_SIGNS = ("⌀", "Ø", "ø", "∅")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_COUNT = re.compile(r"^\d+\s*отв\.?\s*", re.IGNORECASE)
_CHAMFER = re.compile(r"x\s*45")
_THREAD = re.compile(r"^[MМ]\s*\d")
_RADIUS = re.compile(r"^S?R\s*\d", re.IGNORECASE)
_ROUGHNESS = re.compile(r"^R[az]\b|√", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-zА-Яа-яЁё]{2,}")
_UNCHECKED_CATEGORIES = ("position", "roughness", "thread", "tolerance")


def enabled() -> bool:
    """Отсев включён флагом `DRAWING_DIMENSION_LINKS_STRICT` (по умолчанию нет)."""
    try:
        from core.config import settings
    except Exception:  # noqa: BLE001 — без настроек отсева нет
        return False
    return bool(getattr(settings, "DRAWING_DIMENSION_LINKS_STRICT", False))


def kind_of(item: Dict[str, Any]) -> str:
    """Вид величины по категории и записи; `unchecked` — правил для неё нет."""
    if str(item.get("category") or "") in _UNCHECKED_CATEGORIES:
        return KIND_UNCHECKED
    text = str(item.get("value") or "").strip()
    plain = text.lower().replace("х", "x").replace("×", "x")
    if not text or _ROUGHNESS.search(text):
        return KIND_UNCHECKED
    if _CHAMFER.search(plain):
        return KIND_CHAMFER
    if any(sign in text for sign in _DIAMETER_SIGNS):
        return KIND_DIAMETER
    body = _COUNT.sub("", text)
    if _THREAD.match(body):
        return KIND_UNCHECKED
    if _RADIUS.match(body):
        return KIND_RADIUS
    if "°" in text:
        return KIND_ANGLE
    if _WORD.search(text) or not _NUMBER.search(text):
        return KIND_UNCHECKED
    return KIND_LINEAR


def nominal(value: Any) -> Optional[float]:
    """
    Число, которое измеряет размер: у «3x318=954» — итог 954, у «2 отв. ⌀19» — 19,
    у «89+3*» — 89. Запись не с числа («L±10», «(X+12)») — None: длины в ней нет.
    """
    text = str(value or "").strip().replace("х", "x").replace("×", "x")
    if "=" in text:
        found = _NUMBER.search(text.rsplit("=", 1)[1])
    else:
        text = _COUNT.sub("", text)
        for sign in _DIAMETER_SIGNS:
            if sign in text:
                text = text.split(sign, 1)[1]
                break
        found = _NUMBER.match(text.strip())
    if not found:
        return None
    number = float(found.group().replace(",", "."))
    return number if number > 0 else None


def span_px(link: Dict[str, Any], size: Tuple[int, int]) -> float:
    """Длина цели вдоль размерной линии, пиксели: ось — по двум последним точкам линии."""
    width, height = size
    box = link["target_bbox"]
    wide, tall = (box[2] - box[0]) * width, (box[3] - box[1]) * height
    points = link.get("leader") or []
    if len(points) >= 2:
        dx = abs(points[-1][0] - points[-2][0]) * width
        dy = abs(points[-1][1] - points[-2][1]) * height
        if dx > 0 and dx >= _AXIS_SLOPE * dy:
            return wide
        if dy > 0 and dy >= _AXIS_SLOPE * dx:
            return tall
    return max(wide, tall)


def scale_centres(ratios: Sequence[float]) -> List[float]:
    """
    Масштабы листа — логарифмы отношений, вокруг которых сошлись хотя бы
    `_SCALE_MIN` величин. Сначала самая большая группа, затем следующие; группа
    ближе `_SCALE_APART` к уже принятой отбрасывается целиком.
    """
    tol = math.log(_SCALE_TOL)
    rest = sorted(math.log(r) for r in ratios if r > 0)
    centres: List[float] = []
    while rest:
        best = max(rest, key=lambda c: sum(1 for x in rest if abs(x - c) <= tol))
        members = [x for x in rest if abs(x - best) <= tol]
        if len(members) < _SCALE_MIN:
            break
        centre = members[len(members) // 2]
        if all(abs(centre - seen) >= math.log(_SCALE_APART) for seen in centres):
            centres.append(centre)
        rest = [x for x in rest if abs(x - best) > tol]
    return centres


def _ink(grey, box: Sequence[float]) -> float:
    """Доля тёмных точек листа в рамке (доли листа)."""
    width, height = grey.size
    area = (int(max(0, box[0] * width)), int(max(0, box[1] * height)),
            int(min(width, box[2] * width + 1)), int(min(height, box[3] * height + 1)))
    if area[2] <= area[0] or area[3] <= area[1]:
        return 0.0
    histogram = grey.crop(area).histogram()
    total = sum(histogram)
    return sum(histogram[:_INK_LEVEL]) / total if total else 0.0


def _on_label(target: Sequence[float], label: Optional[Sequence[float]]) -> float:
    if label is None:
        return 0.0
    wide = max(0.0, min(target[2], label[2]) - max(target[0], label[0]))
    tall = max(0.0, min(target[3], label[3]) - max(target[1], label[1]))
    area = (target[2] - target[0]) * (target[3] - target[1])
    return wide * tall / area if area > 0 else 0.0


def screen(fields: List[Dict[str, Any]], image) -> Dict[str, int]:
    """
    Снимает с полей листа связи модели, не прошедшие правила, и возвращает
    счёт снятых по причинам. Векторные и растровые связи не трогаются.
    """
    from core.providers import dimension_links

    size = tuple(image.size)
    rows: List[Tuple[int, Dict[str, Any], str]] = []
    ratios: Dict[int, float] = {}
    for n, item in enumerate(fields):
        link = item.get("link")
        if not isinstance(link, dict) or link.get("method") != dimension_links.METHOD_VLM:
            continue
        box = link.get("target_bbox")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        kind = kind_of(item)
        rows.append((n, link, kind))
        number = nominal(item.get("value")) if kind in (KIND_LINEAR, KIND_DIAMETER) else None
        span = span_px(link, size) if number else 0.0
        if number and span > 0:
            ratios[n] = span / number
    centres = scale_centres(list(ratios.values()))
    tol = math.log(_SCALE_TOL)
    grey = None
    dropped: Dict[str, int] = {}
    for n, link, kind in rows:
        in_scale = n in ratios and any(abs(math.log(ratios[n]) - centre) <= tol for centre in centres)
        reason: Optional[str] = None
        if kind == KIND_UNCHECKED:
            reason = "kind_unchecked"
        elif kind == KIND_LINEAR:
            if not in_scale:
                reason = "off_scale" if centres else "no_scale"
        elif not (kind == KIND_DIAMETER and in_scale):
            if grey is None:
                grey = image.convert("L")
            if _ink(grey, link["target_bbox"]) < _INK_MIN:
                reason = "empty_target"
            elif (kind == KIND_DIAMETER
                  and _on_label(link["target_bbox"], dimension_links._field_box(fields[n])) >= _ON_LABEL):
                reason = "target_on_label"
        if reason is not None:
            fields[n].pop("link", None)
            dropped[reason] = dropped.get(reason, 0) + 1
    return dropped
