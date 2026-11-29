"""
Области надписей на листе чертежа для прохода по вырезкам (DRAWING_REGION_CROPS).

Готовый детектор строк текста PP-OCR (DB, ONNX, Apache-2.0) находит строки на
листе; соседние строки склеиваются в области, и модель потом читает каждую
вырезку отдельно (core/providers/qwen_client.py `read_regions`). Лист
режется на плитки с перекрытием: при сжатии всего листа мелкий шрифт выносок
пропадает.

Замер на 22 эталонных листах (ветка feat/drawing-synth-20261126,
tools/ocr_bench): проход по областям поднимает полноту по содержимому с 0,83
до 0,92 при контроле «второй обычный проход» 0,85.

onnxruntime и opencv импортируются лениво: без флага модуль ничего не
загружает. Нет модели, библиотек или детектор упал — пустой список и ошибка в
логе: проход пропускается, разбор листа идёт как без флага.
"""
from __future__ import annotations

import logging
import statistics
import threading
from typing import List, Optional, Sequence

from core.config import settings

logger = logging.getLogger(__name__)

TILE = 1600
OVERLAP = 160
# Порог карты вероятности и средней уверенности строки, расширение рамки —
# значения PP-OCR по умолчанию (DBPostProcess).
THRESH = 0.3
BOX_THRESH = 0.5
UNCLIP = 1.6

_lock = threading.Lock()
_session = None
_failed = False


def _load():
    """Сессия ONNX одна на процесс; неудачная загрузка не повторяется."""
    global _session, _failed
    with _lock:
        if _session is not None or _failed:
            return _session
        try:
            import onnxruntime as ort
            _session = ort.InferenceSession(
                settings.DRAWING_REGION_DET_MODEL, providers=["CPUExecutionProvider"],
            )
        except Exception as exc:  # noqa: BLE001 — без детектора проход просто пропускается
            _failed = True
            logger.error("Детектор строк не загружен (%s): проход по областям пропускается", exc)
        return _session


def detect_lines(image) -> List[List[float]]:
    """Рамки строк текста листа в пикселях [x1, y1, x2, y2]."""
    session = _load()
    if session is None:
        return []
    try:
        import cv2
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        logger.error("Нет opencv/numpy для детектора строк: %s", exc)
        return []
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    boxes: List[List[float]] = []
    step = TILE - OVERLAP
    for y0 in range(0, max(1, height - OVERLAP), step):
        for x0 in range(0, max(1, width - OVERLAP), step):
            part = rgb[y0:y0 + TILE, x0:x0 + TILE]
            for box in _detect_tile(session, part, cv2, np):
                boxes.append([box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0])
    return boxes


def _detect_tile(session, part, cv2, np) -> List[List[float]]:
    h, w = part.shape[:2]
    rh, rw = max(32, int(round(h / 32) * 32)), max(32, int(round(w / 32) * 32))
    img = cv2.resize(part, (rw, rh)) if (rh, rw) != (h, w) else part
    blob = ((img.astype("float32") / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
    pred = session.run(None, {session.get_inputs()[0].name: blob})[0][0, 0]
    bitmap = cv2.dilate((pred > THRESH).astype("uint8"), np.ones((2, 2), "uint8"))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bitmap, connectivity=4)
    sums = np.bincount(labels.ravel(), weights=pred.ravel(), minlength=count)
    sx, sy = w / rw, h / rh
    out: List[List[float]] = []
    for k in range(1, count):
        x, y, bw, bh, area = stats[k]
        if min(bw, bh) < 3:
            continue
        if sums[k] / area < BOX_THRESH:
            continue
        # Расширение рамки как в DB: на площадь × UNCLIP / периметр.
        grow = bw * bh * UNCLIP / (2 * (bw + bh))
        out.append([
            max(0.0, (x - grow) * sx), max(0.0, (y - grow) * sy),
            min(w, (x + bw + grow) * sx), min(h, (y + bh + grow) * sy),
        ])
    return out


def group(boxes: Sequence[Sequence[float]], max_side: float) -> List[List[float]]:
    """
    Жадная склейка строк в области: строки с зазором меньше медианной высоты
    строки объединяются, пока сторона области не больше `max_side`.
    """
    if not boxes:
        return []
    gap = statistics.median(b[3] - b[1] for b in boxes)
    regions = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        regions.sort(key=lambda b: (b[1], b[0]))
        merged: List[List[float]] = []
        for box in regions:
            for region in merged:
                near = (box[0] <= region[2] + gap and region[0] <= box[2] + gap
                        and box[1] <= region[3] + gap and region[1] <= box[3] + gap)
                union = [min(region[0], box[0]), min(region[1], box[1]),
                         max(region[2], box[2]), max(region[3], box[3])]
                if near and union[2] - union[0] <= max_side and union[3] - union[1] <= max_side:
                    region[:] = union
                    changed = True
                    break
            else:
                merged.append(list(box))
        regions = merged
    return regions


def regions(image, limit: Optional[int] = None) -> List[List[float]]:
    """
    Области надписей листа: [x1, y1, x2, y2, vertical] в долях стороны,
    сверху вниз. `vertical` — большинство строк области стоит вертикально
    (размер вдоль вертикальной размерной линии): вырезку надо повернуть.
    Больше `limit` областей не отдаётся: отбрасываются самые крупные — это
    сплошные блоки текста (примечания, таблицы), которые читает и проход
    по всему листу, а мелкие выноски и позиции, ради которых проход нужен,
    остаются.
    """
    try:
        lines = detect_lines(image)
        width, height = image.size
        found = group(lines, settings.DRAWING_REGION_MAX_SIDE)
    except Exception as exc:  # noqa: BLE001 — сбой детектора не должен ронять разбор
        logger.error("Детектор строк упал: %s", exc)
        return []
    limit = settings.DRAWING_REGION_CROPS_MAX if limit is None else limit
    if limit and len(found) > limit:
        found = sorted(found, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))[:limit]
        found.sort(key=lambda b: (b[1], b[0]))
    margin = settings.DRAWING_REGION_MARGIN
    return [
        [round(max(0.0, (b[0] - margin) / width), 5), round(max(0.0, (b[1] - margin) / height), 5),
         round(min(1.0, (b[2] + margin) / width), 5), round(min(1.0, (b[3] + margin) / height), 5),
         _vertical(b, lines)]
        for b in found
    ]


def _vertical(region: Sequence[float], lines: Sequence[Sequence[float]]) -> bool:
    inside = [
        line for line in lines
        if region[0] <= (line[0] + line[2]) / 2 <= region[2]
        and region[1] <= (line[1] + line[3]) / 2 <= region[3]
    ]
    upright = sum(1 for line in inside if line[3] - line[1] > 1.5 * (line[2] - line[0]))
    return bool(inside) and upright * 2 > len(inside)
