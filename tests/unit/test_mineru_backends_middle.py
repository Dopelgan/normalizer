"""Разбор middle_json обоих бэкендов MinerU (синтетический не-заказчика PDF)."""
import json
from pathlib import Path

import pytest

from core.providers.mineru_parser import MinerUParserProvider
from core.quality.service import _probe_from_blocks

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "mineru_middle"


def _parse(name):
    data = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    provider = MinerUParserProvider.__new__(MinerUParserProvider)
    return provider._blocks_from_middle_json(data, {})


def test_pipeline_golden():
    blocks, pages = _parse("synthetic_pipeline.json")
    assert pages == 1
    assert [b.type for b in blocks] == ["text", "text", "table", "text"]
    table = next(b for b in blocks if b.type == "table")
    assert table.table_data and table.table_data["rows"]
    assert all(b.confidence_known for b in blocks)
    assert all(0.0 < b.confidence <= 1.0 for b in blocks)
    probe = _probe_from_blocks(blocks)
    assert probe.blocks == len(blocks) and probe.confidence > 0


def test_vlm_same_structure_unknown_confidence():
    pipe, _ = _parse("synthetic_pipeline.json")
    vlm, _ = _parse("synthetic_vlm_engine.json")
    assert [b.type for b in vlm] == [b.type for b in pipe]
    assert "table" in [b.type for b in vlm]
    table = next(b for b in vlm if b.type == "table")
    assert table.table_data and table.table_data["rows"]
    assert vlm and not any(b.confidence_known for b in vlm)
    # Проба (в проде — только Tesseract) блок без оценки не выбрасывает и
    # формальной единицы не берёт: оценка по виду текста, не выше 0.9.
    probe = _probe_from_blocks(vlm)
    assert probe.blocks == len(vlm) and 0.0 < probe.confidence <= 0.9


def test_probe_mixed_keeps_known_scores():
    pipe, _ = _parse("synthetic_pipeline.json")
    vlm, _ = _parse("synthetic_vlm_engine.json")
    mixed = _probe_from_blocks(pipe + vlm)
    assert mixed.blocks == len(pipe) + len(vlm)


def _page(idx, text, merge_prev=False):
    return {"page_idx": idx, "page_size": [600, 800], "para_blocks": [{
        "type": "text", "bbox": [10, 10, 100, 40], "merge_prev": merge_prev,
        "lines": [{"spans": [{"type": "text", "content": text}]}]}]}


def test_merge_prev_does_not_duplicate_text():
    middle = {"pdf_info": [_page(0, "Начало фразы"), _page(1, "продолжение фразы", True)]}
    provider = MinerUParserProvider.__new__(MinerUParserProvider)
    blocks, pages = provider._blocks_from_middle_json(middle, {})
    texts = [b.text for b in blocks]
    assert pages == 2
    assert texts == ["Начало фразы", "продолжение фразы"]
    joined = " ".join(texts)
    assert joined.count("Начало фразы") == 1 and joined.count("продолжение фразы") == 1
