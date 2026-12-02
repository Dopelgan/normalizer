"""
Неизвестная уверенность блоков (VLM-бэкенд MinerU, `confidence_known=False`)
не работает как высокая оценка: ни в лестнице, ни в перечитывании плохих
страниц, ни в `confidence` фрагмента. Блоки с оценкой (pipeline) считаются
как прежде.
"""

from core.config import settings
from core.ladder.scoring import score_result
from core.models.contract import Content, Fragment, Position, Provenance
from core.models.parse_result import ParsedBlock, ParseResult
from core.normalizer import TextNormalizer
from core.providers.mineru_parser import MinerUParserProvider
from core.providers.table_from_lines import degrade
from core.providers.text_layer import OCR_LAYER, ReconcileStats, TextLine, _rebuild_text_block
from core.quality.service import _probe_from_blocks
from core.scan_text_rescan import (
    CONFIDENCE_UNKNOWN,
    UNKNOWN_CONFIDENCE_CAP,
    poor_pages,
    text_confidence,
)

CLEAN = (
    "Гайки поз. 6 затянуть до упора без применения инструмента. "
    "Неуказанные предельные отклонения размеров по ГОСТ 30893.1. "
    "Покрытие деталей выполнить после сборки узла. "
)
GARBLED = (
    "nad a 0000001006800006 oN godu upo vohP oN HM При НИ WD Mapxupobame "
    "wmyyepax Россиц AI xq Гайки поз, 6 затянуть 00 упора дез применения "
)
META = {"doc_id": "doc-vlm", "doc_type": "article"}


def _blocks(text, known, pages=2, confidence=1.0):
    return [
        ParsedBlock(type="text", text=text * 4, page=page, order=page,
                    confidence=confidence, confidence_known=known)
        for page in range(1, pages + 1)
    ]


def _result(blocks):
    return ParseResult(blocks=blocks, parser_name="mineru", page_count=2,
                       source_kind="scanned_pdf")


# ------------------------------------------------------------------ лестница
def test_garbled_vlm_parse_does_not_clear_threshold():
    score = score_result(_result(_blocks(GARBLED, known=False)))
    assert score.value < settings.LADDER_SCORE_THRESHOLD
    assert score.confidence < 0.5


def test_clean_vlm_parse_clears_threshold_below_perfect():
    score = score_result(_result(_blocks(CLEAN, known=False)))
    assert score.value >= settings.LADDER_SCORE_THRESHOLD
    assert score.confidence == UNKNOWN_CONFIDENCE_CAP


def test_known_confidence_scored_as_before():
    # Блоки с оценкой (pipeline): оценка — их собственная, текст не смотрится.
    score = score_result(_result(_blocks(GARBLED, known=True, confidence=0.97)))
    assert score.confidence == 0.97
    assert score.value == round(0.5 * 0.97 + 0.5 * score.completeness, 3)


# -------------------------------------------------- перечитывание страниц
def _fragment(text, confidence, warnings=()):
    return Fragment(
        fragment_id="f", type="text", content=Content(text=text),
        position=Position(page=3, bbox=[0.0, 0.0, 1.0, 1.0], order=1),
        confidence=confidence, completeness=1.0, warnings=list(warnings),
        provenance=Provenance(method="mineru_ocr", strategy_level=5, source="scanned_pdf"),
    )


# Каша, в которой путаницы алфавитов мало (страница не русская), а мусорных
# токенов много: признак путаницы её не ловит, ловит только оценка.
JUNK_EN = (
    "Section oN 0000001006800006 vohP xq WD the frame uN zz bolts HM pq nut "
    "washer qq kk 00000000123456 table rows jj ww "
)


def test_unknown_confidence_does_not_disable_poor_ocr_check():
    verdicts = poor_pages([_fragment(JUNK_EN, 1.0, [CONFIDENCE_UNKNOWN])])
    assert 3 in verdicts and "ocr_score" in verdicts[3].reasons


def test_known_confidence_rescan_unchanged():
    assert poor_pages([_fragment(JUNK_EN, 1.0)]) == {}
    assert 3 in poor_pages([_fragment(JUNK_EN, 0.5)])


def test_clean_unknown_page_not_rescanned():
    assert poor_pages([_fragment(CLEAN, 1.0, [CONFIDENCE_UNKNOWN])]) == {}


# ------------------------------------------------------------- фрагменты
def test_normalizer_does_not_publish_one_for_unknown():
    table = ParsedBlock(type="table", page=1, order=2, confidence_known=False,
                        table_data={"headers": ["a"], "rows": [["1"]]})
    image = ParsedBlock(type="image", page=1, order=3, image_ref="assets/x.png",
                        confidence_known=False)
    result = _result([*_blocks(GARBLED, known=False, pages=1), table, image])
    fragments = TextNormalizer().normalize(result, META)
    assert {f.type for f in fragments} == {"text", "table", "image"}
    for fragment in fragments:
        assert fragment.confidence < 1.0
        assert CONFIDENCE_UNKNOWN in fragment.warnings
    text = next(f for f in fragments if f.type == "text")
    assert text.confidence < 0.5


def test_normalizer_known_blocks_unchanged():
    blocks = _blocks(CLEAN, known=True, pages=1, confidence=0.876)
    fragment = TextNormalizer().normalize(_result(blocks), META)[0]
    assert fragment.confidence == 0.876
    assert CONFIDENCE_UNKNOWN not in fragment.warnings


# ---------------------------------------------- резервные пути и замены
_CONTENT_LIST = [
    {"type": "text", "text": "Абзац", "page_idx": 0},
    {"type": "equation", "text": "x = 1", "page_idx": 0},
    {"type": "table", "table_body": "<table><tr><td>1</td></tr></table>", "page_idx": 0},
]


def _fallback_blocks(backend=None):
    import json

    provider = MinerUParserProvider.__new__(MinerUParserProvider)
    provider._store_images = lambda *args: {}
    payload = {"results": {
        "a": {"content_list": json.dumps(_CONTENT_LIST)},
        "b": {"md_content": "# Текст"},
    }}
    if backend:
        payload["backend"] = backend
    blocks, _ = provider._extract(payload, "assets/x")
    return blocks


def test_vlm_content_list_and_markdown_unknown(monkeypatch):
    monkeypatch.setattr(settings, "MINERU_BACKEND", "pipeline")
    blocks = _fallback_blocks("vlm-engine")
    assert len(blocks) == 4 and not any(b.confidence_known for b in blocks)
    monkeypatch.setattr(settings, "MINERU_BACKEND", "vlm-http-client")
    assert not any(b.confidence_known for b in _fallback_blocks())


def test_pipeline_fallbacks_stay_known(monkeypatch):
    monkeypatch.setattr(settings, "MINERU_BACKEND", "pipeline")
    blocks = _fallback_blocks()
    assert len(blocks) == 4 and all(b.confidence_known for b in blocks)
    monkeypatch.setattr(settings, "MINERU_BACKEND", "vlm-engine")
    assert all(b.confidence_known for b in _fallback_blocks("pipeline"))


def test_degraded_table_formula_inherits_unknown():
    block = ParsedBlock(type="table", page=1, confidence_known=False,
                        table_data={"headers": [], "rows": [["\\frac{a}{b}", "текст"]]})
    formulas = [b for b in degrade(block, []) if b.type == "formula"]
    assert formulas and not formulas[0].confidence_known


def test_layer_rebuild_sets_known():
    block = ParsedBlock(type="text", text="каша", page=1, bbox=[0.1, 0.1, 0.9, 0.2],
                        confidence_known=False)
    line = TextLine(text="Нормальная строка слоя распознавания", bbox=[0.1, 0.1, 0.9, 0.2],
                    page=1, confidence=0.7)
    _rebuild_text_block(block, [line], ReconcileStats(), OCR_LAYER)
    assert block.confidence_known and block.confidence == 0.7


# --------------------------------------------------- проба контроля качества
def test_probe_estimates_unknown_instead_of_dropping():
    probe = _probe_from_blocks(_blocks(GARBLED, known=False))
    assert probe.blocks == 2 and probe.confidence < 0.5


def test_text_confidence_bounds():
    assert text_confidence("") == 0.5
    assert text_confidence(CLEAN) == UNKNOWN_CONFIDENCE_CAP
    assert text_confidence(GARBLED) < 0.5
