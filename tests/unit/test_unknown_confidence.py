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


CLEAN_PAGE_2 = (
    "Сварные швы зачистить заподлицо с основным металлом. Контроль швов "
    "выполнить визуально и ультразвуком в объёме десяти процентов. "
    "Окраску производить эмалью в два слоя по грунтовке. "
)


def test_clean_vlm_parse_clears_threshold_below_perfect():
    blocks = [
        ParsedBlock(type="text", text=text, page=page, order=page, confidence_known=False)
        for page, text in ((1, CLEAN), (2, CLEAN_PAGE_2))
    ]
    score = score_result(_result(blocks))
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


# ------------------------------------------- ревью 5fffe01: ложные срабатывания
def test_pipeline_middle_block_without_score_stays_known(monkeypatch):
    monkeypatch.setattr(settings, "MINERU_BACKEND", "pipeline")
    page = {"page_idx": 0, "page_size": [600, 800], "para_blocks": [{
        "type": "text", "bbox": [10, 10, 100, 40],
        "lines": [{"spans": [{"type": "text", "content": "Абзац без оценки"}]}]}]}
    provider = MinerUParserProvider.__new__(MinerUParserProvider)
    blocks, _ = provider._blocks_from_middle_json({"pdf_info": [page]}, {})
    assert blocks[0].confidence_known and blocks[0].confidence == 1.0
    vlm, _ = provider._blocks_from_middle_json(
        {"_backend": "vlm", "pdf_info": [page]}, {})
    assert not vlm[0].confidence_known
    piped, _ = provider._blocks_from_middle_json(
        {"_backend": "pipeline", "pdf_info": [page]}, {}, "vlm-engine")
    assert piped[0].confidence_known


LEGIT = {
    "gdt": "Допуск позиционный ⌖ 0,05 относительно базы А. Перпендикулярность ⊥ 0,02, "
           "соосность ◎ 0,03, профиль поверхности ⌓ 0,1, глубина ↧ 12, зенковка ⌴ 8.",
    "tech": "Резьба М8×1,25; Ra 1,6; ⌀ 20 H7/g6; угол 45°; ±0,1 мм; ≤ 5 кг; "
            "температура −40…+60 °C; IP67; № 12.",
    "checkbox": "☐ Проверить затяжку болтов\n☑ Очистить поверхность\n☒ Нанести смазку\n"
                "✓ Установить крышку\n✔ Подписать акт приёмки",
    "bullets": "• Подготовить площадку\n◦ Разметить оси\n▪ Установить опалубку\n"
               "‣ Залить бетон\n– Выдержать 28 суток\n► Принять работы",
    "latin_brands": "Контроллер Siemens SIMATIC S7-1500 подключается по Ethernet и Modbus "
                    "TCP к рабочей станции под управлением Windows 10.",
    "spec": "Болт М8х20 ГОСТ 7798-70 4 шт.\nБолт М8х30 ГОСТ 7798-70 2 шт.\n"
            "Гайка М8 ГОСТ 5915-70 6 шт.\nШайба 8 ГОСТ 11371-78 6 шт.\n"
            "Шайба 8 65Г ГОСТ 6402-70 6 шт.",
}


def test_legit_symbols_and_latin_words_are_clean():
    for name, text in LEGIT.items():
        assert text_confidence(text) >= 0.75, name


BROKEN = {
    "homoglyph": "Pocсия Mocква Кaзaнь Нoвгoрoд Сaмaрa Пeрмь Тoмск Oмск Уфa Сoчи "
                 "Чeлябинск Вoлгoгрaд Вoрoнеж",
    "replacement": "\ufffd\ufffd текст \ufffd\ufffd\ufffd странный \ufffd\ufffd\ufffd\ufffd "
                   "символы \ufffd\ufffd\ufffd \ufffd\ufffd\ufffd\ufffd\ufffd еще текст текст",
}


def test_homoglyphs_and_replacement_chars_score_zero():
    for name, text in BROKEN.items():
        assert text_confidence(text) == 0.0, name


def test_repetition_loops_score_low():
    assert text_confidence("болт " * 30) < 0.5
    assert text_confidence("в соответствии с требованиями " * 12) < 0.5


# ------------------------------------- петли — только подряд, не вразбивку
_HEADER = "ООО Завод Изделие ПМ-12 Руководство по эксплуатации Лист"
_BODIES = [
    "Перед пуском проверить уровень масла в редукторе и затяжку анкерных болтов.",
    "Подключение питания выполняет электрик с допуском третьей группы.",
    "Двигатель запускать только при закрытом кожухе муфты и исправном заземлении.",
    "Остановку производить кнопкой на пульте, аварийную — грибком на корпусе.",
    "Через каждые пятьсот часов заменить фильтр и проверить люфт подшипников.",
    "Результаты осмотра записать в журнал с подписью ответственного лица.",
]


def test_page_headers_and_similar_rows_are_not_loops():
    pages = "\n".join(f"{_HEADER} {n}\n{body}" for n, body in enumerate(_BODIES, 1))
    assert text_confidence(pages) >= 0.75
    rows = "\n".join(f"Болт М{d}х{l} ГОСТ 7798-70 {q} шт." for d, l, q in (
        (8, 20, 4), (8, 25, 2), (8, 30, 6), (10, 30, 4), (10, 40, 8),
        (12, 40, 2), (12, 50, 4), (16, 60, 2)))
    assert text_confidence(rows) >= 0.75
    page = "\n".join(_BODIES)
    assert text_confidence(page + "\n" + page) >= 0.75


def test_loop_inside_clean_text_scores_low():
    text = " ".join(_BODIES[:2]) + " " + "затянуть до упора " * 15
    assert text_confidence(text) < 0.5


def test_loop_detector_handles_long_text_fast():
    import time

    text = " ".join(_BODIES) * 400
    started = time.perf_counter()
    text_confidence(text)
    assert time.perf_counter() - started < 2.0


def test_short_grid_numeric_and_markup_repeats_are_not_loops():
    # Сетка штампа: три графы, четыре строки подряд.
    grid = "Изм. Лист Подп. " * 4
    assert text_confidence(" ".join(_BODIES[:3]) + " " + grid) >= 0.75
    # Строки таблицы из одних чисел и ячейки разметки, повторённые подряд.
    numbers = "0,5 1,0 1,5 2,0 " * 8
    cells = "<td>—</td> <td>—</td> <td>—</td> <td>—</td> " * 8
    assert text_confidence(" ".join(_BODIES[:3]) + " " + numbers) >= 0.75
    assert text_confidence(" ".join(_BODIES[:3]) + " " + cells) >= 0.75


def test_long_numeric_repeat_is_fast():
    import time

    from core.scan_text_rescan import text_confidence

    start = time.monotonic()
    text_confidence("1 " * 100_000)
    assert time.monotonic() - start < 5
