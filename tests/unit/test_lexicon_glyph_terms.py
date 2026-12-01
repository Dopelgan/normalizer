"""
Правка терминов только по описке знаков и климатическое исполнение
(DRAWING_LEXICON_TERMS_GLYPH_ONLY, DRAWING_LEXICON_CLIMATE_CODES; внутри DRAWING_LEXICON_FIX).

Проверяется:

* слово ставится к термину корпусного списка, только если отличается знаками, которые модель
  путает на листе; форма слова и другое слово не трогаются, как и слово с двумя кандидатами;
* хвост марки «…-4Х/13» и «…-УХ/13» становится «…-УХЛ3» в полях и тексте листа; марка стали
  и потерянная категория не трогаются;
* оба режима выключены по умолчанию, без них вывод прежний; включение меняет ключ кэша;
* сборщик списка терминов с `--glyph-only` держит формы слова отдельными записями.
"""

import collections
import sys
from pathlib import Path

import pytest

from core.config import settings
from core.models.contract import Content, DrawingField, Fragment, Position, Provenance
from core.providers import lexicon_fix

ROOT = Path(__file__).resolve().parents[2]
TERMS = ("Обойма", "Опора", "Плита", "Крышка", "Соединительная")


def drawing(fields, text=None, block=None):
    return Fragment(
        fragment_id="d-1", type="drawing",
        content=Content(
            text=text,
            structured_drawing_fields=[
                DrawingField(category=category, value=value, bbox=[0.7, 0.9, 0.95, 0.95],
                             confidence=0.8)
                for value, category in fields],
            structured_payload={"title_block": dict(block or {})}),
        position=Position(page=1, bbox=[0, 0, 1, 1]),
        provenance=Provenance(method="vision_plus_vlm", strategy_level=7, source="drawing"),
        confidence=0.8, completeness=0.8,
    )


def values(fragment):
    return [f.value for f in fragment.content.structured_drawing_fields]


def notes_of(fragment):
    return (fragment.completeness_mechanisms.get("drawing_diagnostics") or {}).get(
        lexicon_fix.NOTES_KEY, [])


# ------------------------------------------------------------ описка знаков

def test_glyph_slip_is_only_confused_glyphs():
    assert lexicon_fix.glyph_slip("Одойма", "Обойма")          # б/д
    assert not lexicon_fix.glyph_slip("Опоры", "Опора")        # форма слова
    assert not lexicon_fix.glyph_slip("Плата", "Плита")        # другое слово (гласная)
    assert not lexicon_fix.glyph_slip("Обойма", "Обойма")
    assert not lexicon_fix.glyph_slip("Обоймы", "Обойм")       # другая длина
    assert not lexicon_fix.glyph_slip("Крышка", "Кружка")      # знаки не из путаемых


def test_glyph_only_term_snaps_in_title_block():
    sheet = drawing([("Наименование: Одойма", "title_block")], block={"name": "Одойма"},
                    text="Наименование: Одойма")
    lexicon_fix.apply([sheet], lexicon_fix.Lexicon(terms=TERMS, terms_glyph_only=True))
    assert values(sheet) == ["Наименование: Обойма"]
    assert sheet.content.structured_payload["title_block"]["name"] == "Обойма"
    assert sheet.content.text == "Наименование: Обойма"
    assert {"kind": "term", "before": "Одойма", "after": "Обойма"}.items() <= notes_of(sheet)[0].items()


@pytest.mark.parametrize("word", ["Опоры", "Плата", "Крышки", "Кружка", "Соединительный", "Корпус"])
def test_glyph_only_keeps_forms_and_other_words(word):
    # Без режима «Опоры» ушло бы к «Опора», а «Плата» — к «Плита»: список корпуса неполон.
    assert lexicon_fix.fix_terms(word, TERMS)[0] != word or word in ("Корпус", "Соединительный")
    assert lexicon_fix.fix_terms(word, TERMS, glyph_only=True) == (word, [])


def test_glyph_only_two_candidates_refused():
    # «л» путается и с «п», и с «м»: к какому слову ставить, решать нечем.
    assert lexicon_fix.fix_terms("Лолка", ("Полка", "Молка"), glyph_only=True) == ("Лолка", [])


def test_glyph_only_long_word_allows_two_glyphs():
    assert lexicon_fix.glyph_slip("Соедипительпая", "Соединительная")
    assert not lexicon_fix.glyph_slip("Соедипипельпая", "Соединительная")


# ---------------------------------------------------- климатическое исполнение

@pytest.mark.parametrize("read, fixed", [
    ("OptiDin BM63-3C10-4Х/13", "OptiDin BM63-3C10-УХЛ3"),
    ("КЕДР-2,5П-24П-УХ/13/35", "КЕДР-2,5П-24П-УХЛ3/35"),
    ("BM63-1C3-ЧХ/11", "BM63-1C3-УХЛ1"),
    ("QF1 BM63-3C10-4Х/13, QF2 BM63-1C3-4Х/13.", "QF1 BM63-3C10-УХЛ3, QF2 BM63-1C3-УХЛ3."),
])
def test_climate_code_is_restored(read, fixed):
    text, notes = lexicon_fix.fix_climate(read)
    assert text == fixed
    assert notes[0]["kind"] == "climate" and notes[0]["after"].startswith("УХЛ")


@pytest.mark.parametrize("text", [
    "Сталь 4Х13 ГОСТ 5632-72",          # марка стали: без косой черты
    "КЕДР-2,5П-24П-УХЛ/35",             # категория потеряна — не выдумывается
    "КЕДР-2,5П-24П-УХЛ3/35",            # прочитано верно
    "Масштаб 4Х/13",                    # не хвост марки: нет дефиса
    "BM63-3C10-4Х/16",                  # категории 6 нет
    "BM63-3C10-4Х/135",                 # за категорией цифра
    "BM63-3C10-4Х/13,5",                # десятичная дробь
    "Лист-4Х/12",                       # перед дефисом слово, а не знак марки
])
def test_climate_code_other_forms_untouched(text):
    assert lexicon_fix.fix_climate(text) == (text, [])


def test_climate_in_fields_and_text_only_with_mode():
    def sheet():
        return drawing([("QF1: OptiDin BM63-3C10-4Х/13", "note")],
                       text="QF1 OptiDin BM63-3C10-4Х/13")

    plain = sheet()
    lexicon_fix.apply([plain], lexicon_fix.Lexicon())
    assert values(plain) == ["QF1: OptiDin BM63-3C10-4Х/13"]
    assert plain.content.text == "QF1 OptiDin BM63-3C10-4Х/13"

    fixed = sheet()
    lexicon_fix.apply([fixed], lexicon_fix.Lexicon(climate_codes=True))
    assert values(fixed) == ["QF1: OptiDin BM63-3C10-УХЛ3"]
    assert fixed.content.text == "QF1 OptiDin BM63-3C10-УХЛ3"
    assert {note["kind"] for note in notes_of(fixed)} == {"climate"}


# ------------------------------------------------------ флаги и ключ кэша

def test_modes_are_off_by_default():
    assert settings.DRAWING_LEXICON_TERMS_GLYPH_ONLY is False
    assert settings.DRAWING_LEXICON_CLIMATE_CODES is False


def test_modes_change_cache_key_only_inside_flag(monkeypatch):
    from core.ladder import result_cache

    before = result_cache.cache_key("abc", "pdf", {})
    monkeypatch.setattr(settings, "DRAWING_LEXICON_CLIMATE_CODES", True)
    monkeypatch.setattr(settings, "DRAWING_LEXICON_TERMS_GLYPH_ONLY", True)
    # Без DRAWING_LEXICON_FIX режимы ничего не делают и ключ не меняют.
    assert result_cache.cache_key("abc", "pdf", {}) == before
    monkeypatch.setattr(settings, "DRAWING_LEXICON_FIX", True)
    both = result_cache.cache_key("abc", "pdf", {})
    monkeypatch.setattr(settings, "DRAWING_LEXICON_TERMS_GLYPH_ONLY", False)
    one = result_cache.cache_key("abc", "pdf", {})
    monkeypatch.setattr(settings, "DRAWING_LEXICON_CLIMATE_CODES", False)
    none = result_cache.cache_key("abc", "pdf", {})
    assert len({before, both, one, none}) == 4


# ---------------------------------------------------------------- сборщик

def test_builder_glyph_only_keeps_word_forms_apart():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import build_signer_lexicon as builder
    finally:
        sys.path.pop(0)

    counts = collections.Counter({"опора": 40, "опоры": 5, "обойма": 12, "одойма": 1, "плита": 9,
                                 "плата": 3, "хомут": 2})
    # Прежняя группировка: «опоры» и «плата» теряются в группах частых соседей.
    loose, _ = builder.cluster(counts, 3, 0.5)
    assert "опоры" not in loose and "плата" not in loose
    names, disputes = builder.cluster(counts, 3, 0.5, glyph_only=True)
    assert names == ["обойма", "опора", "опоры", "плата", "плита"] and not disputes
