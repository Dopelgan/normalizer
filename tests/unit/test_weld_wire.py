"""Марка сварочной проволоки по ГОСТ 2246-70 (DRAWING_LEXICON_WELD_WIRE)."""

import pytest

from core.config import settings
from core.providers import lexicon_fix as lf


@pytest.mark.parametrize("read, fixed", [
    # В индексе прода стояло «Св-04Х19Н10М3»: такой марки нет, на листе — «Н11М3».
    ("Проволока Св-04Х19Н10М3 ГОСТ 2246-70", "Проволока Св-04Х19Н11М3 ГОСТ 2246-70"),
    ("CB-04X19H10M3", "Св-04Х19Н11М3"),
    ("Св-08Г3С", "Св-08Г2С"),
])
def test_one_symbol_off_grade_snaps_to_the_standard(read, fixed):
    assert lf.fix_weld_wire(read)[0] == fixed


@pytest.mark.parametrize("value", [
    "Св-04Х19Н11М3", "Св-06Х19Н9Т и Св-07Х19Н10Б", "Св-08Г2С",
    "Св-99Х99",            # ни одного соседа — не трогается
    "Св-08ХМ1",            # соседей нет: другая длина
    "Св-08Х19Н10",         # «08Х19Н10Б» и «07Х19Н10Б» — разной длины, соседей нет
])
def test_known_or_ambiguous_grades_stay(value):
    assert lf.fix_weld_wire(value) == (value, [])


def test_flag_gates_the_fix_in_values(monkeypatch):
    lexicon = lf.Lexicon()
    monkeypatch.setattr(settings, "DRAWING_LEXICON_WELD_WIRE", False)
    assert lf._fix_value("Св-04Х19Н10М3", "other", False, "material", lexicon)[0] == "Св-04Х19Н10М3"
    monkeypatch.setattr(settings, "DRAWING_LEXICON_WELD_WIRE", True)
    value, _, notes = lf._fix_value("Св-04Х19Н10М3", "other", False, "material", lexicon)
    assert value == "Св-04Х19Н11М3" and notes[0]["kind"] == lf.WELD_WIRE


def test_weld_wire_changes_lexicon_cache_digest(monkeypatch):
    # Флаг меняет результат правки — значит и отпечаток для ключа кэша.
    monkeypatch.setattr(settings, "DRAWING_LEXICON_FIX", True)
    monkeypatch.setattr(settings, "DRAWING_LEXICON_WELD_WIRE", False)
    off = lf.settings_digest()
    monkeypatch.setattr(settings, "DRAWING_LEXICON_WELD_WIRE", True)
    assert lf.settings_digest() != off
