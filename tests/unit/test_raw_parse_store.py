"""RAW_PARSE_STORE_MODE: какие сырые ответы парсера сохраняются."""
from types import SimpleNamespace

import pytest

from core.config import settings
from ingest.tasks import keep_raw_parse


def _parse(degraded=()):
    return SimpleNamespace(degraded=list(degraded))


@pytest.mark.parametrize("mode, parse, review, failed, expected", [
    ("always", _parse(), False, [], True),           # как раньше
    ("ALWAYS ", _parse(), False, [], True),
    ("never", _parse(["LAYOUT_UNAVAILABLE"]), True, [3], False),
    ("degraded", _parse(), False, [], False),         # чистый разбор — не храним
    ("degraded", _parse(["LAYOUT_UNAVAILABLE"]), False, [], True),
    ("degraded", _parse(), True, [], True),           # на проверку
    ("degraded", _parse(), False, [2], True),         # упавшая страница
    ("unknown", _parse(), False, [], True),           # неизвестное значение — храним
])
def test_keep_raw_parse(monkeypatch, mode, parse, review, failed, expected):
    monkeypatch.setattr(settings, "RAW_PARSE_STORE_MODE", mode)
    assert keep_raw_parse(parse, review, failed) is expected


def test_default_keeps_everything():
    assert settings.RAW_PARSE_STORE_MODE == "always"
