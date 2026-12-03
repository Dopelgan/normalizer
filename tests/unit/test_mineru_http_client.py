"""
Режим `vlm-http-client`: mineru-api разбирает через отдельный сервер модели.

Флаг выключен по умолчанию; адрес сервера принимается только внутренний
(loopback, частная сеть, имя сервиса compose), иначе разбор идёт прежним
бэкендом.
"""

import pytest

from core.config import settings
from core.ladder import result_cache
from core.providers import mineru_parser
from core.providers.mineru_parser import MinerUParserProvider


@pytest.fixture
def parser(temp_storage):
    return MinerUParserProvider(temp_storage)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(settings, "MINERU_BACKEND", "pipeline")
    monkeypatch.setattr(settings, "MINERU_VLM_HTTP_CLIENT", False)
    monkeypatch.setattr(settings, "MINERU_VLM_SERVER_URL", "")
    mineru_parser._warned_bad_server_url.clear()


def _data(parser):
    _, data, _, _ = parser._mineru_request("documents/a.pdf", "pdf", {}, b"%PDF", 1)
    return data


def test_default_is_unchanged(parser):
    data = _data(parser)
    assert data["backend"] == "pipeline"
    assert "server_url" not in data
    assert not mineru_parser._is_vlm()


def test_url_alone_does_not_enable(parser, monkeypatch):
    monkeypatch.setattr(settings, "MINERU_VLM_SERVER_URL", "http://mineru-vllm:30000")
    assert _data(parser)["backend"] == "pipeline"


def test_flag_with_url_sends_http_client(parser, monkeypatch):
    monkeypatch.setattr(settings, "MINERU_VLM_HTTP_CLIENT", True)
    monkeypatch.setattr(settings, "MINERU_VLM_SERVER_URL", "http://mineru-vllm:30000/")
    data = _data(parser)
    assert data["backend"] == "vlm-http-client"
    assert data["server_url"] == "http://mineru-vllm:30000"
    # Блоки VLM без оценок — неизвестная уверенность, как у vlm-engine.
    assert mineru_parser._is_vlm()


def test_backend_setting_with_url_also_works(parser, monkeypatch):
    monkeypatch.setattr(settings, "MINERU_BACKEND", "vlm-http-client")
    monkeypatch.setattr(settings, "MINERU_VLM_SERVER_URL", "http://127.0.0.1:30000")
    data = _data(parser)
    assert data["backend"] == "vlm-http-client"
    assert data["server_url"] == "http://127.0.0.1:30000"


def test_flag_without_url_falls_back_and_logs_once(parser, monkeypatch, caplog):
    monkeypatch.setattr(settings, "MINERU_VLM_HTTP_CLIENT", True)
    data = _data(parser)
    assert data["backend"] == "pipeline"
    assert "server_url" not in data
    _data(parser)
    assert sum("MINERU_VLM_SERVER_URL" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("url", [
    "http://mineru-vllm:30000",
    "http://localhost:30000",
    "http://127.0.0.1:30000",
    "http://10.0.0.5:30000",
    "http://172.18.0.4:30000",
    "https://192.168.1.20:30000",
    "http://[::1]:30000",
    "http://MINERU-VLLM:30000",
    "http://[fd00::5]:30000",
    "http://[::ffff:127.0.0.1]:30000",
    "  http://mineru-vllm:30000  ",
])
def test_internal_urls_allowed(url):
    assert mineru_parser._server_url_allowed(url)


@pytest.mark.parametrize("url", [
    "",
    "mineru-vllm:30000",
    "ftp://127.0.0.1:30000",
    "http://example.com:30000",
    "http://8.8.8.8:30000",
    "http://169.254.169.254/latest",
    "http://0.0.0.0:30000",
    "http://user:pw@127.0.0.1:30000",
    "http://127.0.0.1:30000/?x=1",
    "http://127.0.0.1:notaport",
    "http://mineru.vllm.evil:30000",
    "http://2130706433:30000",
    "http://134744072:30000",
    "http://0x7f000001:30000",
    "http://127.1:30000",
    "http://0.1.2.3:30000",
    "http://100.64.0.1:30000",
    "http://mineru-vllm.:30000",
    "http://[::ffff:8.8.8.8]:30000",
    "http://[::ffff:169.254.169.254]:30000",
])
def test_external_or_bad_urls_rejected(url):
    assert not mineru_parser._server_url_allowed(url)


def test_bad_url_with_flag_falls_back(parser, monkeypatch):
    monkeypatch.setattr(settings, "MINERU_VLM_HTTP_CLIENT", True)
    monkeypatch.setattr(settings, "MINERU_VLM_SERVER_URL", "http://8.8.8.8:30000")
    data = _data(parser)
    assert data["backend"] == "pipeline"
    assert "server_url" not in data


def test_backend_setting_without_url_kept_as_before(parser, monkeypatch):
    monkeypatch.setattr(settings, "MINERU_BACKEND", "vlm-http-client")
    data = _data(parser)
    assert data["backend"] == "vlm-http-client"
    assert "server_url" not in data


def test_cache_key_only_when_flag_on(monkeypatch):
    names = {"MINERU_VLM_HTTP_CLIENT", "MINERU_VLM_SERVER_URL"}
    assert not names & set(result_cache.settings_snapshot())
    monkeypatch.setattr(settings, "MINERU_VLM_HTTP_CLIENT", True)
    monkeypatch.setattr(settings, "MINERU_VLM_SERVER_URL", "http://mineru-vllm:30000")
    assert names <= set(result_cache.settings_snapshot())


def test_is_vlm_explicit_backend_wins(monkeypatch):
    monkeypatch.setattr(settings, "MINERU_VLM_HTTP_CLIENT", True)
    monkeypatch.setattr(settings, "MINERU_VLM_SERVER_URL", "http://mineru-vllm:30000")
    assert not mineru_parser._is_vlm("pipeline")


def test_is_vlm_flag_with_bad_url_uses_backend_setting(monkeypatch):
    monkeypatch.setattr(settings, "MINERU_VLM_HTTP_CLIENT", True)
    monkeypatch.setattr(settings, "MINERU_VLM_SERVER_URL", "http://8.8.8.8:30000")
    assert not mineru_parser._is_vlm()
