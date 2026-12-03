"""
Tesseract на удалённом CPU (`OCR_REMOTE_ENDPOINT`, по умолчанию выкл.): клиент и сервис.

Без сети и без Tesseract: HTTP — requests_mock, сервис — TestClient, pytesseract подменён.
"""

import io

import pytest
import requests
import requests_mock
from PIL import Image

from core.config import settings
from core.providers import ocr_remote

URL = "http://10.0.0.9:18020"
DATA = {key: ["слово", "ГОСТ"] if key == "text" else [96, 91] if key == "conf" else [1, 1]
        for key in ocr_remote._DATA_KEYS}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(settings, "OCR_REMOTE_ENDPOINT", "")
    monkeypatch.setattr(settings, "OCR_REMOTE_MAX_INFLIGHT", 8)
    monkeypatch.setattr(settings, "OCR_REMOTE_TOKEN", "")
    monkeypatch.setattr(ocr_remote, "_local_version", lambda: "5.5.0")
    ocr_remote.reset()
    yield
    ocr_remote.reset()


def _page():
    return Image.new("L", (40, 20), 255)


def _on(monkeypatch):
    monkeypatch.setattr(settings, "OCR_REMOTE_ENDPOINT", URL + "/")


def test_off_by_default_makes_no_request():
    with requests_mock.Mocker() as m:
        assert ocr_remote.image_to_data(_page(), lang="rus+eng", config="--psm 6") is None
        assert ocr_remote.image_to_string(_page(), lang="rus+eng", config="--psm 6") is None
        assert m.call_count == 0


def test_remote_data_and_string(monkeypatch):
    _on(monkeypatch)
    monkeypatch.setattr(settings, "OCR_REMOTE_TOKEN", "t")
    with requests_mock.Mocker() as m:
        m.get(URL + "/health", json={"tesseract": "5.5.0"})
        m.post(URL + "/ocr", [{"json": {"data": DATA}}, {"json": {"text": "лист"}}])
        assert ocr_remote.image_to_data(_page(), lang="rus+eng", config="--psm 6") == DATA
        assert ocr_remote.image_to_string(_page(), lang="rus+eng", config="--psm 3") == "лист"
        post = [r for r in m.request_history if r.method == "POST"][0]
        assert post.headers["Authorization"] == "Bearer t"
        assert post.qs["config"] == ["--psm 6"] and b"PNG" in post.body[:8]
        assert sum(r.method == "GET" for r in m.request_history) == 1  # версия проверяется один раз


def test_other_tesseract_version_is_not_used(monkeypatch):
    _on(monkeypatch)
    with requests_mock.Mocker() as m:
        m.get(URL + "/health", json={"tesseract": "4.1.1"})
        m.post(URL + "/ocr", json={"data": DATA})
        assert ocr_remote.image_to_data(_page(), lang="rus", config="--psm 6") is None
        assert not any(r.method == "POST" for r in m.request_history)


def test_connection_error_falls_back_and_pauses(monkeypatch):
    _on(monkeypatch)
    with requests_mock.Mocker() as m:
        m.get(URL + "/health", exc=requests.ConnectionError)
        assert ocr_remote.image_to_data(_page(), lang="rus", config="--psm 6") is None
        assert ocr_remote.image_to_data(_page(), lang="rus", config="--psm 6") is None
        assert m.call_count == 1  # вторая страница — сразу локально


@pytest.mark.parametrize("body", [{"data": {"text": ["a"]}}, {"data": "x"}, {"oops": 1},
                                  {"data": {**DATA, "conf": [1]}}])
def test_bad_answer_falls_back(monkeypatch, body):
    _on(monkeypatch)
    with requests_mock.Mocker() as m:
        m.get(URL + "/health", json={"tesseract": "5.5.0"})
        m.post(URL + "/ocr", json=body)
        assert ocr_remote.image_to_data(_page(), lang="rus", config="--psm 6") is None


def test_http_error_falls_back(monkeypatch):
    _on(monkeypatch)
    with requests_mock.Mocker() as m:
        m.get(URL + "/health", json={"tesseract": "5.5.0"})
        m.post(URL + "/ocr", status_code=500)
        assert ocr_remote.image_to_string(_page(), lang="rus", config="--psm 6") is None


def test_busy_remote_reads_locally(monkeypatch):
    _on(monkeypatch)
    monkeypatch.setattr(settings, "OCR_REMOTE_MAX_INFLIGHT", 1)
    slot = ocr_remote._slot()
    assert slot.acquire(blocking=False)
    try:
        with requests_mock.Mocker() as m:
            assert ocr_remote.image_to_data(_page(), lang="rus", config="--psm 6") is None
            assert m.call_count == 0
    finally:
        slot.release()


def test_read_lines_uses_remote_answer(monkeypatch):
    from core.providers import tesseract_fallback
    from core.providers.tesseract_fallback import TesseractFallbackProvider

    monkeypatch.setattr(settings, "OCR_PREPROCESS_ENABLED", False)
    data = {"text": ["ГОСТ", "1050"], "conf": [95, 90], "block_num": [1, 1], "par_num": [1, 1],
            "line_num": [1, 1], "left": [2, 20], "top": [2, 2], "width": [15, 15], "height": [8, 8]}
    monkeypatch.setattr(tesseract_fallback.ocr_remote, "image_to_data", lambda image, **kw: data)

    def local(*args, **kwargs):
        raise AssertionError("local tesseract must not run")

    monkeypatch.setattr(tesseract_fallback.pytesseract, "image_to_data", local)
    provider = TesseractFallbackProvider(storage=object())
    lines = provider._read_lines(Image.new("L", (40, 20), 255))
    assert [line.text for line in lines] == ["ГОСТ 1050"]


def test_read_lines_without_remote_calls_local(monkeypatch):
    from core.providers import tesseract_fallback
    from core.providers.tesseract_fallback import TesseractFallbackProvider

    monkeypatch.setattr(settings, "OCR_PREPROCESS_ENABLED", False)
    calls = []

    def local(image, **kwargs):
        calls.append(kwargs["config"])
        return {key: [] for key in ocr_remote._DATA_KEYS}

    monkeypatch.setattr(tesseract_fallback.pytesseract, "image_to_data", local)
    TesseractFallbackProvider(storage=object())._read_lines(Image.new("L", (40, 20), 255))
    assert len(calls) == 1 and calls[0].startswith("--psm ")


# ------------------------------------------------------------------ сервис


@pytest.fixture
def server(monkeypatch):
    from fastapi.testclient import TestClient

    from tools import ocr_remote_server as module

    monkeypatch.setattr(module.pytesseract, "get_tesseract_version", lambda: "5.5.0")
    monkeypatch.setattr(module.pytesseract, "image_to_data", lambda page, **kw: DATA)
    monkeypatch.setattr(module.pytesseract, "image_to_string", lambda page, **kw: "лист")
    monkeypatch.delenv("OCR_REMOTE_TOKEN", raising=False)
    return TestClient(module.app)


def _png():
    buffer = io.BytesIO()
    _page().save(buffer, format="PNG")
    return buffer.getvalue()


def _post(client, **fields):
    params = {"mode": "data", "lang": "rus+eng", "config": "--psm 6"} | fields
    return client.post("/ocr", params=params, content=_png(), headers={"Content-Type": "image/png"})


def test_server_answers_data_string_and_health(server):
    assert server.get("/health").json()["tesseract"] == "5.5.0"
    assert _post(server).json() == {"data": DATA}
    answer = _post(server, mode="string", config="--psm 3 --tessdata-dir /opt/tessdata")
    assert answer.json() == {"text": "лист"}


@pytest.mark.parametrize("fields", [
    {"mode": "exec"}, {"lang": "rus;rm"}, {"config": "--psm 6 -c tessedit_write_images=1"},
    {"config": "--psm 6 --tessdata-dir /x y"}, {"config": "--oem 0"},
])
def test_server_rejects_anything_else(server, fields):
    assert _post(server, **fields).status_code == 400


def test_server_rejects_non_image(server):
    response = server.post("/ocr", params={"mode": "data", "lang": "rus", "config": "--psm 6"},
                           content=b"not png")
    assert response.status_code == 400


def test_server_token(server, monkeypatch):
    monkeypatch.setenv("OCR_REMOTE_TOKEN", "secret")
    assert _post(server).status_code == 401
    assert server.get("/health", headers={"Authorization": "Bearer secret"}).status_code == 200


# ------------------------------------------------------------------ замечания ревью


def test_soft_time_limit_is_not_swallowed(monkeypatch):
    from celery.exceptions import SoftTimeLimitExceeded

    _on(monkeypatch)
    with requests_mock.Mocker() as m:
        m.get(URL + "/health", json={"tesseract": "5.5.0"})
        m.post(URL + "/ocr", exc=SoftTimeLimitExceeded)
        with pytest.raises(SoftTimeLimitExceeded):
            ocr_remote.image_to_data(_page(), lang="rus", config="--psm 6")


def test_timeout_pauses_remote(monkeypatch):
    _on(monkeypatch)
    with requests_mock.Mocker() as m:
        m.get(URL + "/health", json={"tesseract": "5.5.0"})
        m.post(URL + "/ocr", exc=requests.Timeout)
        assert ocr_remote.image_to_data(_page(), lang="rus", config="--psm 6") is None
        assert ocr_remote.image_to_data(_page(), lang="rus", config="--psm 6") is None
        assert sum(r.method == "POST" for r in m.request_history) == 1


def test_health_failure_is_not_remembered(monkeypatch):
    _on(monkeypatch)
    with requests_mock.Mocker() as m:
        m.get(URL + "/health", [{"status_code": 503}, {"json": {"tesseract": "5.5.0"}}])
        m.post(URL + "/ocr", json={"text": "лист"})
        assert ocr_remote.image_to_string(_page(), lang="rus", config="--psm 6") is None
        assert ocr_remote.image_to_string(_page(), lang="rus", config="--psm 6") == "лист"


def test_quoted_config_reads_locally(monkeypatch):
    _on(monkeypatch)
    with requests_mock.Mocker() as m:
        assert ocr_remote.image_to_data(
            _page(), lang="rus", config='--psm 6 --tessdata-dir "/a b"') is None
        assert m.call_count == 0


def test_server_rejects_too_large(server, monkeypatch):
    from tools import ocr_remote_server as module

    monkeypatch.setattr(module, "MAX_IMAGE_BYTES", 10)
    assert _post(server).status_code == 413


def test_server_token_accepts_right_header(server, monkeypatch):
    monkeypatch.setenv("OCR_REMOTE_TOKEN", "secret")
    response = server.post("/ocr", params={"mode": "string", "lang": "rus", "config": "--psm 6"},
                           content=_png(), headers={"Content-Type": "image/png",
                                                    "Authorization": "Bearer secret"})
    assert response.status_code == 200 and response.json() == {"text": "лист"}
