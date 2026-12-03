"""
Сервис Tesseract для удалённого OCR (клиент — `core/providers/ocr_remote.py`,
флаг `OCR_REMOTE_ENDPOINT` в Normalizer). Запускается на ПК в том же образе Normalizer,
чтобы версия Tesseract и модели совпадали:

  docker run -d --name pc-ocr -p 127.0.0.1:18020:8020 -e OCR_SERVER_WORKERS=8 \
    -e OCR_REMOTE_TOKEN=<тот же, что в Normalizer> <образ normalizer> \
    uvicorn tools.ocr_remote_server:app --host 0.0.0.0 --port 8020

Наружу не открывать: доступ — только через обратный туннель на loopback сервера.
Принимает только лист PNG, языки и строку `--psm N [--tessdata-dir <путь>]` — никаких
других ключей tesseract. Файлы не пишет и ничего не хранит.
"""
from __future__ import annotations

import hmac
import io
import os
import re
import threading

import pytesseract
from fastapi import FastAPI, Header, HTTPException, Request
from PIL import Image
from starlette.concurrency import run_in_threadpool

os.environ.setdefault("OMP_THREAD_LIMIT", "1")
MAX_IMAGE_BYTES = 64 * 1024 * 1024
_LANG = re.compile(r"[A-Za-z_]+(\+[A-Za-z_]+)*")
_CONFIG = re.compile(r"--psm \d{1,2}( --tessdata-dir [A-Za-z0-9_./-]+)?")
_WORKERS = int(os.environ.get("OCR_SERVER_WORKERS") or (os.cpu_count() or 2) // 2)
_workers = threading.BoundedSemaphore(max(1, _WORKERS))

app = FastAPI(title="normalizer-ocr-remote")


def _authorize(authorization: str | None) -> None:
    token = os.environ.get("OCR_REMOTE_TOKEN") or ""
    expected = f"Bearer {token}".encode()
    if token and not hmac.compare_digest((authorization or "").encode(), expected):
        raise HTTPException(status_code=401, detail="unauthorized")


@app.get("/health")
def health(authorization: str | None = Header(default=None)) -> dict:
    _authorize(authorization)
    return {"status": "ok", "tesseract": str(pytesseract.get_tesseract_version())}


@app.post("/ocr")
async def ocr(
    request: Request, mode: str, lang: str, config: str,
    authorization: str | None = Header(default=None),
) -> dict:
    """Тело запроса — лист PNG; режим, языки и строка конфигурации — в параметрах адреса."""
    _authorize(authorization)
    if mode not in ("data", "string") or not _LANG.fullmatch(lang) or not _CONFIG.fullmatch(config):
        raise HTTPException(status_code=400, detail="bad request")
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="image too large")
    chunks, size = [], 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="image too large")
        chunks.append(chunk)
    raw = b"".join(chunks)
    try:
        page = Image.open(io.BytesIO(raw))
        page.load()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="not an image") from exc
    # Tesseract — отдельный процесс; поток пула ждёт его, цикл событий свободен.
    return await run_in_threadpool(_read, page, mode, lang, config)


def _read(page, mode: str, lang: str, config: str) -> dict:
    with _workers:
        if mode == "data":
            return {"data": pytesseract.image_to_data(page, lang=lang, config=config,
                                                      output_type=pytesseract.Output.DICT)}
        return {"text": pytesseract.image_to_string(page, lang=lang, config=config)}
