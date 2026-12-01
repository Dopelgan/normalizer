"""Двухфазное чтение чертежей (DRAWING_TWO_PHASE): контракт, первая фаза, задача."""

import json

import pytest

from core.models.api import BackgroundParseRequest
from core.models.contract import DocumentMetadata, DocumentResult


def _doc(**kwargs) -> DocumentResult:
    return DocumentResult(
        s3_fileid="bucket/a.pdf",
        document_metadata=DocumentMetadata(doc_id="d1"),
        **kwargs,
    )


# --- контракт (N1) ---------------------------------------------------------

def test_document_without_drawing_reading_has_no_key():
    # Старый потребитель видит тот же JSON: ключа нет совсем.
    data = _doc().model_dump(mode="json")
    assert "drawing_reading" not in data
    assert "build_fingerprint" not in data


@pytest.mark.parametrize("value", ["partial", "full"])
def test_document_drawing_reading_round_trip(value):
    data = json.loads(_doc(drawing_reading=value).model_dump_json())
    assert data["drawing_reading"] == value
    assert DocumentResult.model_validate(data).drawing_reading == value


def test_document_rejects_unknown_drawing_reading():
    with pytest.raises(Exception):
        _doc(drawing_reading="half")


def test_fingerprint_still_omitted_and_kept():
    data = _doc(build_fingerprint={"release_sha": "x", "settings_sha256": "y"}).model_dump(mode="json")
    assert data["build_fingerprint"] == {"release_sha": "x", "settings_sha256": "y"}
    assert "drawing_reading" not in data


def test_background_request_drawing_reading():
    old = BackgroundParseRequest.model_validate({"request_id": "r", "s3_fileid": ["b/a.pdf"]})
    assert old.drawing_reading is None
    full = BackgroundParseRequest.model_validate(
        {"request_id": "r", "s3_fileid": ["b/a.pdf"], "operation": "update", "drawing_reading": "full"}
    )
    assert full.drawing_reading == "full"
    with pytest.raises(Exception):
        BackgroundParseRequest.model_validate(
            {"request_id": "r", "s3_fileid": ["b/a.pdf"], "drawing_reading": "partial"}
        )
