"""
Офлайн-переразбор (tools/offline_reparse.py): формат выхода, возобновление, запись только
в свой каталог.

Сам разбор (лестница, ветка чертежей) здесь подменён: путь тот же, что у
`process_document`, и проверяется его тестами; здесь — договор скрипта.
"""

import json
from datetime import datetime, timezone

import pytest

from core.config import settings
from core.models.contract import DocumentMetadata, DocumentResult, ResultsResponse
from tools import offline_reparse as tool


def fake_document(s3_fileid, storage):
    return DocumentResult(
        s3_fileid=s3_fileid, status="completed", content_hash="sha256:" + "a" * 64,
        document_metadata=DocumentMetadata(doc_id="d", doc_version="1", language="ru",
                                           source_path=s3_fileid,
                                           updated_at=datetime(2026, 11, 29, tzinfo=timezone.utc),
                                           status="indexed"),
    ).model_dump(mode="json")


@pytest.fixture
def listing(tmp_path):
    path = tmp_path / "docs.tsv"
    path.write_text("# s3_fileid\tcluster\nkb/a.pdf\tcluster-1\nkb/b.pdf\tcluster-2\n", encoding="utf-8")
    return path


def test_one_event_file_per_document(tmp_path, listing, monkeypatch):
    monkeypatch.setattr(tool, "reparse", fake_document)
    monkeypatch.setattr(tool, "offline_storage", lambda artifacts: object())
    out = tmp_path / "out"
    assert tool.main(["--list", str(listing), "--out", str(out), "--artifacts", str(tmp_path / "art"),
                      "--set", "DRAWING_REGION_CROPS=true"]) == 0
    files = sorted(out.glob("*.json"))
    assert len(files) == 2
    row = json.loads(files[0].read_text(encoding="utf-8"))
    assert set(row) >= {"s3_fileid", "cluster_id", "parser_payload"}
    assert row["offline_settings"] == {"DRAWING_REGION_CROPS": True}
    # Конверт — тот же ResultsResponse, что публикует finalize, с одним документом.
    event = ResultsResponse(**row["parser_payload"])
    assert event.event_id and event.status == "completed" and len(event.documents) == 1
    assert {json.loads(f.read_text(encoding="utf-8"))["cluster_id"] for f in files} == {
        "cluster-1", "cluster-2"}


def test_done_documents_are_skipped_and_errors_logged(tmp_path, listing, monkeypatch):
    calls = []

    def flaky(s3_fileid, storage):
        calls.append(s3_fileid)
        if s3_fileid.endswith("b.pdf"):
            raise RuntimeError("mineru down")
        return fake_document(s3_fileid, storage)

    monkeypatch.setattr(tool, "reparse", flaky)
    monkeypatch.setattr(tool, "offline_storage", lambda artifacts: object())
    out = tmp_path / "out"
    args = ["--list", str(listing), "--out", str(out), "--artifacts", str(tmp_path / "art")]
    assert tool.main(args) == 1
    assert len(list(out.glob("*.json"))) == 1
    assert "mineru down" in (out / "errors.jsonl").read_text(encoding="utf-8")
    calls.clear()
    tool.main(args)
    assert calls == ["kb/b.pdf"]  # готовый документ второй раз не разбирается


def test_unknown_setting_is_refused():
    with pytest.raises(SystemExit):
        tool.apply_settings("NO_SUCH_SETTING=true")


def test_writes_go_to_the_artifacts_dir_only(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "STORAGE_TYPE", "local")
    storage = tool.offline_storage(str(tmp_path / "art"))
    storage.write_file("assets/doc/x.png", b"png")
    assert (tmp_path / "art" / "assets" / "doc" / "x.png").read_bytes() == b"png"
    assert storage.read_bytes("assets/doc/x.png") == b"png"
    with pytest.raises(Exception):
        storage.write_file("s3://knowledge-base/x.png", b"no")
