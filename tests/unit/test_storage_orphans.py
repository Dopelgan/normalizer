"""Сырой JSON при удалении документа (NORMALIZER_DELETE_RAW_PARSE) и уборка сирот тома."""

import io
import os
import time

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from core.config import settings
from core.db.models import Base, DocumentDB
from core.document_delete import delete_document, doc_id_for, raw_parse_uri
from core.providers.storage import LocalStorageProvider
from tools import purge_artifact_orphans as purge

FILEID = "documents/report-5.pdf"
OLD = time.time() - 30 * 86400


@pytest.fixture
def session_factory():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autocommit=False, autoflush=False)


@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ASSETS_PREFIX", "assets/")
    monkeypatch.setattr(settings, "RAW_PARSE_S3_PREFIX", "raw_parse/")
    monkeypatch.setattr(settings, "LADDER_RESULT_CACHE_DIR", str(tmp_path / "ladder-cache"))
    return LocalStorageProvider(base_path=str(tmp_path / "artifacts"))


def _add_doc(session_factory, doc_id, fileid, extra=None):
    session = session_factory()
    session.add(DocumentDB(id=doc_id, s3_fileid=fileid, source_path=f"s3://kb/{fileid}",
                           status="indexed", extra_data=extra or {}))
    session.commit()
    session.close()


# ------------------------------------------------- удаление документа + флаг
@pytest.mark.parametrize("flag", [False, True])
def test_delete_raw_parse_follows_flag(flag, monkeypatch, fake_redis, session_factory, storage):
    monkeypatch.setattr(settings, "NORMALIZER_DELETE_RAW_PARSE", flag)
    doc_id = doc_id_for(FILEID)
    _add_doc(session_factory, doc_id, FILEID)
    storage.write_file(raw_parse_uri(doc_id), b"{}")
    storage.write_file(f"assets/{doc_id}/p1.jpg", b"jpeg")

    report = delete_document(FILEID, session_factory=session_factory,
                             redis_client=fake_redis, storage=storage)

    assert report.status == "deleted"
    assert not storage.exists(f"assets/{doc_id}/p1.jpg")
    assert storage.exists(raw_parse_uri(doc_id)) is (not flag)
    assert report.raw_parse == (1 if flag else 0)


def test_delete_raw_parse_also_stored_uri_and_snapshot_rows(
    monkeypatch, fake_redis, session_factory, storage,
):
    """Строка-снимок с тем же s3_fileid и путь из extra_data тоже убираются."""
    monkeypatch.setattr(settings, "NORMALIZER_DELETE_RAW_PARSE", True)
    doc_id = doc_id_for(FILEID)
    snapshot = "doc-" + "b" * 32
    _add_doc(session_factory, doc_id, FILEID)
    _add_doc(session_factory, snapshot, FILEID, {"raw_parse_uri": "old_raw/x.json"})
    for uri in (raw_parse_uri(doc_id), raw_parse_uri(snapshot), "old_raw/x.json"):
        storage.write_file(uri, b"{}")

    report = delete_document(FILEID, session_factory=session_factory,
                             redis_client=fake_redis, storage=storage)

    assert report.raw_parse == 3 and not report.errors
    assert not storage.exists("old_raw/x.json")
    assert not storage.exists(raw_parse_uri(snapshot))


def test_delete_raw_parse_failure_is_reported(monkeypatch, fake_redis, session_factory, storage):
    monkeypatch.setattr(settings, "NORMALIZER_DELETE_RAW_PARSE", True)
    doc_id = doc_id_for(FILEID)
    _add_doc(session_factory, doc_id, FILEID)
    storage.write_file(raw_parse_uri(doc_id), b"{}")

    def broken(uri):
        raise PermissionError(uri)

    monkeypatch.setattr(storage, "delete_file", broken)
    report = delete_document(FILEID, session_factory=session_factory,
                             redis_client=fake_redis, storage=storage)

    assert report.status == "partial"
    assert report.errors["raw_parse"] == "PermissionError"
    assert raw_parse_uri(doc_id) in report.failed_keys
    assert report.documents == 1  # остальные шаги выполнены


def test_delete_without_raw_file_is_absent_safe(monkeypatch, fake_redis, session_factory, storage):
    monkeypatch.setattr(settings, "NORMALIZER_DELETE_RAW_PARSE", True)
    report = delete_document(FILEID, session_factory=session_factory,
                             redis_client=fake_redis, storage=storage)
    assert report.status == "absent" and report.raw_parse == 0


# ------------------------------------------------------------- уборка сирот
LIVE = "doc-" + "1" * 32
ARCH = "doc-" + "2" * 32
GONE = "doc-" + "3" * 32
FRESH = "doc-" + "4" * 32


def _seed_volume(storage):
    root = storage.base_path
    for doc_id in (LIVE, ARCH, GONE, FRESH):
        storage.write_file(raw_parse_uri(doc_id), b"{" + b" " * 99 + b"}")
        storage.write_file(f"assets/{doc_id}/page_1.jpg", b"x" * 50)
    storage.write_file("raw_parse/not-a-doc.json", b"{}")
    for path in root.rglob("*"):
        if FRESH not in str(path):
            os.utime(path, (OLD, OLD))
    return root


@pytest.fixture
def db(session_factory):
    _add_doc(session_factory, LIVE, "documents/live.pdf")
    session = session_factory()
    session.execute(text("CREATE TABLE documents_snapshot_archive (id TEXT PRIMARY KEY)"))
    session.execute(text("INSERT INTO documents_snapshot_archive VALUES (:id)"), {"id": ARCH})
    session.commit()
    session.close()
    return session_factory


def _run(db, storage, **kw):
    out = io.StringIO()
    code = purge.run(session_factory=db, storage=storage, root=storage.base_path,
                     older_than_days=kw.pop("older_than_days", 7), out=out, **kw)
    return code, out.getvalue()


def test_dry_run_lists_only_old_unknown_ids(db, storage):
    _seed_volume(storage)
    code, output = _run(db, storage, apply=False, ignore_archive=False)
    assert code == 0 and "Dry-run" in output
    keep = purge.load_ids(db(), with_archive=True)
    found = purge.find_artifact_orphans(storage.base_path, keep, raw_prefix="raw_parse/",
                                        assets_prefix="assets/", older_than_days=7)
    assert {(o.kind, o.doc_id) for o in found} == {("raw_parse", GONE), ("assets", GONE)}
    assert purge.summarize(found) == {"raw_parse": {"items": 1, "bytes": 101},
                                      "assets": {"items": 1, "bytes": 50}}
    # Ничего не удалено.
    assert storage.exists(raw_parse_uri(GONE)) and storage.exists(f"assets/{GONE}/page_1.jpg")


def test_apply_deletes_orphans_and_keeps_rest(db, storage):
    _seed_volume(storage)
    code, output = _run(db, storage, apply=True, ignore_archive=False)
    assert code == 0, output
    assert not storage.exists(raw_parse_uri(GONE))
    assert not storage.exists(f"assets/{GONE}/page_1.jpg")
    for doc_id in (LIVE, ARCH, FRESH):
        assert storage.exists(raw_parse_uri(doc_id))
        assert storage.exists(f"assets/{doc_id}/page_1.jpg")
    assert storage.exists("raw_parse/not-a-doc.json")


def test_ignore_archive_drops_archived_files(db, storage):
    _seed_volume(storage)
    code, _ = _run(db, storage, apply=True, ignore_archive=True)
    assert code == 0
    assert not storage.exists(raw_parse_uri(ARCH))
    assert storage.exists(raw_parse_uri(LIVE))


def test_fresh_file_inside_old_assets_dir_protects_it(db, storage):
    _seed_volume(storage)
    # Разбор дописывает картинку в старый каталог — каталог не трогается.
    storage.write_file(f"assets/{GONE}/page_2.jpg", b"new")
    code, _ = _run(db, storage, apply=True, ignore_archive=False)
    assert code == 0
    assert storage.exists(f"assets/{GONE}/page_2.jpg")
    assert not storage.exists(raw_parse_uri(GONE))


def test_refuses_when_no_live_documents(session_factory, storage):
    _seed_volume(storage)
    code, output = _run(session_factory, storage, apply=True, ignore_archive=False)
    assert code == 2 and "отказ" in output
    assert storage.exists(raw_parse_uri(GONE))


def test_apply_skips_id_that_became_live(storage):
    orphan = purge.Orphan("raw_parse", GONE, raw_parse_uri(GONE), 1, 2, OLD)
    storage.write_file(orphan.uri, b"{}")
    result = purge.apply_deletion(storage, [orphan], {GONE})
    assert result == {"deleted": 0, "skipped_live": 1, "failed": []}
    assert storage.exists(orphan.uri)


def test_apply_reports_failures(storage):
    class Broken:
        def delete_file(self, uri):
            raise OSError(uri)

        def delete_prefix(self, prefix):
            raise OSError(prefix)

    orphans = [purge.Orphan("raw_parse", GONE, "raw_parse/x.json", 1, 1, OLD),
               purge.Orphan("assets", GONE, f"assets/{GONE}/", 1, 1, OLD)]
    result = purge.apply_deletion(Broken(), orphans, set())
    assert result["deleted"] == 0 and len(result["failed"]) == 2


def test_cli_rejects_tiny_age():
    with pytest.raises(SystemExit):
        purge.main(["--older-than-days", "0"])
