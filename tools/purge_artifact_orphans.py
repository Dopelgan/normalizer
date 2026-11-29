"""
Уборка производных файлов разбора, у которых больше нет строки в БД.

Каждая переобработка приходит от RAG под новым ключом снимка, поэтому
получает новый doc_id (`ingest/tasks.py::generate_doc_id`). Старые строки
уходят (удаление документа или перенос в `documents_snapshot_archive`), а
сырой JSON `raw_parse/<doc_id>.json` и картинки `assets/<doc_id>/` остаются
в томе. На проде 29.11: 7 489 сырых JSON и 6 083 каталога картинок на 966
живых документов, ~46 ГБ лишнего.

Сирота — файл, чей doc_id нет ни в `documents`, ни в
`documents_snapshot_archive` (вторую проверку снимает `--ignore-archive`:
архивные строки можно вернуть, поэтому по умолчанию их файлы не трогаются).
Защиты:
- по умолчанию только список (dry-run); `--apply` удаляет через провайдер
  хранилища (`delete_file` / `delete_prefix`);
- файлы моложе `--older-than-days` (по умолчанию 7) не трогаются: разбор,
  который ещё идёт или только записал результат, не задевается;
- 0 живых документов в БД — отказ (не та база, пустая выборка, сбой);
- имена не вида `doc-<32 hex>` не считаются сиротами;
- перед удалением список живых doc_id перечитывается.

Запуск в контейнере ingest_api (те же настройки, что у сервиса):

    python tools/purge_artifact_orphans.py                    # сводка
    python tools/purge_artifact_orphans.py --list out.jsonl   # и список в файл
    python tools/purge_artifact_orphans.py --apply            # удалить
"""

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARCHIVE_TABLE = "documents_snapshot_archive"
DOC_ID_RE = re.compile(r"^doc-[0-9a-f]{32}$")
DAY = 86400.0


@dataclass
class Orphan:
    kind: str        # raw_parse | assets
    doc_id: str
    uri: str         # путь для провайдера хранилища
    files: int
    bytes: int
    mtime: float     # самый свежий файл


def _newest_and_size(path: Path):
    """Свежайшее время изменения, число и размер файлов под каталогом."""
    newest, count, size = path.stat().st_mtime, 0, 0
    for item in path.rglob("*"):
        try:
            stat = item.stat()
        except OSError:
            continue
        newest = max(newest, stat.st_mtime)
        if item.is_file():
            count += 1
            size += stat.st_size
    return newest, count, size


def find_artifact_orphans(
    root: Path, keep_ids: Set[str], *, raw_prefix: str, assets_prefix: str,
    older_than_days: float, now: Optional[float] = None,
) -> List[Orphan]:
    """Сироты под `root`: сырой JSON и каталоги картинок без строки в БД."""
    cutoff = (time.time() if now is None else now) - older_than_days * DAY
    orphans: List[Orphan] = []
    raw_dir = root / raw_prefix.strip("/")
    if raw_dir.is_dir():
        for item in sorted(raw_dir.glob("*.json")):
            doc_id = item.stem
            if not item.is_file() or not DOC_ID_RE.match(doc_id) or doc_id in keep_ids:
                continue
            stat = item.stat()
            if stat.st_mtime > cutoff:
                continue
            orphans.append(Orphan("raw_parse", doc_id,
                                  f"{raw_prefix.strip('/')}/{item.name}",
                                  1, stat.st_size, stat.st_mtime))
    assets_dir = root / assets_prefix.strip("/")
    if assets_dir.is_dir():
        for item in sorted(assets_dir.iterdir()):
            doc_id = item.name
            if not item.is_dir() or not DOC_ID_RE.match(doc_id) or doc_id in keep_ids:
                continue
            newest, count, size = _newest_and_size(item)
            if newest > cutoff:
                continue
            orphans.append(Orphan("assets", doc_id,
                                  f"{assets_prefix.strip('/')}/{doc_id}/",
                                  count, size, newest))
    return orphans


def summarize(orphans: Iterable[Orphan]) -> dict:
    summary = {"raw_parse": {"items": 0, "bytes": 0}, "assets": {"items": 0, "bytes": 0}}
    for one in orphans:
        summary[one.kind]["items"] += 1
        summary[one.kind]["bytes"] += one.bytes
    return summary


def apply_deletion(storage, orphans: Iterable[Orphan], live_ids: Set[str]) -> dict:
    """Удалить через провайдер; doc_id, ставший живым после списка, пропустить."""
    result = {"deleted": 0, "skipped_live": 0, "failed": []}
    for one in orphans:
        if one.doc_id in live_ids:
            result["skipped_live"] += 1
            continue
        try:
            if one.kind == "assets":
                storage.delete_prefix(one.uri)
            else:
                storage.delete_file(one.uri)
            result["deleted"] += 1
        except Exception as exc:  # noqa: BLE001 — одна ошибка не останавливает уборку
            result["failed"].append({"uri": one.uri, "error": type(exc).__name__})
    return result


def local_root(storage) -> Path:
    """
    Каталог тома, где лежат производные файлы. Листинга у провайдера нет,
    поэтому обходим ФС; провайдер без локального тома (S3 на запись) — отказ.
    """
    from core.providers.storage import LocalStorageProvider, ReadThroughS3Provider

    if isinstance(storage, ReadThroughS3Provider):
        storage = storage.local
    if isinstance(storage, LocalStorageProvider):
        return storage.base_path
    raise SystemExit(f"Провайдер {type(storage).__name__} без локального тома: не поддерживается")


def load_ids(session, *, with_archive: bool) -> Set[str]:
    """doc_id живых документов (и архива снимков, если таблица есть)."""
    from sqlalchemy import inspect, text

    ids = {row[0] for row in session.execute(text("SELECT id FROM documents"))}
    if with_archive and inspect(session.get_bind()).has_table(ARCHIVE_TABLE):
        ids |= {row[0] for row in session.execute(text(f"SELECT id FROM {ARCHIVE_TABLE}"))}
    return ids


def count_live(session) -> int:
    from sqlalchemy import text

    return int(session.execute(text("SELECT count(*) FROM documents")).scalar() or 0)


def run(
    *, session_factory: Callable, storage, root: Path, apply: bool, ignore_archive: bool,
    older_than_days: float, list_path: Optional[str] = None, now: Optional[float] = None,
    out=sys.stderr,
) -> int:
    from core.config import settings

    session = session_factory()
    try:
        live = count_live(session)
        if live == 0:
            print("В documents 0 строк: отказ (не та база или сбой выборки)", file=out)
            return 2
        keep = load_ids(session, with_archive=not ignore_archive)
    finally:
        session.close()

    orphans = find_artifact_orphans(
        root, keep, raw_prefix=settings.RAW_PARSE_S3_PREFIX,
        assets_prefix=settings.ASSETS_PREFIX, older_than_days=older_than_days, now=now,
    )
    if list_path:
        with open(list_path, "w", encoding="utf-8") as handle:
            for one in orphans:
                handle.write(json.dumps(asdict(one), ensure_ascii=False) + "\n")
    summary = summarize(orphans)
    print(json.dumps({
        "live_documents": live, "kept_ids": len(keep), "archive_checked": not ignore_archive,
        "older_than_days": older_than_days, "orphans": summary,
    }, ensure_ascii=False), file=out)
    if not apply:
        if orphans:
            print("Dry-run: ничего не удалено, для удаления — --apply", file=out)
        return 0

    # Список живых перечитывается: за время обхода тома строка могла появиться.
    session = session_factory()
    try:
        fresh = load_ids(session, with_archive=not ignore_archive)
    finally:
        session.close()
    result = apply_deletion(storage, orphans, fresh)
    print(json.dumps({"deleted": result["deleted"], "skipped_live": result["skipped_live"],
                      "failed": len(result["failed"])}, ensure_ascii=False), file=out)
    for item in result["failed"][:20]:
        print(json.dumps(item, ensure_ascii=False), file=out)
    return 1 if result["failed"] else 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", action="store_true",
                        help="удалить найденных сирот (по умолчанию только сводка)")
    parser.add_argument("--ignore-archive", action="store_true",
                        help=f"не считать живыми doc_id из {ARCHIVE_TABLE}")
    parser.add_argument("--older-than-days", type=float, default=7.0,
                        help="трогать только файлы старше N дней (по умолчанию 7)")
    parser.add_argument("--list", dest="list_path", default=None,
                        help="записать найденных сирот в файл JSONL")
    args = parser.parse_args(argv)
    if args.older_than_days < 1:
        parser.error("--older-than-days меньше 1 дня: можно задеть идущий разбор")

    from core.db.session import SessionLocal
    from core.providers.storage import StorageProviderFactory

    storage = StorageProviderFactory.default()
    return run(
        session_factory=SessionLocal, storage=storage, root=local_root(storage),
        apply=args.apply, ignore_archive=args.ignore_archive,
        older_than_days=args.older_than_days, list_path=args.list_path,
    )


if __name__ == "__main__":
    sys.exit(main())
