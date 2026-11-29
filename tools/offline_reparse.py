"""
Офлайн-переразбор документов без записи в базу и хранилище прода: результат — событие
Normalizer → RAG в файле, по файлу на документ.

    python -m tools.offline_reparse --list docs.tsv --out /out/reparse --artifacts /out/artifacts \\
        [--set DRAWING_REGION_CROPS=true,DRAWING_STAMP_BEST_FIT=true,DRAWING_LEXICON_WELD_WIRE=true]

`docs.tsv`: строка на документ — `s3_fileid<TAB>cluster_id` (как в
`platform_parser_ingest_queue` RAG). Выход: `<out>/<doc_id>.json` вида
`{"s3_fileid", "cluster_id", "parser_payload"}`, где `parser_payload` — `ResultsResponse`
в том виде, в каком его публикует `ingest/tasks.py::finalize` (один документ). Это вход
`scripts/build_index_generation.py dense --payload-dir` в RAG.

Путь разбора тот же, что у задачи `process_document`: поиск файла, лестница разбора,
`TextNormalizer`, ветка чертежей (`DrawingProcessor.enrich_fragments`,
`drawing_route.settle`), разметка частей, `finalize_fragments`, качество и полнота, ответ по
файлу. Отличия — только в побочных эффектах:

* S3 — только чтение; всё, что разбор пишет (картинки вырезок, артефакты), уходит в
  `--artifacts`, а не в общий том артефактов прода; URI те же, что у прода;
* база Normalizer только читается (метаданные документа для `document_metadata`), строки
  фрагментов и `extra_data` не пишутся; сырой результат парсера не сохраняется;
* результат не публикуется в очередь и не кладётся в Redis.

Уже готовый документ (файл есть в `--out`) пропускается: прогон возобновляется. Ошибка
одного документа не останавливает прогон: она пишется в `<out>/errors.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Tuple

logger = logging.getLogger("offline_reparse")


def _coerce(value: str) -> Any:
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    for kind in (int, float):
        try:
            return kind(value)
        except ValueError:
            pass
    return value


def apply_settings(pairs: str) -> Dict[str, Any]:
    from core.config import settings

    applied = {}
    for pair in filter(None, (p.strip() for p in pairs.split(","))):
        name, _, value = pair.partition("=")
        if not hasattr(settings, name.strip()):
            raise SystemExit(f"unknown setting {name!r}")
        applied[name.strip()] = _coerce(value.strip())
        setattr(settings, name.strip(), applied[name.strip()])
    return applied


def read_list(path: str) -> List[Tuple[str, str]]:
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        s3_fileid, _, cluster_id = line.partition("\t")
        rows.append((s3_fileid.strip(), cluster_id.strip()))
    return rows


def offline_storage(artifacts: str):
    """S3 на чтение, запись и чтение своего — в каталоге `artifacts`."""
    from core.providers.storage import (
        LocalStorageProvider, ReadThroughS3Provider, S3StorageProvider, StorageProviderFactory,
    )
    from core.config import settings

    os.makedirs(artifacts, exist_ok=True)
    local = LocalStorageProvider(artifacts)
    if settings.STORAGE_TYPE.lower() == "s3":
        return ReadThroughS3Provider(remote=S3StorageProvider(), local=local)
    # Без S3 (разработка) — исходники читаются из обычного хранилища, запись — в каталог.
    return ReadThroughS3Provider(remote=StorageProviderFactory.default(), local=local)


def stored_metadata(doc_id: str, located_uri: str):
    """`document_metadata` из базы Normalizer (только чтение); нет строки — по месту."""
    from core.db.session import SessionLocal
    from core.mappers import document_to_metadata
    from core.models.contract import DocumentMetadata
    from core.repositories import DocumentRepository
    from datetime import datetime, timezone

    session = SessionLocal()
    try:
        document = DocumentRepository(session).get(doc_id)
        if document is not None:
            return document_to_metadata(document)
    except Exception as exc:  # noqa: BLE001 — без базы метаданные строятся по месту
        logger.warning("Метаданные %s из базы не прочитаны: %s", doc_id, exc)
    finally:
        session.rollback()
        session.close()
    return DocumentMetadata(doc_id=doc_id, doc_version=None, language="ru", source_path=located_uri,
                            updated_at=datetime.now(timezone.utc), status="indexed")


def reparse(s3_fileid: str, storage) -> Dict[str, Any]:
    """Один документ тем же путём, что `process_document`, без записи; -> DocumentResult (dict)."""
    from core import deadline, document_parts
    from core.config import settings
    from core.contract_finalize import finalize_fragments, normalized_content_hash
    from core.drawing_processor import DrawingProcessor
    from core.drawing_quality import document_quality
    from core.ladder import drawing_route
    from core.models.contract import DocumentResult
    from core.normalizer import TextNormalizer
    from core.processing_contract import PROCESSING_PROFILE_VERSION
    from core.providers.document_parser_factory import DocumentParserFactory
    from core.providers.file_locator import FileLocator
    from core import filetypes
    from ingest.tasks import (
        build_warnings, compute_file_hash, generate_doc_id, mark_unread_pages, mark_unread_sheets,
        original_name, page_report, skipped_sheet_pages,
    )

    doc_id = generate_doc_id(s3_fileid)
    with deadline.scope(settings.PARSE_TASK_SOFT_TIME_LIMIT - settings.PARSE_DEADLINE_RESERVE):
        located = FileLocator(storage).locate(s3_fileid)
        source_name = original_name(s3_fileid, storage, located.uri)
        metadata: Dict[str, Any] = {
            "doc_id": doc_id, "s3_fileid": s3_fileid, "source_path": located.uri,
            "file_type": located.file_type, "language": settings.DEFAULT_LANGUAGE,
            "asset_prefix": f"{settings.ASSETS_PREFIX.rstrip('/')}/{doc_id}/",
        }
        parser = DocumentParserFactory.get_parser(storage)
        parse_result = parser.parse(located.uri, located.file_type, dict(metadata))
        metadata["source_kind"] = parse_result.source_kind
        metadata["classification"] = (parse_result.ladder or {}).get("classification") or {}
        normalizer = TextNormalizer()
        fragments, _flags = normalizer.normalize_with_flags(parse_result, metadata)
        fragments = DrawingProcessor(storage).enrich_fragments(fragments, metadata)
        fragments, _restored = drawing_route.settle(fragments, parse_result, metadata, normalizer)
        fragments = document_parts.apply(fragments)
        fragments, _id_map = finalize_fragments(fragments, doc_id, s3_fileid, source_name=source_name)

    file_hash = compute_file_hash(storage, located.uri)
    report = page_report(parse_result)
    warnings = build_warnings(parse_result, report["failed_pages"])
    review_required, drawing_warnings = document_quality(fragments)
    if (metadata["classification"].get("genre") == "drawing"
            and not any(f.type == "drawing" for f in fragments)):
        review_required = True
        drawing_warnings.append("DRAWING_NOT_RECOGNIZED")
    if drawing_route.lost(parse_result):
        review_required = True
        drawing_warnings.append(drawing_route.WARNING_THIN)
    elif drawing_route.thinner_kept(parse_result):
        review_required = True
        drawing_warnings.append(drawing_route.WARNING_THIN_KEPT)
    warnings = list(dict.fromkeys(warnings + drawing_warnings))
    mark_unread_pages(fragments, parse_result.unread_text_pages)
    unread_sheets = skipped_sheet_pages(fragments)
    if unread_sheets:
        mark_unread_sheets(fragments, unread_sheets)
    text_incomplete = bool(review_required or report["failed_pages"] or report["coverage_unknown"]
                           or parse_result.unread_text_pages)
    if settings.LADDER_STRUCTURE_OVER_LENGTH:
        review_required = False
    document_status = "partial" if text_incomplete else "completed"
    return DocumentResult(
        s3_fileid=s3_fileid,
        status=document_status,
        content_hash=f"sha256:{file_hash}" if file_hash else None,
        normalized_content_hash=normalized_content_hash(fragments),
        mime_type=filetypes.mime_for(located.file_type),
        pages=report["pages"],
        processed_pages=report["processed_pages"],
        failed_pages=report["failed_pages"],
        unknown_pages=report["unknown_pages"],
        document_metadata=stored_metadata(doc_id, located.uri),
        fragments=fragments,
        warnings=warnings,
        processing_profile_version=PROCESSING_PROFILE_VERSION,
        review_required=review_required,
        text_incomplete=text_incomplete,
        unread_text_pages=parse_result.unread_text_pages,
        build_fingerprint=None,
    ).model_dump(mode="json")


def envelope(document: Dict[str, Any], doc_id: str, operation: str) -> Dict[str, Any]:
    """`ResultsResponse` фонового разбора с одним документом — как его публикует finalize."""
    from core.models.contract import DocumentResult, ResultsResponse

    status = document.get("status") or "completed"
    return ResultsResponse(
        request_id=f"offline-{doc_id}", event_id=f"offline-reparse-{doc_id}",
        operation=operation, status=status if status in ("completed", "partial", "error") else "partial",
        documents=[DocumentResult(**document)], error=None,
    ).model_dump(mode="json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--set", default="", help="настройки прогона: NAME=value,NAME=value")
    ap.add_argument("--operation", default="update")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from ingest.tasks import generate_doc_id

    applied = apply_settings(a.set)
    logger.info("Настройки прогона: %s", applied)
    os.makedirs(a.out, exist_ok=True)
    storage = offline_storage(a.artifacts)
    rows = read_list(a.list)
    done = failed = 0
    for number, (s3_fileid, cluster_id) in enumerate(rows, 1):
        if a.limit and number > a.limit:
            break
        doc_id = generate_doc_id(s3_fileid)
        target = os.path.join(a.out, f"{doc_id}.json")
        if os.path.exists(target):
            continue
        started = time.monotonic()
        try:
            document = reparse(s3_fileid, storage)
            payload = {"s3_fileid": s3_fileid, "cluster_id": cluster_id,
                       "parser_payload": envelope(document, doc_id, a.operation),
                       "offline_settings": applied}
            tmp = target + ".tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
            os.replace(tmp, target)
            done += 1
            logger.info("[%d/%d] %s: %s, фрагментов %d, %.0f с", number, len(rows), doc_id,
                        document.get("status"), len(document.get("fragments") or []),
                        time.monotonic() - started)
        except Exception as exc:  # noqa: BLE001 — один документ не останавливает прогон
            failed += 1
            with open(os.path.join(a.out, "errors.jsonl"), "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"s3_fileid": s3_fileid, "doc_id": doc_id,
                                         "error": f"{type(exc).__name__}: {exc}"[:500],
                                         "trace": traceback.format_exc()[-2000:]},
                                        ensure_ascii=False) + "\n")
            logger.error("[%d/%d] %s: %s", number, len(rows), doc_id, exc)
    logger.info("Готово: %d документов, ошибок %d", done, failed)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
