"""
Отчёт по маршруту текстового слоя (`LADDER_TEXT_LAYER_ROUTE`) на папке PDF.

Только чтение: файлы не меняются, MinerU и модели не вызываются, в базу и
хранилище ничего не пишется. Флаг включается лишь в памяти процесса, чтобы
классификация посчитала маршрут так же, как посчитает разбор.

Для каждого документа — решение по каждой странице и его причина
(`text_layer_route.analyse_page`); итог — доли страниц по слою и в MinerU и
число страниц с признаками чертежа, ушедших по слою. Итог дан дважды: для
маршрута документа целиком (`LADDER_TEXT_LAYER_ROUTE`) и для постраничного
(`page_route`, `LADDER_PAGE_ROUTE`) — с числом сбереженных страниц MinerU. Последнее обязано быть
нулём: иначе скрипт выходит с кодом 2.

Признаки чертежа для этой проверки пересчитываются здесь по сигналам
страницы, независимо от ветки решения: сильный порог любого признака,
картинка выше порогов, лист крупнее A3 или прежний детектор чертежей при
любом слабом признаке. Текстовые страницы со слабыми признаками (текст
преобладает) выводятся отдельно — их стоит просмотреть глазами.

С `--compare-mineru-dir` для документов, идущих по слою, считается потеря
слов против готового ответа MinerU: `<имя>.md` или `<имя>.json` (ответ
`/file_parse` с `md_content` или `content_list`). Потеря — доля слов MinerU
(по счёту, без регистра), которых нет в разборе уровня 2.

Запуск в контейнере Normalizer (только зависимости репозитория):

    python tools/textlayer_route_report.py /data/pdfs --out /tmp/route.json
    python tools/textlayer_route_report.py --list files.txt --out /tmp/route.json \\
        --compare-mineru-dir /data/mineru
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import settings  # noqa: E402
from core.ladder import text_layer_route as route  # noqa: E402
from core.ladder.context import DocumentContext  # noqa: E402

_WORD = re.compile(r"\w{2,}", re.UNICODE)
_TAG = re.compile(r"<[^>]+>")


class _NoStorage:
    """Контекст читает байты из памяти; хранилище не нужно и не трогается."""

    def read_bytes(self, uri: str) -> bytes:  # pragma: no cover
        raise RuntimeError("хранилище в отчёте не используется")


def _files(paths: Iterable[str], list_file: Optional[str]) -> List[Path]:
    found: List[Path] = []
    if list_file:
        for line in Path(list_file).read_text(encoding="utf-8").splitlines():
            if line.strip():
                found.append(Path(line.strip()))
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            found.extend(sorted(p for p in path.rglob("*") if p.suffix.lower() == ".pdf"))
        else:
            found.append(path)
    return found


def drawing_signal(page: Dict[str, Any]) -> bool:
    """Независимая проверка: есть ли у страницы признаки, при которых слой недопустим."""
    s = page.get("signals") or {}
    # Те же признаки и пороги, что у маршрута (`drawing_signal_names`).
    strong = bool(route.drawing_signal_names(s)[0])
    image = ((s.get("image_share") or 0) >= settings.LADDER_TEXT_LAYER_ROUTE_IMAGE_SHARE
             or (s.get("image_px") or 0) >= settings.LADDER_TEXT_LAYER_ROUTE_IMAGE_PX)
    size = max(s.get("size_pt") or [0]) > route._MAX_PAGE_SIDE_PT
    old_detector = s.get("drawing_score") is not None and bool(s.get("weak"))
    return strong or image or size or old_detector


def _words(text: str) -> collections.Counter:
    return collections.Counter(w.lower() for w in _WORD.findall(_TAG.sub(" ", text or "")))


def _mineru_text(folder: Path, stem: str) -> Optional[str]:
    md = folder / f"{stem}.md"
    if md.exists():
        return md.read_text(encoding="utf-8", errors="replace")
    js = folder / f"{stem}.json"
    if not js.exists():
        return None
    data = json.loads(js.read_text(encoding="utf-8", errors="replace"))
    results = data.get("results") if isinstance(data, dict) else None
    if isinstance(results, dict) and results:
        data = results.get(stem) or next(iter(results.values()))
    if isinstance(data, dict) and data.get("md_content"):
        return data["md_content"]
    items = data.get("content_list") if isinstance(data, dict) else data
    if isinstance(items, str):
        items = json.loads(items)
    if isinstance(items, list):
        return " ".join(str(i.get("text") or i.get("table_body") or "") for i in items if isinstance(i, dict))
    return None


def _our_text(context: DocumentContext) -> str:
    from core.ladder.strategies.native_text import PdfTextLayerStrategy

    result = PdfTextLayerStrategy().run(context)
    parts = []
    for block in result.blocks:
        if block.table_data:
            rows = [block.table_data.get("headers") or []] + list(block.table_data.get("rows") or [])
            parts.extend(str(cell) for row in rows for cell in row)
        parts.append(block.text or "")
    return " ".join(parts)


@contextlib.contextmanager
def _page_route_on():
    previous = settings.LADDER_PAGE_ROUTE
    settings.LADDER_PAGE_ROUTE = True
    try:
        yield
    finally:
        settings.LADDER_PAGE_ROUTE = previous


def report_one(path: Path, mineru_dir: Optional[Path]) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"file": str(path)}
    try:
        data = path.read_bytes()
        context = DocumentContext(uri=str(path), file_type="pdf", data=data, storage=_NoStorage())
        classification = context.classification
        verdict = route.verdict(context)
        # Постраничные решения есть и у документа, который отсеян по жанру:
        # разбор страниц считает уже классификация.
        pages = verdict.pages
        if not pages and classification.source == "vector_text":
            pages = route.analyse(context, context.drawing_verdicts).pages
        entry.update({
            "source": classification.source,
            "genre": classification.genre,
            "eligible": verdict.eligible,
            "reason": verdict.reason,
            "pages": [p.as_dict() for p in pages],
        })
        # Постраничный маршрут: второй разбор тем же кодом маршрута, с
        # включённым LADDER_PAGE_ROUTE, на свежем контексте.
        if classification.source == "vector_text":
            with _page_route_on():
                paged = DocumentContext(uri=str(path), file_type="pdf", data=data, storage=_NoStorage())
                if paged.classification.source == "vector_text":
                    entry["page_route_pages"] = [
                        p.as_dict() for p in route.analyse(paged, paged.drawing_verdicts).pages]
        if not verdict.pages:
            # Документ отсеян до постраничного разбора (скан, чертёж и т. п.):
            # все его страницы идут в MinerU.
            entry["page_count"] = context.source_page_count or 0
        if mineru_dir is not None and verdict.eligible:
            reference = _mineru_text(mineru_dir, path.stem)
            if reference is not None:
                ref, ours = _words(reference), _words(_our_text(context))
                total = sum(ref.values())
                lost = sum((ref - ours).values())
                entry["word_loss_vs_mineru"] = round(lost / total, 4) if total else 0.0
    except Exception as exc:  # noqa: BLE001 — один файл не роняет отчёт
        entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return entry


def summarise(documents: List[Dict[str, Any]]) -> Dict[str, Any]:
    pages_text = pages_mineru = pages_blank = 0
    unsafe: List[Dict[str, Any]] = []
    weak: List[Dict[str, Any]] = []
    reasons: collections.Counter = collections.Counter()
    losses = []
    for doc in documents:
        if "error" in doc:
            continue
        if not doc.get("pages"):
            pages_mineru += doc.get("page_count", 0)
            reasons[doc.get("reason") or ""] += 1
            continue
        for page in doc["pages"]:
            # Документ не по слою — все его страницы фактически в MinerU.
            routed_text = doc["eligible"] and page["route"] == route.ROUTE_TEXT
            if routed_text:
                pages_text += 1
                if drawing_signal(page):
                    unsafe.append({"file": doc["file"], "page": page["page"]})
                if (page.get("signals") or {}).get("weak"):
                    weak.append({"file": doc["file"], "page": page["page"],
                                 "weak": page["signals"]["weak"]})
            elif doc["eligible"] and page["route"] == route.ROUTE_BLANK:
                pages_blank += 1
            else:
                pages_mineru += 1
            if page["route"] == route.ROUTE_MINERU:
                reasons[re.sub(r":.*", "", page["reason"])] += 1
        if "word_loss_vs_mineru" in doc:
            losses.append(doc["word_loss_vs_mineru"])
    total = pages_text + pages_mineru + pages_blank
    page_route = _page_route_totals(documents)
    return {
        "documents": len(documents),
        "errors": sum(1 for d in documents if "error" in d),
        "documents_text_layer": sum(1 for d in documents if d.get("eligible")),
        "pages_total": total,
        "pages_text_layer": pages_text,
        "pages_blank": pages_blank,
        "pages_mineru": pages_mineru,
        "share_pages_text_layer": round(pages_text / total, 4) if total else 0.0,
        "share_pages_mineru": round(pages_mineru / total, 4) if total else 0.0,
        "drawing_signal_pages_routed_text": len(unsafe),
        "drawing_signal_pages_routed_text_list": unsafe,
        "weak_signal_text_pages": weak,
        "mineru_page_reasons": dict(reasons.most_common()),
        # Постраничный маршрут (LADDER_PAGE_ROUTE): та же разметка страниц,
        # но страница идёт своим путём, а не путём всего документа.
        "page_route": page_route,
        "word_loss_vs_mineru": {
            "documents": len(losses),
            "mean": round(sum(losses) / len(losses), 4) if losses else None,
            "max": max(losses) if losses else None,
        },
    }


def _page_route_totals(documents: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Доли страниц при постраничном маршруте и сколько страниц MinerU сбережено."""
    from core.ladder.page_route import reason_code

    text = blank = mineru = 0
    unsafe: List[Dict[str, Any]] = []
    reasons: collections.Counter = collections.Counter()
    doc_reasons: collections.Counter = collections.Counter()
    kept: collections.Counter = collections.Counter()
    for doc in documents:
        if "error" in doc:
            continue
        pages = doc.get("page_route_pages")
        if not pages:
            count = len(doc.get("pages") or []) or doc.get("page_count", 0)
            mineru += count
            reasons["whole_document"] += count
            doc_reasons["whole_document"] += 1
            continue
        codes = set()
        for page in pages:
            signals = page.get("signals") or {}
            if page["route"] == route.ROUTE_TEXT:
                text += 1
                # Страницы, оставленные по слою правилами картинок.
                if signals.get("images_repeated"):
                    kept["repeated_image"] += 1
                if signals.get("stamp_ocr") == "ok":
                    kept["stamp_ocr"] += 1
                # Та же проверка, по которой решает маршрут (`page_route_unsafe`).
                if route.page_route_unsafe(page.get("signals") or {}):
                    unsafe.append({"file": doc["file"], "page": page["page"]})
            elif page["route"] == route.ROUTE_BLANK:
                blank += 1
            else:
                mineru += 1
                code = reason_code(page.get("reason") or "")
                reasons[code] += 1
                codes.add(code)
        doc_reasons.update(codes)
    total = text + blank + mineru
    doc_level_mineru = sum(
        len(d["pages"]) if d.get("pages") and not d.get("eligible") else d.get("page_count", 0)
        for d in documents if "error" not in d and not d.get("eligible")
    )
    return {
        "pages_text_layer": text,
        "pages_blank": blank,
        "pages_mineru": mineru,
        "share_text_layer": round(text / total, 4) if total else 0.0,
        "share_mineru": round(mineru / total, 4) if total else 0.0,
        "mineru_pages_saved_vs_document_route": doc_level_mineru - mineru,
        "mineru_reasons": dict(reasons.most_common()),
        # Документы, у которых есть хотя бы одна страница с этой причиной.
        "mineru_reasons_documents": dict(doc_reasons.most_common()),
        "pages_kept_repeated_image": kept["repeated_image"],
        "pages_kept_stamp_ocr": kept["stamp_ocr"],
        "drawing_signal_pages_routed_text": len(unsafe),
        "drawing_signal_pages_routed_text_list": unsafe,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="*", help="PDF-файлы или папки (рекурсивно)")
    parser.add_argument("--list", dest="list_file", help="файл со списком путей, по одному в строке")
    parser.add_argument("--out", required=True, help="куда записать JSON")
    parser.add_argument("--compare-mineru-dir", help="папка с ответами MinerU: <имя>.md или <имя>.json")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)
    settings.LADDER_TEXT_LAYER_ROUTE = True
    # Разбор страниц не зависит от окружения: постраничный маршрут считается
    # из тех же решений в `_page_route_totals`.
    settings.LADDER_PAGE_ROUTE = False
    files = _files(args.paths, args.list_file)
    if not files:
        parser.error("нет ни одного PDF")
    mineru_dir = Path(args.compare_mineru_dir) if args.compare_mineru_dir else None
    documents = [report_one(path, mineru_dir) for path in files]
    totals = summarise(documents)
    Path(args.out).write_text(
        json.dumps({"totals": totals, "documents": documents}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    printable = {k: v for k, v in totals.items()
                 if k not in ("drawing_signal_pages_routed_text_list", "weak_signal_text_pages")}
    printable["weak_signal_text_pages"] = len(totals["weak_signal_text_pages"])
    printable["page_route"] = {k: v for k, v in totals["page_route"].items()
                               if k != "drawing_signal_pages_routed_text_list"}
    print(json.dumps(printable, ensure_ascii=False, indent=1))
    unsafe = (totals["drawing_signal_pages_routed_text_list"]
              + totals["page_route"]["drawing_signal_pages_routed_text_list"])
    if unsafe:
        print(f"ОШИБКА: страницы с признаками чертежа ушли по слою: {unsafe[:20]}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
