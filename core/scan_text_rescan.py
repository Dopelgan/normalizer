"""
Страница плохого скана перечитывается моделью, а не распознаванием
(`DRAWING_RESCAN_POOR_OCR_PAGES`).

Зачем. На скане чертежа обычное распознавание читает чертёжный шрифт ГОСТ
вперемешку с латиницей, и в индекс уезжает испорченное требование:
«Гайки поз, 6 затянуть 00 упора дез применения инструмента» вместо «затянуть
до упора без применения инструмента». Проверено на тех же документах: лист,
который прочитала модель проходом «весь текст листа», выходит чистым, а
соседний лист того же файла, оставшийся за распознаванием, — испорченным.
Значит, бумага читаемая, и портит её именно путь распознавания.

Что делается. Страница, у которой распознавание само себе ставит низкую
оценку или у которой текст несёт признак путаницы алфавитов, уходит в тот
же проход «весь текст листа», которым уже читаются листы при
`DRAWING_IMAGE_FULL_READ` и `DRAWING_PDF_FULL_READ`; её абзацы правятся
текстом модели существующим шагом `core/drawing_transcript.py`. Новой ветки
нет: меняется только то, какие страницы попадают в этот проход.

Признак выбран измеримый, по самой странице, а не по списку файлов:

* оценка страницы — средняя уверенность записей распознавания, взвешенная
  по числу символов: короткая подпись с уверенностью 0,9 не перевешивает
  абзац требований с 0,5;
* признак путаницы алфавитов — доля слов, в которых кириллица и латиница
  стоят рядом («Mapxupobame», «wmyyepax», «Россиц» рядом с «AI»), и слов,
  целиком набранных латиницей, на странице, где язык — русский. Верно
  прочитанная латиница («IP 67», «For NPP», «M8», «Ra 1,6») словом не
  считается: слово — это буквы без цифр, от трёх знаков.

Любого из двух признаков достаточно: порча бывает и при высокой оценке
распознавания, а низкая оценка бывает и без порчи (бледный лист).

Чего здесь нет. Ни одного имени файла и ни одного образца порчи: порог —
свойство страницы, поэтому незнакомый скан проходит его так же, как
знакомый.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, NamedTuple, Sequence

# Записи распознавания: их текст и оценку модуль и оценивает.
OCR_METHODS = ("ocr_layer", "mineru_ocr", "tesseract")

# Слово: только буквы, от трёх знаков. Короче — обрывок, с цифрой — код.
_WORD = re.compile(r"[A-Za-zА-Яа-яЁё]{3,}")
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_LATIN = re.compile(r"[A-Za-z]")
# Страница считается русской с такой долей кириллицы среди букв.
_RUSSIAN_SHARE = 0.6
# Страница короче этого не оценивается: на двух словах доли ничего не значат.
_MIN_CHARS = 60


# Пометка фрагмента, чья уверенность не измерена движком (VLM-бэкенд MinerU
# оценок не отдаёт): `confidence` такого фрагмента — оценка по виду текста.
CONFIDENCE_UNKNOWN = "CONFIDENCE_UNKNOWN"
# Потолок оценки по тексту: вид текста — не прочтение с баллом, и выдавать
# его за идеальную уверенность нельзя.
UNKNOWN_CONFIDENCE_CAP = 0.9
# Оценка, когда текста нет вовсе (картинка): судить не по чему.
UNKNOWN_NO_TEXT_CONFIDENCE = 0.5
# Доля испорченных слов: до первой оценка — потолок, на второй — ноль.
_BAD_TOLERATED = 0.05
_BAD_FULL = 0.3
# Знак, которого в документе не бывает: не буква, не цифра, не пробел и не
# обычная пунктуация, математика или типографика (U+FFFD, управляющие, …).
_ODD_CHAR = re.compile(
    r"[^\w\s.,;:!?()\[\]{}«»„“”\"'’`\-‐–—/\\+=*%№°<>|#&@^~$±×÷·…§©®™≤≥≈≠∅⌀]"
)


class PageText(NamedTuple):
    """Запись распознавания страницы: оценка, текст и известна ли оценка."""

    confidence: float
    text: str
    known: bool = True


@dataclass
class Verdict:
    """Решение по странице и признаки, по которым оно вынесено."""

    rescan: bool = False
    score: float = 1.0
    mixed_share: float = 0.0
    chars: int = 0
    reasons: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {"rescan": self.rescan, "score": round(self.score, 3),
                "mixed_share": round(self.mixed_share, 3),
                "chars": self.chars, "reasons": list(self.reasons)}


def corruption_share(text: str) -> float:
    """Доля слов с путаницей алфавитов среди слов страницы."""
    words = _WORD.findall(text)
    if not words:
        return 0.0
    cyrillic = len(_CYRILLIC.findall(text))
    latin = len(_LATIN.findall(text))
    russian = bool(cyrillic + latin) and cyrillic / (cyrillic + latin) >= _RUSSIAN_SHARE
    bad = 0
    for word in words:
        has_cyrillic = bool(_CYRILLIC.search(word))
        has_latin = bool(_LATIN.search(word))
        if has_cyrillic and has_latin:
            bad += 1
        elif has_latin and russian:
            # Русская страница, слово целиком латиницей: либо чужое слово,
            # либо прочитанное не тем алфавитом. На русском чертеже второе
            # встречается несравнимо чаще.
            bad += 1
    return bad / len(words)


def text_confidence(text: str) -> float:
    """
    Оценка уверенности по виду текста — для блоков, у которых движок
    оценки не отдал. Признаки порчи: путаница алфавитов
    (`corruption_share`), мусорные токены повёрнутого текста
    (`block_cleanup.junk_share`) и знаки, которых в документе не бывает.
    Чистый текст получает потолок `UNKNOWN_CONFIDENCE_CAP`, не единицу;
    с ростом доли порчи оценка линейно падает до нуля. Короче `_MIN_CHARS`
    судить не по чему — потолок; текста нет — `UNKNOWN_NO_TEXT_CONFIDENCE`.
    """
    # Ленивый импорт: пакет core.providers при загрузке тянет
    # chunking_strategy, который сам зовёт эту функцию.
    from core.providers.block_cleanup import junk_share

    clean = (text or "").strip()
    if not clean:
        return UNKNOWN_NO_TEXT_CONFIDENCE
    if len(clean) < _MIN_CHARS:
        return UNKNOWN_CONFIDENCE_CAP
    visible = [ch for ch in clean if not ch.isspace()]
    odd = len(_ODD_CHAR.findall(clean)) / max(1, len(visible))
    bad = max(corruption_share(clean), junk_share(clean), min(1.0, 3 * odd))
    share = (_BAD_FULL - bad) / (_BAD_FULL - _BAD_TOLERATED)
    return round(UNKNOWN_CONFIDENCE_CAP * max(0.0, min(1.0, share)), 3)


def blocks_confidence(blocks: Sequence) -> float:
    """
    Оценка по тексту для группы блоков без оценки движка (текст или ячейки
    таблицы вместе): короткие блоки по одному не оцениваются, а вместе —
    да, поэтому группа меряется целиком.
    """
    from core.providers.block_cleanup import table_text

    return text_confidence("\n".join(table_text(block) for block in blocks))


def page_verdict(
    items: Sequence[PageText],
    score_threshold: float = 0.8,
    mixed_threshold: float = 0.12,
) -> Verdict:
    """Нужно ли перечитать страницу моделью, и почему."""
    texts = [item.text or "" for item in items]
    chars = sum(len(text.strip()) for text in texts)
    verdict = Verdict(chars=chars)
    if chars < _MIN_CHARS:
        return verdict
    # Записи без оценки движка (VLM) не считаются уверенными: им ставится
    # оценка по виду их общего текста на странице — по отдельной короткой
    # записи судить не по чему.
    unknown = [item.text or "" for item in items if not item.known]
    estimate = text_confidence("\n".join(unknown)) if unknown else 0.0
    weight = sum(max(len((item.text or "").strip()), 1) for item in items)
    verdict.score = sum(
        (item.confidence if item.known else estimate)
        * max(len((item.text or "").strip()), 1) for item in items
    ) / weight
    verdict.mixed_share = corruption_share("\n".join(texts))
    if verdict.score < score_threshold:
        verdict.reasons.append("ocr_score")
    if verdict.mixed_share > mixed_threshold:
        verdict.reasons.append("script_mix")
    verdict.rescan = bool(verdict.reasons)
    return verdict


def poor_pages(
    fragments: Iterable,
    score_threshold: float = 0.8,
    mixed_threshold: float = 0.12,
) -> Dict[int, Verdict]:
    """Страницы документа, которые стоит перечитать моделью."""
    pages: Dict[int, List[PageText]] = {}
    for fragment in fragments:
        if fragment.type != "text" or fragment.position is None:
            continue
        if fragment.provenance.method not in OCR_METHODS:
            continue
        pages.setdefault(int(fragment.position.page), []).append(
            PageText(float(fragment.confidence or 0.0), fragment.content.text or "",
                     CONFIDENCE_UNKNOWN not in (fragment.warnings or []))
        )
    verdicts = {}
    for page, items in sorted(pages.items()):
        verdict = page_verdict(items, score_threshold, mixed_threshold)
        if verdict.rescan:
            verdicts[page] = verdict
    return verdicts
