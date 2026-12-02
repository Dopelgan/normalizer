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
import unicodedata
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
# Знаки, которых в документе не бывает: управляющие и служебные символы,
# частная область, суррогаты, неназначенные и U+FFFD. Символы (GD&T, флажки
# списков, маркеры, математика) — законное содержание технического текста.
_ODD_CATEGORIES = frozenset({"Cc", "Cf", "Co", "Cs", "Cn"})
_REPLACEMENT = "\ufffd"
# Петля повтора — одна и та же единица из 1..30 слов подряд, не меньше
# 6 раз и не меньше 24 слов, и в единице есть слово из одних букв. Повторы
# вразбивку (колонтитул на каждой странице, похожие строки таблицы, две
# одинаковые страницы) петлёй не считаются; не считаются и короткие повторы
# сетки штампа (3 графы × 4 строки), строки чисел и ячейки разметки таблицы
# — так выходило на настоящем выводе VLM.
_LOOP_MAX_UNIT = 30
_LOOP_MIN_REPEATS = 6
_LOOP_MIN_WORDS = 24
_PLAIN_WORD = re.compile(r"^[^\W\d_]{2,}$")
_TOKEN_EDGE = re.compile(r"^\W+|\W+$")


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


def _odd_share(text: str) -> float:
    visible = [ch for ch in text if not ch.isspace()]
    odd = sum(
        1 for ch in visible
        if ch == _REPLACEMENT or unicodedata.category(ch) in _ODD_CATEGORIES
    )
    return odd / max(1, len(visible))


def _mixed_token_share(text: str) -> float:
    """
    Доля слов, где кириллица и латиница стоят внутри одного слова
    («Pocсия» с латинскими P и o). Слово целиком латиницей — чисто:
    Siemens, SIMATIC, Modbus в русском тексте законны.
    """
    words = _WORD.findall(text)
    if not words:
        return 0.0
    mixed = sum(1 for w in words if _CYRILLIC.search(w) and _LATIN.search(w))
    return mixed / len(words)


def _repeat_share(text: str) -> float:
    """
    Доля слов, покрытых петлями повтора: единица из 1..`_LOOP_MAX_UNIT`
    слов, повторённая подряд, встык. Единица без слова из одних букв (ряд
    чисел, ячейки разметки таблицы) петлёй не считается.
    """
    words = [_TOKEN_EDGE.sub("", w).lower() for w in text.split()]
    words = [w for w in words if w]
    n = len(words)
    # Для каждой длины единицы — один проход: серия совпадений
    # words[j] == words[j - unit] длиной m — это повтор длиной m + unit.
    # Так время линейно и на отвергнутых сериях (петля из одних цифр).
    marked = bytearray(n)
    for unit in range(1, _LOOP_MAX_UNIT + 1):
        j = unit
        while j < n:
            if words[j] != words[j - unit]:
                j += 1
                continue
            start = j - unit
            while j < n and words[j] == words[j - unit]:
                j += 1
            repeats = (j - start) // unit
            length = repeats * unit
            if (repeats >= _LOOP_MIN_REPEATS and length >= _LOOP_MIN_WORDS
                    and any(_PLAIN_WORD.match(w) for w in words[start:start + unit])):
                marked[start:start + length] = b"" * length
    covered = sum(marked)
    return covered / n if n else 0.0


def text_confidence(text: str) -> float:
    """
    Оценка уверенности по виду текста — для блоков, у которых движок
    оценки не отдал. Признаки порчи: латиница и кириллица внутри одного
    слова, мусорные токены повёрнутого текста (`block_cleanup.junk_share`),
    служебные знаки и U+FFFD, петля повтора одного слова или оборота.
    Связная бессмыслица не ловится. Чистый текст получает потолок
    `UNKNOWN_CONFIDENCE_CAP`, не единицу; с ростом доли порчи оценка
    линейно падает до нуля. Короче `_MIN_CHARS` судить не по чему —
    потолок; текста нет — `UNKNOWN_NO_TEXT_CONFIDENCE`.
    """
    # Ленивый импорт: пакет core.providers при загрузке тянет
    # chunking_strategy, который сам зовёт эту функцию.
    from core.providers.block_cleanup import junk_share

    clean = (text or "").strip()
    if not clean:
        return UNKNOWN_NO_TEXT_CONFIDENCE
    if len(clean) < _MIN_CHARS:
        return UNKNOWN_CONFIDENCE_CAP
    bad = max(
        _mixed_token_share(clean), junk_share(clean),
        min(1.0, 3 * _odd_share(clean)), _repeat_share(clean),
    )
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
