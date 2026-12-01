"""
Правка чертёжного текста по закрытым словарям (флаг DRAWING_LEXICON_FIX).

Зачем. Есть надписи, у которых набор верных значений закрыт: фамилии
подписантов штампа, номера стандартов, слова предметной области и марки
материалов. Модель читает их с ошибками, которые на листе не видны
человеку, но ломают поиск: фамилия с одной-двумя чужими буквами («Пестрякин»
вместо «Пеструхин»), одна фамилия в двух написаниях на разных листах,
«ГОСТ 16.037-80» вместо «ГОСТ 16037-80», «Сдувка» вместо «Сдвижка». Хуже того: закорючку подписи модель читает фамилией, и в
графе «Подп. и дата» появляется человек, которого на листе нет.

Что делается.

* **Подписанты** (`DRAWING_LEXICON_SIGNERS_PATH`). Фамилия в графах
  «Разраб.», «Пров.», «Т.контр.», «Н.контр.», «Утв.» сравнивается со
  списком по взвешенному расстоянию правки: замена похожих на листе знаков
  («а»/«о», «и»/«н», «б»/«в», «Г»/«Е») дешевле обычной, цифра не
  становится другой цифрой. Фамилия ставится к ближайшей из списка, только
  если расхождение мало относительно длины и ближайшая одна с запасом.
  Иначе прочтение остаётся как было, а поле получает `unverified_signer`.
* **Подпись** — графы «Подп.», «Подп. и дата» и рукописное в графе
  подписанта. Здесь фамилию модель чаще придумывает по закорючке, поэтому
  слово, которое ни на кого из списка не похоже (или похоже на двоих), из
  значения убирается: выдуманная фамилия хуже отсутствующей.
* **Стандарты.** «ГОСТ 16.037-80» -> «ГОСТ 16037-80»: точка внутри номера
  из четырёх-пяти цифр снимается, если число до точки — не номер системы
  стандартов с точкой (ЕСКД 2.xxx, ЕСТПП 14.xxx и др.). При заданном
  `DRAWING_LEXICON_GOST_PATH` решает список: номер из списка не трогается,
  а номер не из списка правится только до номера из списка.
* **Термины и марки** (`DRAWING_LEXICON_TERMS_PATH`) — в графах штампа и
  материала: слово ставится к ближайшему термину на тех же условиях, что и
  фамилия, но не короче пяти знаков и с разницей длины не больше одного.

Прочтение до правки не теряется: каждая правка, отказ и снятая фамилия —
в `completeness_mechanisms["drawing_diagnostics"]["lexicon_fixes"]`
(`kind`, `before`, `after`, `where`). Не в `structured_payload`: оттуда
адаптер RAG выводит ключи строкой в индекс, и снятая выдуманная фамилия
вернулась бы в поиск через учёт.

Модуль на верхнем уровне импортирует только стандартную библиотеку: его
функции сравнения берёт сборщик списка подписантов
(`tools/build_signer_lexicon.py`), который запускается без пакета `core`.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

# Ключ учёта в `completeness_mechanisms["drawing_diagnostics"]`: что правлено
# и что прочитано до правки.
NOTES_KEY = "lexicon_fixes"
_DIAGNOSTICS = "drawing_diagnostics"

# Виды записей в `lexicon_fixes`.
SIGNER = "signer"            # фамилия поставлена к фамилии из списка
UNVERIFIED = "unverified"    # фамилия оставлена, но со списком не сошлась
DROPPED = "dropped"          # прочтение подписи снято: фамилии нет в списке
TERM = "term"                # слово поставлено к термину из списка
GOST = "gost"                # номер стандарта
GRADE = "grade"              # квалитет в записи неуказанных отклонений
DESIGNATION = "designation"  # точка обозначения ЕСКД, код схемы
WELD_WIRE = "weld_wire"      # марка сварочной проволоки по ГОСТ 2246-70
CLIMATE = "climate"          # климатическое исполнение в хвосте марки изделия

# ===========================================================================
# Сравнение написаний
# ===========================================================================

# Латиница, неотличимая на листе от кириллицы, сравнивается как кириллица.
_TO_CYRILLIC = str.maketrans("ABCEHKMOPTXYacekopxy", "АВСЕНКМОРТХУасекорху")

# Пары знаков, которые модель путает на чертёжном шрифте и в рукописи;
# сравнение — в строчных. Замена внутри пары стоит `_CHEAP` вместо 1.
_CONFUSED = (
    "ао", "ин", "ип", "нп", "бв", "ге", "гт", "ес", "ео", "лп", "шщ", "цщ",
    "ий", "кх", "ьъ", "ьб", "зэ", "ая", "уч", "цу", "ли", "мл", "бд",
    # Буква на месте цифры и наоборот — только для неразличимых знаков.
    "о0", "з3", "б6", "ч4",
)
_CHEAP = 0.4
_PAIRS = frozenset(frozenset(pair) for pair in _CONFUSED)
# «Бесконечная» цена: цифра не становится другой цифрой, не появляется и не
# исчезает — номер в марке или стандарте правкой не меняется никогда.
_NEVER = 1e6


def fold(word: str) -> str:
    """Написание для сравнения: кириллица, строчные, «ё» как «е»."""
    return str(word).translate(_TO_CYRILLIC).lower().replace("ё", "е")


def _sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if frozenset((a, b)) in _PAIRS:
        return _CHEAP
    if a.isdigit() or b.isdigit():
        return _NEVER
    return 1.0


def _gap_cost(char: str) -> float:
    return _NEVER if char.isdigit() else 1.0


def distance(read: str, known: str) -> float:
    """
    Взвешенное расстояние правки между прочтением и записью из списка.

    Вставка и удаление — 1, замена похожих на листе знаков — `_CHEAP`,
    прочая замена — 1; цифра не заменяется другой цифрой, не вставляется и не
    удаляется (цена `_NEVER`).
    """
    a, b = fold(read), fold(known)
    previous = [0.0]
    for char in b:
        previous.append(previous[-1] + _gap_cost(char))
    for x in a:
        current = [previous[0] + _gap_cost(x)]
        for j, y in enumerate(b, start=1):
            current.append(min(
                previous[j] + _gap_cost(x),
                current[j - 1] + _gap_cost(y),
                previous[j - 1] + _sub_cost(x, y),
            ))
        previous = current
    return previous[-1]


# Допуск расхождения: доля длины записи из списка, но не меньше одной правки.
SIGNER_RATIO = 0.3
TERM_RATIO = 0.45
# Ближайшая запись должна быть ближе второй хотя бы на столько.
MARGIN = 1.0
# Термин: не короче и с разницей длины не больше.
_TERM_MIN_CHARS = 5
_TERM_LENGTH_SLACK = 1


# Буквы, которыми различаются формы одного слова («опора»/«опоры», «устройство»/«устройства»):
# замена одной такой буквы другой — не описка распознавания, её правка по знакам не трогает.
_INFLECTION = frozenset("аеиоуыэюяйь")
# Сколько знаков может быть прочитано не так: один, в длинном слове — два.
_GLYPH_LONG_WORD = 10


def glyph_slip(read: str, known: str) -> bool:
    """
    Прочтение отличается от записи только знаками, которые модель путает на листе.

    Та же длина, все расхождения — пары из `_CONFUSED`, ни одно не меняет гласную на гласную
    и не трогает цифру. «Одойма» — описка «Обойма» (б/д); «Плита» и «Плата», «Опоры» и
    «Опора» — разные слова и формы, описками не считаются.
    """
    a, b = fold(read), fold(known)
    if len(a) != len(b) or a == b:
        return False
    differing = [(x, y) for x, y in zip(a, b) if x != y]
    if len(differing) > (2 if len(b) >= _GLYPH_LONG_WORD else 1):
        return False
    return all(frozenset(pair) in _PAIRS and not pair[0].isdigit() and not pair[1].isdigit()
               and not (pair[0] in _INFLECTION and pair[1] in _INFLECTION)
               for pair in differing)


def nearest_glyph(read: str, entries: Sequence[str]) -> Tuple[Optional[str], str]:
    """Как `nearest`, но запись подходит, только если прочтение — её описка по знакам (`glyph_slip`)."""
    folded = fold(read)
    found: List[str] = []
    for entry in entries:
        if fold(entry) == folded:
            return entry, "exact"
        if glyph_slip(read, entry):
            found.append(entry)
    if not found:
        return None, "none"
    if len({fold(entry) for entry in found}) > 1:
        return None, "ambiguous"
    return found[0], "snapped"


def limit(known: str, ratio: float) -> float:
    return max(1.0, ratio * len(fold(known)))


def nearest(read: str, entries: Sequence[str], ratio: float = SIGNER_RATIO,
            length_slack: Optional[int] = None) -> Tuple[Optional[str], str]:
    """
    Запись из списка для прочтения и исход сравнения.

    Исходы: `exact` — прочтение и есть запись (с точностью до регистра,
    «ё» и латиницы-двойника); `snapped` — одна ближайшая запись в допуске и
    с запасом `MARGIN` до второй; `ambiguous` — в допуске, но запаса нет;
    `none` — ничего в допуске. Запись возвращается только при `exact` и
    `snapped`.
    """
    folded = fold(read)
    scored: List[Tuple[float, str]] = []
    for entry in entries:
        if fold(entry) == folded:
            return entry, "exact"
        if length_slack is not None and abs(len(fold(entry)) - len(folded)) > length_slack:
            continue
        # Слишком разная длина в допуск не уложится всё равно.
        if abs(len(fold(entry)) - len(folded)) > limit(entry, ratio):
            continue
        scored.append((distance(read, entry), entry))
    scored.sort(key=lambda item: (item[0], item[1]))
    if not scored or scored[0][0] > limit(scored[0][1], ratio):
        return None, "none"
    best_cost, best = scored[0]
    # Две записи на одном расстоянии с разным написанием — спор: какая из
    # них имелась в виду, решать нечем.
    rivals = [entry for cost, entry in scored[1:]
              if fold(entry) != fold(best) and cost - best_cost < MARGIN]
    if rivals:
        return None, "ambiguous"
    return best, "snapped"


# ===========================================================================
# Фамилии в значении графы
# ===========================================================================

# Фамилия: слово с прописной, не короче трёх букв, может быть двойной через
# дефис. Инициалы («И.И.») сюда не попадают. Латиница-двойник допускается —
# так модель и пишет «Иванoв».
_NAME = re.compile(
    r"(?<![0-9A-Za-zА-Яа-яЁё])"
    r"[А-ЯЁA-Z][а-яёa-zА-ЯЁA-Z]{2,}(?:-[А-ЯЁA-Z][а-яёa-zА-ЯЁA-Z]+)?"
    r"(?![0-9A-Za-zА-Яа-яЁё])"
)
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")

# Слова графы, которые фамилией не являются (сравнение по `_label_fold`).
_NOT_NAMES = frozenset({
    "разраб", "разработал", "пров", "проверил", "тконтр", "нконтр", "утв",
    "утвердил", "подп", "подпись", "подписано", "дата", "рукописно", "копировал",
    "изм", "лист", "листов", "докум", "формат", "инв", "подл", "дубл", "взам",
    "перв", "примен", "справ", "масса", "масштаб", "лит", "кол", "уч", "контр",
    "нормоконтроль", "техконтроль", "исполнитель", "нач", "отд", "гл", "инж",
    "конструктор", "технолог", "согласовано", "утверждаю", "нет", "пусто",
})


def _label_fold(name: str) -> str:
    """Подпись графы без украшений — как `title_block._fold`."""
    return re.sub(r"[\s.,:№\-_]+", "", str(name).strip().lower()).replace("ё", "е")


def names_in(value: str) -> List[Tuple[int, int, str]]:
    """Фамилии в значении графы: (начало, конец, слово)."""
    found = []
    for match in _NAME.finditer(str(value or "")):
        word = match.group(0)
        if not _CYRILLIC.search(word) or _label_fold(word) in _NOT_NAMES:
            continue
        found.append((match.start(), match.end(), word))
    return found


def surname(line: str) -> str:
    """Фамилия из строки списка: «Иванов И.И.» -> «Иванов»."""
    found = names_in(line)
    return found[0][2] if found else ""


def _case_like(target: str, read: str) -> str:
    """Запись списка в регистре прочтения: «ИВАНОВ» -> прописными."""
    letters = [char for char in read if char.isalpha()]
    if letters and all(char.isupper() for char in letters) and len(letters) > 1:
        return target.upper()
    if letters and letters[0].islower():
        return target[:1].lower() + target[1:]
    if letters and letters[0].isupper():
        return target[:1].upper() + target[1:]
    return target


# ===========================================================================
# Графы
# ===========================================================================

# Графы подписантов основной надписи (сравнение по `_label_fold`).
ROLE_LABELS = frozenset({
    "разраб", "разработал", "пров", "проверил", "тконтр", "техконтроль",
    "нконтр", "нормоконтроль", "утв", "утвердил",
})
# Графы подписи: здесь прочтение — чаще закорючка, чем напечатанная фамилия.
SIGNATURE_LABELS = frozenset({"подп", "подпись", "подпидата", "подписьидата"})
# Ключи `title_block` с фамилиями подписантов.
ROLE_KEYS = ("developed", "checked", "tech_control", "norm_control", "approved")

_HAND_MARK = re.compile(r"\s*\((?:рукописно|от руки)\)\s*$", re.IGNORECASE)
_EMPTY_LEFT = re.compile(r"^[\s,;.:\-–—|/]*$")


def _split(value: str) -> Tuple[str, str, str]:
    """«Разраб.: Иванов (рукописно)» -> («Разраб.», «Иванов», « (рукописно)»)."""
    text = str(value or "")
    head, sep, rest = text.partition(":")
    if not sep:
        head, rest = "", text
    mark = _HAND_MARK.search(rest)
    tail = mark.group(0) if mark else ""
    body = rest[: mark.start()] if mark else rest
    return head, body, tail


def _join(head: str, body: str, tail: str) -> str:
    return f"{head}: {body.strip()}{tail}" if head else f"{body.strip()}{tail}"


class Lexicon:
    """Списки, по которым идёт правка. Пустой список — его правки нет."""

    def __init__(self, signers: Iterable[str] = (), terms: Iterable[str] = (),
                 gost: Iterable[str] = (), terms_glyph_only: bool = False,
                 climate_codes: bool = False) -> None:
        # Термины правятся только по описке знаков (DRAWING_LEXICON_TERMS_GLYPH_ONLY).
        self.terms_glyph_only = terms_glyph_only
        # Климатическое исполнение в хвосте марки (DRAWING_LEXICON_CLIMATE_CODES).
        self.climate_codes = climate_codes
        names = [surname(line) for line in signers]
        self.signers: Tuple[str, ...] = tuple(dict.fromkeys(n for n in names if n))
        self.terms: Tuple[str, ...] = tuple(dict.fromkeys(
            t.strip() for t in terms if len(fold(t.strip())) >= _TERM_MIN_CHARS))
        self.gost = frozenset(_gost_key(entry) for entry in gost if _gost_key(entry))


# Инициалы за фамилией: «И.И.», «И. И.», «И.».
_INITIALS = re.compile(r"\s*[А-ЯЁA-Z]\.(?:\s?[А-ЯЁA-Z]\.)?")


def fix_signers(value: str, signers: Sequence[str], signature: bool,
                ) -> Tuple[str, bool, List[Dict[str, str]]]:
    """
    Фамилии в значении графы подписанта -> (новое значение, не сверено ли,
    записи учёта).

    `signature` — графа подписи или рукописное прочтение: слово, не
    сошедшееся со списком, из значения снимается. В печатной графе оно
    остаётся, но значение помечается несверенным.
    """
    if not signers:
        return value, False, []
    notes: List[Dict[str, str]] = []
    unverified = False
    pieces: List[str] = []
    position = 0
    for start, end, word in names_in(value):
        found, outcome = nearest(word, signers, SIGNER_RATIO)
        if found is not None:
            replacement = _case_like(found, word) if outcome == "snapped" else word
            if replacement != word:
                notes.append({"kind": SIGNER, "before": word, "after": replacement})
        else:
            unverified = True
            if signature:
                # Вместе с фамилией — и инициалы за ней: они прочитаны с той
                # же закорючки.
                initials = _INITIALS.match(value, end)
                if initials:
                    word, end = word + initials.group(0), initials.end()
                replacement = ""
                notes.append({"kind": DROPPED, "before": word.strip(), "after": "",
                              "reason": outcome})
            else:
                replacement = word
                notes.append({"kind": UNVERIFIED, "before": word, "after": word,
                              "reason": outcome})
        pieces.append(value[position:start])
        pieces.append(replacement)
        position = end
    pieces.append(value[position:])
    fixed = "".join(pieces)
    if fixed != value:
        fixed = " ".join(fixed.split())
    return fixed, unverified, notes


# Слово термина: буквы и цифры, части через дефис («Св-08Г2С»).
_WORD = re.compile(
    r"(?<![0-9A-Za-zА-Яа-яЁё])[0-9A-Za-zА-Яа-яЁё]+(?:-[0-9A-Za-zА-Яа-яЁё]+)*"
    r"(?![0-9A-Za-zА-Яа-яЁё])")


def fix_terms(value: str, terms: Sequence[str],
              glyph_only: bool = False) -> Tuple[str, List[Dict[str, str]]]:
    """
    Слова и марки значения -> ближайший термин из списка (см. `nearest`).

    `glyph_only` — список собран по корпусу (`tools/build_signer_lexicon.py --kind terms
    --glyph-only`) и неполон: слово ставится к термину, только если оно — его описка по
    знакам (`nearest_glyph`). Иначе редкое настоящее слово ушло бы к частому соседу.
    """
    if not terms:
        return value, []
    notes: List[Dict[str, str]] = []

    def repair(match: "re.Match[str]") -> str:
        word = match.group(0)
        if len(fold(word)) < _TERM_MIN_CHARS or not _CYRILLIC.search(word):
            return word
        if glyph_only:
            found, outcome = nearest_glyph(word, terms)
        else:
            found, outcome = nearest(word, terms, TERM_RATIO, _TERM_LENGTH_SLACK)
        if found is None or outcome != "snapped":
            return word
        replacement = _case_like(found, word) if not any(c.isdigit() for c in found) else found
        if replacement != word:
            notes.append({"kind": TERM, "before": word, "after": replacement})
        return replacement

    return _WORD.sub(repair, value), notes


# ===========================================================================
# Стандарты
# ===========================================================================

# Системы стандартов, номер которых пишется с точкой: «ГОСТ 2.104-2006»
# (ЕСКД), «ГОСТ 14.004-83» (ЕСТПП), «ГОСТ 12.1.005-88» (ССБТ) и другие.
# Такой номер по форме не правится — только по списку.
DOTTED_SERIES = frozenset({
    "1", "2", "3", "4", "6", "7", "8", "9", "12", "14", "15", "19", "21",
    "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "34",
})
_GOST = re.compile(
    r"(?<![0-9A-Za-zА-Яа-яЁё])(?P<prefix>ГОСТ(?:[  ]?Р)?|ОСТ)(?P<sep>[  ]?)"
    r"(?P<number>\d{1,2}[.,][  ]?\d{2,3}|\d{4,5})"
    r"(?P<year>[-–]\d{2}(?:\d{2})?)(?![0-9])")


def _gost_key(text: str) -> str:
    """Запись стандарта для сравнения со списком: без пробелов, «–» как «-»."""
    match = _GOST.search(str(text or ""))
    if not match:
        return ""
    prefix = re.sub(r"[  ]", "", match.group("prefix"))
    number = re.sub(r"[  ]", "", match.group("number")).replace(",", ".")
    return f"{prefix} {number}{match.group('year').replace('–', '-')}"


def _dotted_is_real(series: str, rest: str) -> bool:
    """Номер с точкой похож на номер системы стандартов («2.104», «14.004»)."""
    return series in DOTTED_SERIES and len(rest) == 3


def fix_gost(text: str, known: frozenset = frozenset()) -> Tuple[str, List[Dict[str, str]]]:
    """Номера стандартов в тексте; со списком — только до номера из списка."""
    notes: List[Dict[str, str]] = []

    def repair(match: "re.Match[str]") -> str:
        span = match.group(0)
        number = re.sub(r"[  ]", "", match.group("number"))
        if "." not in number and "," not in number:
            return span
        series, _, rest = number.replace(",", ".").partition(".")
        joined = series + rest
        if not 4 <= len(joined) <= 5:
            return span
        prefix = match.group("prefix")
        fixed = f"{prefix}{match.group('sep')}{joined}{match.group('year')}"
        if known:
            if _gost_key(span) in known or _gost_key(fixed) not in known:
                return span
        elif prefix == "ОСТ" or _dotted_is_real(series, rest):
            # Отраслевой номер с точкой и номер системы — обычная запись.
            return span
        notes.append({"kind": GOST, "before": span, "after": fixed})
        return fixed

    return _GOST.sub(repair, str(text or "")), notes


# Неуказанные предельные отклонения (ГОСТ 30893.1): «H14, h14, ±IT14/2».
# Модель пишет квалитеты кириллицей («Н14, н14») и теряет «I» («±Т14/2»,
# «±1Т14/2»). Правится только в записи, где есть «откл», и только сами
# квалитеты: буквы отверстия и вала и «IT» перед номером 1–18.
# Запись узнаётся по слову «откл» или по самому «±IT14/2» (значение графы
# после подписи «…откл.:» приходит без слова).
_DEVIATION_CONTEXT = re.compile(r"откл|±\s*[IІ1lЛ]?[TТ](?:1[0-8]|[1-9])\s*/\s*2", re.IGNORECASE)
# Буквы отверстия и вала — только парой через запятую («Н14, н14»): одиночное
# «Н10» может быть обозначением. «IT» — только в «±IT14/2» (знак или «/2»):
# «Т8» — марка стали, «Т15» — обозначение.
_GRADE_PAIR = re.compile(
    r"(?<![0-9A-Za-zА-Яа-яЁё])([НнHh])(1[0-8]|[1-9])(\s*[,;]\s*)([НнHh])(1[0-8]|[1-9])(?![0-9]|[.,]\d)")
_GRADE_IT = re.compile(
    r"(?:(?<=±)|(?<=±\s))(?:[IІ1lЛ]?[TТ]|IT)(1[0-8]|[1-9])(?=\s*/\s*2)"
    r"|(?<![0-9A-Za-zА-Яа-яЁё])(?:[IІ1lЛ][TТ]|IT)(1[0-8]|[1-9])(?=\s*/\s*2)")


# Обозначение ЕСКД (ГОСТ 2.201): код организации, классификационная
# характеристика из 6 цифр, точка, порядковый номер из 3 цифр, дальше —
# части через точку или исполнение через дефис: «ТАДУ 421451.003.30.006».
# Модель теряет точку («421451003») или ставит её не туда («4.21451003»).
# Правится только первая часть, и только когда её 9 цифр ровно кончаются
# на границе прочитанной группы — иначе где кончается номер, неизвестно.
_DESIGNATION = re.compile(
    r"(?<![0-9A-Za-zА-Яа-яЁё])(?P<org>[А-ЯЁ]{3,5})(?P<sep>[  ]?)"
    r"(?P<run>\d[\d.]*\d)(?![\d])")
# Код документа после обозначения: схемы — буква и цифра («Э4», «Э3»).
# «34» и «З4» кодом быть не могут: так читается «Э4».
_SCHEME_CODE = re.compile(r"^(?P<exec>-\d{2})?(?P<gap>[  ])[3З](?P<digit>[1-7])(?=\s*$|\s*л\.|\s*\()")
# Префиксы стандартов — не коды организаций.
_NOT_ORG = frozenset({"ГОСТ", "ОСТ", "СТО", "ПНАЭ", "РД", "ТУ", "НП", "ОТТ", "СНИП"})


def fix_designations(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """Точка обозначения ЕСКД на месте 6.3 и код схемы «Э4» вместо «34»."""
    value = str(text or "")
    notes: List[Dict[str, str]] = []
    out: List[str] = []
    last = 0
    for match in _DESIGNATION.finditer(value):
        if match.group("org") in _NOT_ORG:
            continue
        groups = match.group("run").split(".")
        if any(not g for g in groups):
            continue
        digits, used = "", 0
        while used < len(groups) and len(digits) < 9:
            digits += groups[used]
            used += 1
        head = ".".join(groups[:used])
        if len(digits) != 9 or head == f"{digits[:6]}.{digits[6:]}":
            fixed_run = match.group("run")
        else:
            fixed_run = ".".join([f"{digits[:6]}.{digits[6:]}"] + groups[used:])
        tail_start = match.end()
        code = _SCHEME_CODE.match(value[tail_start:]) if len(digits) >= 9 else None
        replacement = match.group("org") + match.group("sep") + fixed_run
        end = match.end()
        if code:
            replacement += (code.group("exec") or "") + code.group("gap") + "Э" + code.group("digit")
            end = tail_start + code.end()
        if replacement != value[match.start():end]:
            notes.append({"kind": DESIGNATION, "before": value[match.start():end], "after": replacement})
            out.append(value[last:match.start()] + replacement)
            last = end
    if not notes:
        return value, []
    out.append(value[last:])
    return "".join(out), notes


def fix_grades(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """Квалитеты в записи неуказанных отклонений латиницей: «Н14» -> «H14», «Т14/2» -> «IT14/2»."""
    value = str(text or "")
    if not _DEVIATION_CONTEXT.search(value):
        return value, []
    def letter(char: str) -> str:
        return "H" if char in "НH" else "h"

    fixed = _GRADE_PAIR.sub(
        lambda m: letter(m.group(1)) + m.group(2) + m.group(3) + letter(m.group(4)) + m.group(5), value)
    fixed = _GRADE_IT.sub(lambda m: "IT" + (m.group(1) or m.group(2)), fixed)
    if fixed == value:
        return value, []
    return fixed, [{"kind": GRADE, "before": value, "after": fixed}]


# Марки сварочной проволоки по ГОСТ 2246-70 (без «Св-»). Набор закрыт, и
# модель путает в нём одну цифру: в индексе стояло «Св-04Х19Н10М3», такой
# марки нет, на листе — «Св-04Х19Н11М3».
WELD_WIRE_GRADES: Tuple[str, ...] = (
    "08", "08А", "08АА", "08ГА", "10ГА", "10Г2", "08ГС", "12ГС", "08Г2С", "10ГН", "08ГСМТ",
    "15ГСТЮЦА", "20ГСТЮА", "18ХГС", "10НМА", "08МХ", "08ХМ", "18ХМА", "08ХНМ", "08ХМФА",
    "10ХМФТ", "08ХГ2С", "08ХГСМА", "10ХГ2СМА", "08ХГ2СМФ", "08ХН2М", "08ХН2ГМЮ", "10Х5М",
    "08Х3Г2СМ", "08ХМНФБА", "08ХН2Г2СМЮ", "06Н3", "12Х11НМФ", "10Х11НВМФ", "12Х13", "20Х13",
    "06Х14", "08Х14ГНТ", "10Х17Т", "13Х25Т", "01Х19Н9", "04Х19Н9", "06Х19Н9Т", "04Х19Н9С2",
    "08Х19Н9Ф2С2", "05Х19Н9Ф3С2", "07Х19Н10Б", "08Х19Н10Б", "08Х19Н10М3Б", "04Х19Н11М3",
    "06Х19Н10М3Т", "01Х19Н18Г10АМ4", "08Х20Н9Г7Т", "08Х21Н10Г6", "06Х20Н11М3ТБ", "10Х20Н15",
    "07Х25Н12Г2Т", "06Х25Н12ТЮ", "07Х25Н13", "08Х25Н13БТЮ", "13Х25Н18", "08Х20Н9С2БТЮ",
    "04Х25Н5М2", "30Х25Н16Г7", "03Х15Н35Г7М6Б", "08Х25Н40Г8", "08Х25Н60М10Г", "15Х18Н12С4ТЮ",
    "10Х16Н25АМ6", "09Х16Н25М6АФ", "30Х15Н35В3Б3Т", "06Х15Н60М15", "08Х50Н50",
    "01Х23Н28М3Д3Т", "08Х18Н8Г2Б",
)
_WIRE = re.compile(r"(?<![\w])((?:Св|CB|Cв|СB|CВ)\s*-\s*)([0-9]{2}[0-9A-Za-zА-Яа-яЁё]*)(?![\w])")
_WIRE_FOLD = str.maketrans("ABCEHKMOPTXYacekopxyhнх", "АВСЕНКМОРТХУАСЕКОРХУННХ")


def _wire_key(grade: str) -> str:
    return grade.translate(_WIRE_FOLD).upper()


_WIRE_KEYS = {_wire_key(grade): grade for grade in WELD_WIRE_GRADES}


def _one_substitution(a: str, b: str) -> bool:
    return len(a) == len(b) and sum(1 for x, y in zip(a, b) if x != y) == 1


def fix_weld_wire(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """
    Марка проволоки «Св-…», которой нет в ГОСТ 2246-70, ставится к марке из
    стандарта, если та единственная отличается одним знаком
    (DRAWING_LEXICON_WELD_WIRE). Латиница, неотличимая от кириллицы,
    сравнивается как кириллица. Марка из стандарта и марка, у которой
    соседей нет или их несколько, не трогаются.
    """
    value = str(text or "")
    notes: List[Dict[str, str]] = []

    def repair(match: "re.Match[str]") -> str:
        grade = match.group(2)
        key = _wire_key(grade)
        if key in _WIRE_KEYS:
            return match.group(0)
        near = [known for k, known in _WIRE_KEYS.items() if _one_substitution(key, k)]
        if len(near) != 1:
            return match.group(0)
        fixed = "Св-" + near[0]
        notes.append({"kind": WELD_WIRE, "before": match.group(0), "after": fixed})
        return fixed

    fixed = _WIRE.sub(repair, value)
    return fixed, notes


def _weld_wire_enabled() -> bool:
    try:
        from core.config import settings
    except Exception:  # noqa: BLE001 — сборщик списков запускается без пакета core
        return False
    return bool(getattr(settings, "DRAWING_LEXICON_WELD_WIRE", False))


# ===========================================================================
# Климатическое исполнение
# ===========================================================================

# Хвост марки изделия «…-УХЛ3» (ГОСТ 15150: исполнение УХЛ, категория 1–5). На чертёжном
# шрифте «Л» читается как «/1», а «У» — как «4» или «Ч»: «BM63-3C10-4Х/13», «…-24П-УХ/13/35»
# (сверка листов 30.11.2026). Правится только эта форма: после дефиса, с косой чертой и
# единицей на месте «Л», категория 1–5. Марка стали «4Х13» пишется без черты и не задевается;
# потерянная категория («УХЛ/35») не восстанавливается — её на листе надо читать.
# Перед дефисом — знак марки (цифра или прописная буква: «…3C10-», «…24П-»), а не слово
# («Лист-4Х/12» — дробь листа); после категории — не буква и не цифра, в том числе не
# десятичная («…/13,5»), но точка или запятая конца фразы допустимы.
_CLIMATE = re.compile(r"(?<=[0-9A-ZА-ЯЁ][-–])[У4Ч]Х\s?/\s?1(?P<category>[1-5])"
                      r"(?![0-9A-Za-zА-Яа-яЁё]|[.,][0-9])")


def fix_climate(text: str) -> Tuple[str, List[Dict[str, str]]]:
    """«…-4Х/13» -> «…-УХЛ3»; что правлено — в записях `climate`."""
    notes: List[Dict[str, str]] = []

    def repair(match: "re.Match[str]") -> str:
        after = "УХЛ" + match.group("category")
        notes.append({"kind": CLIMATE, "before": match.group(0), "after": after})
        return after

    return _CLIMATE.sub(repair, text), notes


# ===========================================================================
# Списки из файлов и ключ кэша
# ===========================================================================

def _read_list(path: str) -> Tuple[str, ...]:
    if not path:
        return ()
    # Тот же разбор файла и кэш по времени изменения, что у справочника
    # названий исполнений: строка — запись, «#» — комментарий.
    from core.providers.designation_repair import known_names

    return known_names(path)


def load(signers_path: str = "", terms_path: str = "", gost_path: str = "",
         terms_glyph_only: bool = False, climate_codes: bool = False) -> Lexicon:
    return Lexicon(_read_list(signers_path), _read_list(terms_path), _read_list(gost_path),
                   terms_glyph_only=terms_glyph_only, climate_codes=climate_codes)


def from_settings() -> Lexicon:
    from core.config import settings

    return load(settings.DRAWING_LEXICON_SIGNERS_PATH, settings.DRAWING_LEXICON_TERMS_PATH,
                settings.DRAWING_LEXICON_GOST_PATH,
                terms_glyph_only=settings.DRAWING_LEXICON_TERMS_GLYPH_ONLY,
                climate_codes=settings.DRAWING_LEXICON_CLIMATE_CODES)


def digest(paths: Sequence[str]) -> str:
    """
    Отпечаток содержимого списков — для ключа кэша результата. Пустой путь и
    отсутствующий файл дают свою метку: появление файла меняет ключ.
    """
    hasher = hashlib.sha256()
    for path in paths:
        hasher.update(b"\0")
        if not path:
            hasher.update(b"-")
            continue
        try:
            with open(path, "rb") as handle:
                hasher.update(handle.read().replace(b"\r\n", b"\n"))
        except OSError:
            hasher.update(b"missing")
    return hasher.hexdigest()


def settings_digest() -> Optional[str]:
    """Отпечаток для ключа кэша; `None` — флаг выключен, ключ не меняется."""
    from core.config import settings

    if not settings.DRAWING_LEXICON_FIX:
        return None
    lists = digest((settings.DRAWING_LEXICON_SIGNERS_PATH, settings.DRAWING_LEXICON_TERMS_PATH,
                    settings.DRAWING_LEXICON_GOST_PATH))
    # Режимы правки меняют результат при тех же списках; выключенные отпечаток не трогают.
    modes = [name for name, on in (("terms_glyph_only", settings.DRAWING_LEXICON_TERMS_GLYPH_ONLY),
                                   ("climate_codes", settings.DRAWING_LEXICON_CLIMATE_CODES),
                                   # Марка проволоки тоже меняет результат: без неё в отпечатке
                                   # включение флага брало бы из кэша ответы без правки.
                                   ("weld_wire", _weld_wire_enabled())) if on]
    if not modes:
        return lists
    return hashlib.sha256("|".join([lists] + modes).encode("utf-8")).hexdigest()


# ===========================================================================
# Фрагменты
# ===========================================================================

def _fix_value(value: str, kind: str, handwritten: bool, category: str,
               lexicon: Lexicon) -> Tuple[str, bool, List[Dict[str, str]]]:
    """Одно значение: фамилии, стандарты, термины. Возвращает и пометку."""
    notes: List[Dict[str, str]] = []
    unverified = False
    if kind in ("role", "signature"):
        value, unverified, found = fix_signers(
            value, lexicon.signers, signature=kind == "signature" or handwritten)
        notes += found
    value, found = fix_gost(value, lexicon.gost)
    notes += found
    value, found = fix_grades(value)
    notes += found
    value, found = fix_designations(value)
    notes += found
    if _weld_wire_enabled():
        value, found = fix_weld_wire(value)
        notes += found
    if lexicon.climate_codes:
        value, found = fix_climate(value)
        notes += found
    if kind == "other" and category in ("title_block", "material"):
        value, found = fix_terms(value, lexicon.terms, lexicon.terms_glyph_only)
        notes += found
    return value, unverified, notes


def _kind(label: str) -> str:
    folded = _label_fold(label)
    if folded in ROLE_LABELS:
        return "role"
    if folded in SIGNATURE_LABELS:
        return "signature"
    return "other"


# Подписи одной графы: «Пров.» и «Проверил» — одна и та же графа.
_LABEL_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("разраб", "разработал"), ("пров", "проверил"), ("тконтр", "техконтроль"),
    ("нконтр", "нормоконтроль"), ("утв", "утвердил"), tuple(sorted(SIGNATURE_LABELS)),
)
# Ключи `title_block` и `title_block_handwritten` -> подписи их граф.
_KEY_LABELS: Dict[str, Tuple[str, ...]] = {
    "developed": _LABEL_GROUPS[0], "checked": _LABEL_GROUPS[1], "tech_control": _LABEL_GROUPS[2],
    "norm_control": _LABEL_GROUPS[3], "approved": _LABEL_GROUPS[4], "signed_date": _LABEL_GROUPS[5],
}
_LEFT = r"(?<![0-9A-Za-zА-Яа-яЁё])"
_RIGHT = r"(?![0-9A-Za-zА-Яа-яЁё])"
_LABEL_SEP = r"[\s.,:;№\-_|]"
# Правки слов, которые переносятся в текст листа и в прочтения поля.
_WORD_KINDS = (SIGNER, TERM, DROPPED)

Located = Tuple[Dict[str, str], Set[str], str]


def _words(note: Dict[str, str]) -> List[str]:
    """
    Что искать: само прочтение, а у снятой подписи — и фамилию без
    инициалов (другой проход мог прочитать её без них).
    """
    found = [note["before"]]
    if note["kind"] == DROPPED:
        bare = surname(note["before"])
        if bare and bare != note["before"]:
            found.append(bare)
    return found


def _label_group(folded: str) -> Tuple[str, ...]:
    for group in _LABEL_GROUPS:
        if folded in group:
            return group
    return (folded,) if folded else ()


def _label_pattern(folded: str) -> str:
    """Подпись графы в тексте: те же буквы, между ними точки и пробелы («Т. контр.»)."""
    chars = ["[её]" if char == "е" else re.escape(char) for char in folded]
    return "(?i:" + (_LABEL_SEP + "*").join(chars) + ")"


def _labels_before(value: str, word: str) -> Set[str]:
    """Подписи граф, за которыми слово стоит в самом значении («Разраб. Иванов»)."""
    found: Set[str] = set()
    for label in ROLE_LABELS | SIGNATURE_LABELS:
        pattern = _LEFT + _label_pattern(label) + _LABEL_SEP + "*" + re.escape(word) + _RIGHT
        if re.search(pattern, value):
            found.update(_label_group(label))
    return found


def _context(note: Dict[str, str], labels: Iterable[str], line: str) -> Located:
    return note, set(labels) | _labels_before(line, note["before"]), line


def _replace_at(text: str, spans: Iterable[Tuple[int, int]], after: str) -> str:
    """Замена по местам с конца; снятое слово уносит и пробелы за собой."""
    for start, end in sorted(set(spans), reverse=True):
        if after:
            text = text[:start] + after + text[end:]
            continue
        stop = end
        while stop < len(text) and text[stop] in " \t":
            stop += 1
        if stop == len(text) or text[stop] == "\n":
            while start > 0 and text[start - 1] in " \t":
                start -= 1
        text = text[:start] + text[stop:]
    return text


def _replace_words(text: str, located: Sequence[Located]) -> str:
    """
    Те же замены слов в тексте листа: запись и поля называют одинаково.

    Слово меняется только там, где оно стоит за подписью своей графы
    («Пров. Зорубякин») или в строке, совпадающей с прочтением поля целиком.
    По всему тексту не меняется: то же слово в другом месте листа может
    быть верным. Не нашлось такого места — текст не трогается.
    """
    for note, labels, line in located:
        if note["kind"] not in _WORD_KINDS or note["before"] == note["after"]:
            continue
        # Строка из одного слова — не место поля, если у поля есть подпись графы.
        by_line = bool(line.strip()) and (not labels or line.strip() != note["before"])
        for before in _words(note):
            word = re.escape(before)
            spans: List[Tuple[int, int]] = []
            for label in labels:
                pattern = _LEFT + _label_pattern(label) + _LABEL_SEP + "*(" + word + ")" + _RIGHT
                spans += [match.span(1) for match in re.finditer(pattern, text)]
            if by_line:
                whole = r"^[ \t]*" + re.escape(line.strip()) + r"[ \t]*$"
                for row in re.finditer(whole, text, re.MULTILINE):
                    spans += [(row.start() + match.start(), row.start() + match.end())
                              for match in re.finditer(_LEFT + word + _RIGHT, row.group(0))]
            if spans:
                text = _replace_at(text, spans, note["after"])
    return text


def _fix_readings(field: Any, found: Sequence[Dict[str, str]]) -> None:
    """
    Прочтения поля (`readings`, `alternatives`) — с той же правкой, что и
    значение: прежнее неверное прочтение остаётся только в учёте
    (`completeness_mechanisms`), иначе оно вернулось бы в индекс.
    """
    def fix(value: str) -> str:
        changed = False
        for note in found:
            if note["kind"] not in _WORD_KINDS or note["before"] == note["after"]:
                continue
            for before in _words(note):
                spans = [m.span() for m in re.finditer(_LEFT + re.escape(before) + _RIGHT, value)]
                if spans:
                    value, changed = _replace_at(value, spans, note["after"]), True
        return " ".join(value.split()) if changed else value

    if field.readings:
        readings = []
        for reading in field.readings:
            value = reading.get("value") if isinstance(reading, dict) else None
            if not isinstance(value, str):
                readings.append(reading)
                continue
            fixed = fix(value)
            if not _EMPTY_LEFT.match(fixed):
                readings.append({**reading, "value": fixed})
        field.readings = readings
    if field.alternatives:
        alternatives = [fix(value) if isinstance(value, str) else value for value in field.alternatives]
        field.alternatives = list(dict.fromkeys(
            value for value in alternatives if not (isinstance(value, str) and _EMPTY_LEFT.match(value))))


def apply_fragment(fragment: Any, lexicon: Lexicon) -> Dict[str, int]:
    """Чертёжный фрагмент на месте: поля, графы штампа, текст листа."""
    stats = {"changed": 0, "unverified": 0, "dropped": 0}
    content = fragment.content
    payload = content.structured_payload if isinstance(content.structured_payload, dict) else {}
    notes: List[Dict[str, str]] = []
    # Правки с местом, где их искать в тексте листа (`_replace_words`).
    located: List[Located] = []

    kept = []
    for field in content.structured_drawing_fields or []:
        head, body, tail = _split(field.value)
        kind = _kind(head) if head else "other"
        fixed, unverified, found = _fix_value(body, kind, bool(tail), field.category, lexicon)
        labels = _label_group(_label_fold(head)) if head else ()
        for note in found:
            note["where"] = head or field.category
            located.append(_context(note, labels, field.value))
        notes += found
        if unverified:
            field.unverified_signer = True
            stats["unverified"] += 1
        if fixed != body:
            if kind == "signature" and _EMPTY_LEFT.match(fixed):
                # От значения ничего не осталось — графа была одной фамилией
                # по закорючке. Поля нет: прочтение — в учёте.
                stats["dropped"] += 1
                continue
            field.value = _join(head, fixed, tail)
            stats["changed"] += 1
        if found:
            _fix_readings(field, found)
        kept.append(field)
    if content.structured_drawing_fields is not None:
        content.structured_drawing_fields = kept

    block = payload.get("title_block")
    if isinstance(block, dict):
        for key, value in list(block.items()):
            if not isinstance(value, str):
                continue
            kind = "role" if key in ROLE_KEYS else "other"
            category = "material" if key == "material" else "title_block"
            fixed, _, found = _fix_value(value, kind, False, category, lexicon)
            for note in found:
                note["where"] = f"title_block.{key}"
                located.append(_context(note, _KEY_LABELS.get(key, ()), value))
            notes += found
            block[key] = fixed
    hand = payload.get("title_block_handwritten")
    if isinstance(hand, dict):
        for key, value in list(hand.items()):
            if not isinstance(value, str):
                continue
            kind = "role" if key in ROLE_KEYS else (
                "signature" if key == "signed_date" else "other")
            fixed, _, found = _fix_value(value, kind, True, "title_block", lexicon)
            for note in found:
                note["where"] = f"title_block_handwritten.{key}"
                located.append(_context(note, _KEY_LABELS.get(key, ()), value))
            notes += found
            if kind == "signature" and _EMPTY_LEFT.match(fixed):
                del hand[key]
            else:
                hand[key] = fixed

    if content.text:
        text, found = fix_gost(content.text, lexicon.gost)
        if _weld_wire_enabled():
            text, wire = fix_weld_wire(text)
            found += wire
        if lexicon.climate_codes:
            text, climate = fix_climate(text)
            found = found + climate
        for note in found:
            note["where"] = "text"
        notes += found
        content.text = _replace_words(text, located)

    if notes:
        diagnostics = dict(fragment.completeness_mechanisms.get(_DIAGNOSTICS) or {})
        diagnostics[NOTES_KEY] = list(diagnostics.get(NOTES_KEY) or []) + notes
        fragment.completeness_mechanisms[_DIAGNOSTICS] = diagnostics
    return stats


def apply(fragments: Sequence[Any], lexicon: Optional[Lexicon] = None) -> Dict[str, int]:
    """Все чертёжные фрагменты документа; правка на месте, итог — счётчики."""
    lexicon = lexicon if lexicon is not None else from_settings()
    total = {"changed": 0, "unverified": 0, "dropped": 0}
    for fragment in fragments:
        if getattr(fragment, "type", None) != "drawing":
            continue
        for key, count in apply_fragment(fragment, lexicon).items():
            total[key] += count
    return total
