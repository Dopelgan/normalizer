"""
Маршрутизатор лестницы стратегий.

Правило подъёма: начинаем с самой дешёвой применимой стратегии и
поднимаемся выше, пока уверенность или структурная полнота ниже порога.
Из этого правила есть исключение: результат-фоллбэк подъём не останавливает,
каким бы высоким ни был его балл. Плоское распознавание физически не может
вернуть таблицу, формулу или поле чертежа, и его высокая оценка говорит
только об объёме текста.

Правило старшинства: структурный результат старше фоллбэка **всегда**, а не
только выше порога. Раньше оговорка про порог оставляла дыру ровно там, где
она дороже всего: на листе с формулами структурный разбор набирает мало
символов и до порога не дотягивает, а сплошное распознавание той же страницы
набирает много — и выигрывало сравнение, отдавая в индекс кашу вида
`д = —fz+ay` с честной оценкой 0.87. Балл меряет объём текста и уверенность,
то есть ровно те величины, по которым каша выглядит хорошо; решать им спор
между разными способами разбора нельзя.

Оговорка одна и она про сохранность: структурный результат получает
старшинство, только если принёс сопоставимый объём текста
(`LADDER_CONTENT_KEEP_RATIO` от лучшего фоллбэка). Разбор, вернувший три
символа со страницы, не должен побеждать распознавание всей страницы только
потому, что он структурный.

У оговорки есть граница применимости (`LADDER_DRAWING_OVER_OCR`): на
листе-картинке, который растровый детектор считает чертежом, число символов
у структурного разбора о потере не говорит. MinerU возвращает такой лист
одной картинкой, а читает его модель — после лестницы. Здесь старшинство
структурного разбора сохраняется, лучший фоллбэк остаётся в запасе, а
сохранность сверяется после чтения листа (`core/ladder/drawing_route.py`).

Правило сравнения: результаты уровней не смешиваются. Каждый уровень даёт
свой результат целиком, они сравниваются оценкой, и наружу уходит лучший —
вместе со сведениями о том, какой стратегией он получен и что пробовали до
этого. Смешение уровней дало бы документ, собранный из кусков разного
качества, в котором уже не разобрать, чему верить.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from celery.exceptions import SoftTimeLimitExceeded

from core import deadline, filetypes, telemetry
from core.config import settings
from core.ladder import drawing_route
from core.ladder.base import Strategy, text_chars
from core.ladder.context import SOURCE_RASTER, DocumentContext
from core.ladder.scoring import Score, score_result
from core.ladder.text_layer_complete import complete_text_layer
from core.ladder.strategies.cad_source import CadSourceStrategy
from core.ladder.strategies.native_text import (
    DocxStrategy,
    PdfTextLayerStrategy,
    PlainTextStrategy,
)
from core.ladder.strategies.recognition import (
    LayoutStrategy,
    PlainOcrStrategy,
    RestoreThenLayoutStrategy,
    VlmEscalationStrategy,
)
from core.ladder.strategies.tabular import SpreadsheetStrategy
from core.models.parse_result import ParseResult
from core.providers.storage import StorageProvider
from core.providers.document_parser import DocumentParserProvider, ParserFailed
from core.providers.mineru_parser import MINERU_HTTP_MS, MinerUParserProvider
from core.providers.tesseract_fallback import ocr_memo

logger = logging.getLogger(__name__)

# Пометка в `degraded`: скан остался на плоском OCR, потому что MinerU был
# недоступен (`PARSE_LAYOUT_UNAVAILABLE_NOTE`). Строка постоянная — по ней
# ищется список документов на повторный разбор.
LAYOUT_UNAVAILABLE = "LAYOUT_UNAVAILABLE"


# Уровни платформы по возрастанию стоимости. Здесь только типы: создавать
# стратегию значит поднимать за собой распознавание или клиента парсера, а
# выключенный уровень платить за это не должен.
STRATEGY_TYPES = (
    CadSourceStrategy,
    PdfTextLayerStrategy,
    DocxStrategy,
    PlainTextStrategy,
    SpreadsheetStrategy,
    PlainOcrStrategy,
    LayoutStrategy,
    RestoreThenLayoutStrategy,
    VlmEscalationStrategy,
)

# Уровни, которые сами ходят в хранилище: им нужен тот же провайдер, что и
# всей задаче, иначе каждый заводит свой клиент S3 со своим пулом.
_TAKES_STORAGE = (PlainOcrStrategy, LayoutStrategy, RestoreThenLayoutStrategy)


def default_strategies(
    storage: Optional[StorageProvider] = None,
    levels: Optional[Sequence[int]] = None,
) -> List[Strategy]:
    """
    Стратегии платформы, по возрастанию стоимости.

    `levels` ограничивает набор до создания: отключённый уровень не должен
    создаваться вовсе. `storage` уезжает внутрь уровней, которые читают и
    пишут файлы, — общий на документ, а не свой у каждого.
    """
    allowed = None if levels is None else set(levels)
    selected = [t for t in STRATEGY_TYPES if allowed is None or t.level in allowed]
    return sorted(
        (
            strategy_type(storage=storage)
            if issubclass(strategy_type, _TAKES_STORAGE)
            else strategy_type()
            for strategy_type in selected
        ),
        key=lambda strategy: strategy.level,
    )


@dataclass
class Attempt:
    """Попытка одного уровня — для отчёта о том, как выбирали."""

    level: int
    strategy: str
    score: Optional[Score] = None
    error: Optional[str] = None
    is_fallback: bool = False
    chars: int = 0

    def as_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"level": self.level, "strategy": self.strategy}
        if self.score is not None:
            payload.update(self.score.as_dict())
            payload["is_fallback"] = self.is_fallback
            payload["chars"] = self.chars
        if self.error:
            payload["error"] = self.error
        return payload


def _fast_pass_report(cut: List[int], pixels: int) -> Dict[str, Any]:
    """Отчёт быстрого прохода в `ladder`: срезанные уровни и пропуск Tesseract."""
    report: Dict[str, Any] = {"cut_levels": list(cut)}
    if pixels:
        report["ocr_skipped_pixels"] = int(pixels)
    return report


def _record_level_time(level: int, started: float, http_before: float, prefetched=None) -> None:
    """
    Время уровней 4 и 5 в тайминги документа. Уровень 5 делится на запрос
    к MinerU и всё после него (сшивка, OCR-слой): только так видно, куда
    уходит `parse.document` на скане и что даст каждая правка скорости.
    Запрос, начатый заранее (`LADDER_PARALLEL_LAYOUT`), идёт вместе с
    уровнем 4: его время — своё, а из уровня 5 вычитается только ожидание.
    """
    elapsed = (time.perf_counter() - started) * 1000
    if level == 4:
        telemetry.add("parse.level4_ms", elapsed)
    elif level == 5 and prefetched is not None:
        telemetry.add("parse.level5_http_ms", prefetched.http_ms)
        telemetry.add("parse.level5_post_ms", max(0.0, elapsed - prefetched.waited_ms))
    elif level == 5:
        http = max(0.0, telemetry.value(MINERU_HTTP_MS) - http_before)
        telemetry.add("parse.level5_http_ms", http)
        telemetry.add("parse.level5_post_ms", max(0.0, elapsed - http))


class LadderRouter:
    """Выбор стратегии разбора и подъём по лестнице."""

    def __init__(
        self,
        strategies: Optional[Sequence[Strategy]] = None,
        threshold: Optional[float] = None,
        enabled_levels: Optional[Sequence[int]] = None,
        storage: Optional[StorageProvider] = None,
    ):
        allowed = set(
            enabled_levels if enabled_levels is not None else settings.LADDER_ENABLED_LEVELS
        )
        # Именно `is None`: пустой список — это осознанное «стратегий нет»,
        # а не повод молча подставить набор по умолчанию. Набор по умолчанию
        # создаётся сразу отфильтрованным: конструктор уровня не бесплатен.
        if strategies is None:
            self.strategies = default_strategies(storage=storage, levels=allowed)
        else:
            self.strategies = sorted(
                (s for s in strategies if s.level in allowed),
                key=lambda s: s.level,
            )
        self.threshold = (
            settings.LADDER_SCORE_THRESHOLD if threshold is None else float(threshold)
        )

    # ------------------------------------------------------------- публичное
    def parse(self, context: DocumentContext) -> ParseResult:
        # Уровни 4 и 5 читают одни и те же страницы скана: в пределах
        # документа каждая распознаётся один раз (результат тот же).
        with ocr_memo():
            pending: List[Any] = []
            try:
                return self._parse(context, pending)
            finally:
                # Заранее начатый запрос к MinerU, который уровень 5 не забрал
                # (срок задачи, отмена, уровень 5 не начат): ответ не нужен.
                for handle in pending:
                    handle.abandon()

    def _parse(self, context: DocumentContext, pending: Optional[List[Any]] = None) -> ParseResult:
        applicable = self._applicable(context)
        if not applicable:
            raise ParserFailed(
                f"Ни одна стратегия не применима к {context.uri} "
                f"(тип {context.file_type!r}, род {context.kind!r})"
            )

        # Уровень 5 не попал в лестницу из-за лежащего MinerU: скан, который
        # кончится плоским OCR, должен сказать об этом сам
        # (`PARSE_LAYOUT_UNAVAILABLE_NOTE`). Решается здесь, а не в конце:
        # срок недоступности короткий и к концу разбора может истечь.
        layout_unavailable = settings.PARSE_LAYOUT_UNAVAILABLE_NOTE and any(
            strategy not in applicable
            and getattr(strategy, "skipped_as_unavailable", None) is not None
            and strategy.skipped_as_unavailable(context)
            for strategy in self.strategies
        )
        classification = context.classification
        # Быстрый проход (LADDER_FAST_PASS): только уровни до 4 — текстовый
        # слой и Tesseract; MinerU, восстановление и модель ждут полного
        # чтения. Режется до пропуска распознавания чертежа: без уровня 5
        # тот не действует, и Tesseract остаётся. Срезанное пишется в отчёт
        # лестницы — по нему задача помечает документ `partial`. Документ,
        # которому выше 4 ничего не положено (офис, текст), не режется и не
        # помечается: его разбор и так окончательный.
        fast_cut: List[int] = []
        fast_ocr_pixels = 0
        if drawing_route.fast_pass(getattr(context, "metadata", None)):
            low = [s for s in applicable if s.level <= drawing_route.FAST_PASS_MAX_LEVEL]
            # Уровень, которому не досталось места из-за лежащего MinerU,
            # всё равно отложен: полное чтение его догонит.
            fast_cut = sorted({
                s.level for s in self.strategies
                if s.level > drawing_route.FAST_PASS_MAX_LEVEL
                and (s in applicable
                     or (getattr(s, "skipped_as_unavailable", None) is not None
                         and s.skipped_as_unavailable(context)))
            })
            if fast_cut and low:
                applicable = low
                # MinerU здесь не нужен по замыслу, а не из-за отказа.
                layout_unavailable = False
                fast_ocr_pixels = drawing_route.fast_pass_skips_ocr(context)
                if fast_ocr_pixels:
                    applicable = [s for s in applicable if s.level != 4]
                logger.info("Быстрый проход %s: уровни %s отложены%s", context.uri, fast_cut,
                            f", Tesseract пропущен (лист {fast_ocr_pixels} пикс.)" if fast_ocr_pixels else "")
                if not applicable:
                    return self._fast_pass_unread(context, fast_cut, fast_ocr_pixels)
            else:
                fast_cut = []
        if drawing_route.skip_ocr_levels(context, [s.level for s in applicable]):
            # Растровый чертёж прочитает целиком чертёжная ветка
            # (LADDER_SKIP_OCR_ON_RASTER_DRAWING): Tesseract и второй проход
            # MinerU по нему — только время до первого вызова модели.
            skipped_levels = drawing_route.skipped_ocr_levels(context)
            logger.info("Уровни %s пропущены для %s: растровый чертёж читается моделью целиком",
                        " и ".join(str(level) for level in skipped_levels), context.uri)
            applicable = [s for s in applicable if s.level not in skipped_levels]
        # Полный текстовый слой: уровень 4 не запускается, его роль (мерка
        # сохранности и запас для чертёжной ветки) отдаётся уровню 2 — явно,
        # без пометки `is_fallback` на самом результате. Пропуск решается,
        # только когда уровень 2 уже дал результат: не справился он — уровень
        # 4 работает как прежде и остаётся страховкой.
        substitute_level: Optional[int] = None
        complete_layer = None
        if settings.LADDER_SKIP_OCR_ON_TEXT_LAYER and {2, 4} <= {s.level for s in applicable}:
            complete_layer = complete_text_layer(context)
            if complete_layer is not None:
                substitute_level = 2
        # Скан: запрос к MinerU уходит до уровня 4 и идёт, пока Tesseract
        # читает те же страницы. Ответ забирает уровень 5, остальное — как
        # без флага (`LADDER_PARALLEL_LAYOUT`).
        prefetcher: Optional[Strategy] = None
        if (settings.LADDER_PARALLEL_LAYOUT and classification.source == SOURCE_RASTER
                and MinerUParserProvider.is_available()):
            by_level = {s.level: s for s in applicable}
            if 4 in by_level and hasattr(by_level.get(5), "prefetch"):
                prefetcher = by_level[5]
        prefetched = None
        logger.info(
            "Лестница для %s: источник=%s жанр=%s качество=%s, уровни %s",
            context.uri, classification.source, classification.genre,
            classification.raster_quality,
            [s.level for s in applicable],
        )

        attempts: List[Attempt] = []
        best: Optional[ParseResult] = None
        best_score: Optional[Score] = None
        best_strategy: Optional[Strategy] = None
        candidates: List[tuple[ParseResult, Score, Strategy, float]] = []
        substitute: Optional[ParseResult] = None

        # Объём лучшего фоллбэка — мерка сохранности для структурных
        # уровней: фоллбэк читает страницу целиком и годится как нижняя
        # граница того, сколько текста на ней вообще есть.
        fallback_chars = 0
        structural_seen = False
        # Лист прочитает чертёжная ветка: счёт символов у структурного
        # разбора сравнивал бы непрочитанный лист с распознаванием.
        sheet_read_later = drawing_route.deferred(context)

        def candidate_rank(candidate):
            parsed, evaluated, _, unit_coverage = candidate
            structured = not parsed.is_fallback
            retains = (
                self._keeps_content(text_chars(parsed), fallback_chars)
                or (structured and sheet_read_later)
            )
            # Дополнительная страница не оправдывает доказанную потерю уже
            # извлечённого текста. После нового fallback переоцениваем и
            # прежних кандидатов относительно той же мерки сохранности.
            return (int(retains), unit_coverage, int(structured and retains), evaluated.value)

        for strategy in applicable:
            if strategy.level == 4 and substitute is not None:
                telemetry.add("parse.level4_ms", 0.0)
                logger.info(
                    "Уровень 4 пропущен для %s: текстовый слой полный — страниц %d, символов %d",
                    context.uri, complete_layer.pages, complete_layer.chars,
                )
                continue
            left = deadline.remaining()
            if left is not None and left < settings.LADDER_MIN_REMAINING:
                logger.warning("Уровень %d пропущен: до срока задачи %.0f с", strategy.level, left)
                attempts.append(Attempt(strategy.level, strategy.name,
                                        error="нет бюджета времени задачи"))
                continue
            if prefetcher is not None and strategy.level == 4 and prefetched is None:
                try:
                    prefetched = prefetcher.prefetch(context)
                except Exception as exc:  # noqa: BLE001 — без запроса заранее уровень 5 спросит сам
                    logger.warning("Запрос к MinerU заранее не начат: %s", exc)
                    prefetcher = None
                else:
                    if pending is not None:
                        pending.append(prefetched)
            handed = prefetched if strategy is prefetcher else None
            run_started = time.perf_counter()
            http_before = telemetry.value(MINERU_HTTP_MS)
            try:
                result = strategy.run(context) if handed is None else strategy.run(
                    context, prefetched=handed)
            except SoftTimeLimitExceeded:
                # Лимит задачи — не «неудача уровня». Если кандидат уже есть,
                # он сохраняется с пометкой; иначе лимит обрабатывает задача.
                if best is None:
                    raise
                note = f"срок задачи истёк на уровне {strategy.level} ({strategy.name})"
                best.degraded.append(note)
                attempts.append(Attempt(strategy.level, strategy.name, error=note))
                logger.warning("Разбор %s: %s — сохраняем лучший результат", context.uri, note)
                break
            except Exception as exc:  # noqa: BLE001 — неудача уровня не фатальна
                logger.warning(
                    "Уровень %d (%s) не справился: %s", strategy.level, strategy.name, exc
                )
                attempts.append(Attempt(strategy.level, strategy.name, error=str(exc)))
                continue
            finally:
                _record_level_time(strategy.level, run_started, http_before, handed)

            chars = text_chars(result)
            source_count = context.source_page_count or result.source_page_count
            if source_count is not None:
                result.source_page_count = source_count
                result.page_count = source_count
                covered = (set(result.pages()) | set(result.confirmed_blank_pages)) - set(result.failed_pages)
                coverage = len({page for page in covered if 1 <= page <= source_count}) / source_count
            else:
                # Неизвестная граница будет partial в отчёте; порядок
                # существующих стратегий не заменяется догадкой о числе.
                coverage = 1.0
            references = set(result.pages()) | set(result.confirmed_blank_pages) | set(result.failed_pages)
            units_complete = (source_count is not None and coverage == 1.0 and not result.failed_pages
                              and all(1 <= page <= source_count for page in references))
            structural = not result.is_fallback
            score = score_result(
                result, context, exhaustive=strategy.exhaustive,
                expect_structure=structural_seen and not structural,
            )
            attempts.append(Attempt(
                strategy.level, strategy.name, score=score,
                is_fallback=result.is_fallback, chars=chars,
            ))
            logger.info(
                "Уровень %d (%s): оценка %.3f, символов %d%s",
                strategy.level, strategy.name, score.value, chars,
                f" — {score.reason}" if score.reason else "",
            )

            if structural:
                structural_seen = True
                # Место этих строк важно, и важность его не видна: признак
                # должен быть выставлен до `candidates.append` ниже, потому
                # что `candidate_rank` читает `sheet_read_later` из
                # объемлющей области на каждом вызове `max`. Переставишь —
                # кандидат попадёт в сравнение с прежним значением, и
                # лестница молча вернётся к счёту символов.
                if (not sheet_read_later
                        and not self._keeps_content(chars, fallback_chars)
                        and drawing_route.unread_frame_sheet(context, result)):
                    # Лист с рамкой формата вернулся картинкой без текста:
                    # читать его будет чертёжная ветка, и до её чтения счёт
                    # символов сравнивает непрочитанный лист с
                    # распознаванием. Старшинство такому разбору даётся
                    # авансом — ровно как листу жанра `drawing`.
                    sheet_read_later = True
                    logger.info(
                        "Лист %s: рамка формата есть, уровень %d вернул лист "
                        "картинкой без текста — лист прочитает чертёжная ветка",
                        context.uri, strategy.level,
                    )
            else:
                fallback_chars = max(fallback_chars, chars)
            if strategy.level == substitute_level:
                # Слой файла вместо пропущенного распознавания: он и есть
                # нижняя граница текста страницы.
                substitute = result
                fallback_chars = max(fallback_chars, chars)

            # Старшинство структурного разбора. Балл здесь не при чём: он
            # меряет объём текста и уверенность, а фоллбэк на странице с
            # формулами набирает и то и другое, возвращая кашу. Единственная
            # проверка — сохранность: разбор, потерявший больше половины
            # текста относительно фоллбэка, старшинства не получает и
            # соревнуется по баллу наравне.
            keeps_text = structural and self._keeps_content(chars, fallback_chars)
            keeps = keeps_text or (structural and sheet_read_later)
            # Третий ключ — разрешение равенства: при одинаковом балле
            # старше тот, у кого есть структура. Но только если он её не
            # купил ценой потерянного текста, иначе оговорка о сохранности
            # обходилась бы через ничью.
            candidates.append((result, score, strategy, coverage))
            best, best_score, best_strategy, _ = max(candidates, key=candidate_rank)

            if score.value >= self.threshold:
                if keeps and not units_complete:
                    logger.info("Уровень %d не подтвердил все исходные единицы — пробуем следующий", strategy.level)
                    continue
                # Останавливает лестницу только измеренная сохранность:
                # старшинство авансом (лист прочитает чертёжная ветка) не
                # повод пропускать следующие уровни.
                if keeps_text and units_complete:
                    break
                if structural:
                    logger.info(
                        "Уровень %d (%s) дотянул до порога, но принёс %d символов "
                        "против %d у фоллбэка — пробуем следующий уровень",
                        strategy.level, strategy.name, chars, fallback_chars,
                    )
                    continue
                # Фоллбэк не повод останавливаться. Плоское распознавание не
                # вернёт ни таблицы, ни формулы, ни полей чертежа, а высокая
                # оценка у него означает всего лишь «символов много»: на
                # странице с формулами Tesseract выдаёт «д = —fz+ay» и по
                # объёму текста выглядит успешным. Уровень остаётся в
                # кандидатах и победит, если следующий не справится.
                logger.info(
                    "Уровень %d (%s) дотянул до порога, но это фоллбэк — "
                    "пробуем следующий уровень",
                    strategy.level, strategy.name,
                )

        if best is None or best_score is None or best_strategy is None:
            raise ParserFailed(
                f"Все применимые уровни не справились с {context.uri}: "
                + "; ".join(f"{a.strategy}: {a.error}" for a in attempts if a.error)
            )

        # Победивший фоллбэк при живом структурном уровне — это деградация,
        # а не нормальный исход. Молчать о ней нельзя: снаружи документ
        # выглядит разобранным, а в индекс уехала каша.
        fallback_won = best.is_fallback and structural_seen
        if substitute is not None and best is substitute:
            # Слой файла стоит на месте распознавания: если уровень 5 после
            # него не справился, это та же деградация, что победа фоллбэка, и
            # помечается она так же.
            fallback_won = any(a.error and a.level == 5 for a in attempts)
        if fallback_won:
            # Балл победителя пересчитывается честно: структуру на этом
            # документе кто-то вернул, значит её отсутствие здесь — не
            # особенность документа, а неполнота разбора. В отчёте должно
            # стоять то же число, по которому принималось бы решение.
            best_score = score_result(
                best, context, exhaustive=best_strategy.exhaustive, expect_structure=True
            )
            for attempt in attempts:
                if (attempt.level == best_strategy.level
                        and attempt.strategy == best_strategy.name
                        and attempt.score is not None):
                    attempt.score = best_score
            note = (
                f"фоллбэк выиграл сравнение: {best_strategy.name} принёс "
                f"{text_chars(best)} символов без структуры"
            )
            if note not in best.degraded:
                best.degraded.append(note)
            logger.warning("Разбор %s деградировал: %s", context.uri, note)

        # Уровень 5 запускался и упал (MinerU отклонил задачу — на проде это
        # 409 с нехваткой памяти видеокарты, — не дал блоков, не хватило
        # срока): скан тоже остался плоским OCR, и тоже молча.
        layout_failed = (
            settings.PARSE_LAYOUT_UNAVAILABLE_NOTE
            and (context.kind == filetypes.KIND_IMAGE or classification.source == SOURCE_RASTER)
            and any(a.level == 5 and a.error for a in attempts)
        )
        if ((layout_unavailable or layout_failed) and best.is_fallback
                and LAYOUT_UNAVAILABLE not in best.degraded):
            # Плоский OCR вместо разбора с таблицами — из-за сервиса, а не из-за
            # документа. Имя пометки не входит в советы RAG: документ виден
            # неполным, а запрос к базе по `degraded` находит его для
            # повторного разбора.
            best.degraded.append(LAYOUT_UNAVAILABLE)
            logger.warning("Разбор %s остался на OCR: уровень 5 не дал результата", context.uri)

        # Старшинство выдано авансом: лист ещё не прочитан. Лучший фоллбэк
        # уезжает вместе с результатом, и после чтения листа моделью объём
        # сверяется заново — уже по тому, что чертёжная ветка принесла.
        reserve: Optional[ParseResult] = None
        if (sheet_read_later and not best.is_fallback
                and not self._keeps_content(text_chars(best), fallback_chars)):
            fallbacks = [c for c in candidates if c[0].is_fallback or c[0] is substitute]
            if fallbacks:
                reserve = max(fallbacks, key=lambda c: (text_chars(c[0]), c[1].value))[0]
                best.fallback_reserve = reserve
                logger.info(
                    "Лист-чертёж %s: разбор с %d символами оставлен старшим — лист "
                    "прочитает чертёжная ветка; %s (%d символов) в запасе",
                    context.uri, text_chars(best), reserve.parser_name, text_chars(reserve),
                )

        best.ladder = {
            "chosen_level": best_strategy.level,
            "chosen_strategy": best_strategy.name,
            "threshold": self.threshold,
            "classification": classification.as_dict(),
            "attempts": [a.as_dict() for a in attempts],
            "fallback_won": fallback_won,
            "degraded": list(best.degraded),
        }
        if fast_cut:
            best.ladder["fast_pass"] = _fast_pass_report(fast_cut, fast_ocr_pixels)
        if reserve is not None:
            best.ladder["drawing_deferred"] = {
                "reserve_strategy": reserve.parser_name,
                "reserve_chars": text_chars(reserve),
            }
        logger.info(
            "Выбран уровень %d (%s) с оценкой %.3f из %d попыток",
            best_strategy.level, best_strategy.name, best_score.value, len(attempts),
        )
        return best

    def _fast_pass_unread(self, context: DocumentContext, cut: List[int], pixels: int) -> ParseResult:
        """
        Быстрый проход, лист крупнее FAST_PASS_DRAWING_OCR_MAX_PIXELS и других
        уровней до 4 нет: разбор без текста лестницы. Страницы листов
        учтены (`confirmed_blank_pages`): их содержание до полного чтения — карточка
        штампа, а сам документ помечен `partial` (`drawing_reading`). Пометки
        TEXT_NOT_READ / PAGE_COVERAGE_UNKNOWN здесь нельзя: RAG
        (`parser/completeness.py`) считает такой разбор неполным — без
        флага проверки качества это ручная проверка, с ним — `parse_incomplete`
        без очереди полного чтения. На 2 ТБ это залило бы очередь проверки.
        Почему текста нет — в `ladder.fast_pass.ocr_skipped_pixels`.
        """
        total = context.source_page_count or 1
        result = ParseResult(
            blocks=[],
            is_fallback=True,
            parser_name=PlainOcrStrategy.name,
            source_kind="image" if context.kind == filetypes.KIND_IMAGE else "scanned_pdf",
            page_count=total,
            source_page_count=total,
            confirmed_blank_pages=list(range(1, total + 1)),
        )
        result.ladder = {
            "chosen_level": PlainOcrStrategy.level,
            "chosen_strategy": PlainOcrStrategy.name,
            "threshold": self.threshold,
            "classification": context.classification.as_dict(),
            "attempts": [],
            "fallback_won": False,
            "degraded": [],
            "fast_pass": _fast_pass_report(cut, pixels),
        }
        return result

    @staticmethod
    def _keeps_content(chars: int, fallback_chars: int) -> bool:
        """Структурный разбор не потерял текст относительно фоллбэка."""
        if fallback_chars <= 0:
            return True
        return chars >= fallback_chars * settings.LADDER_CONTENT_KEEP_RATIO

    # ------------------------------------------------------------ внутреннее
    def _applicable(self, context: DocumentContext) -> List[Strategy]:
        applicable: List[Strategy] = []
        for strategy in self.strategies:
            try:
                if strategy.applicable(context):
                    applicable.append(strategy)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Проверка применимости %s не удалась: %s", strategy.name, exc
                )
        return applicable


class LadderParserProvider(DocumentParserProvider):
    """
    Провайдер разбора поверх лестницы. Подставляется вместо прямого вызова
    MinerU, поэтому задача обработки документа не знает про уровни вовсе.
    """

    def __init__(self, storage=None, router: Optional[LadderRouter] = None):
        self.storage = storage
        # Хранилище одно на задачу: и контекст документа, и уровни лестницы
        # работают через него, а не заводят каждый своё.
        self.router = router or LadderRouter(storage=storage)

    def parse(
        self, uri: str, file_type: str, metadata: Optional[Dict[str, Any]] = None
    ) -> ParseResult:
        context = DocumentContext(
            uri=uri, file_type=file_type, metadata=metadata, storage=self.storage
        )
        return self.router.parse(context)
