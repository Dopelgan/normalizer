"""
Модели контракта RAG <-> Parser (PARSER API SPEC DRAFT 2026-09-07,
изменения контракта от 2026-09-22 — см. docs/PARSER-CONTRACT-CHANGES.md).

Правила контракта, которые здесь закодированы:

* наружу отдаются `document_metadata` + `fragments`;
* все обязательные поля присутствуют в JSON, даже если значение `null`
  (поэтому нигде не используется `exclude_none`);
* `confidence` и `completeness` лежат в диапазоне [0, 1];
* `position.bbox` — нормализованные координаты [x1, y1, x2, y2] в [0, 1];
* поля доступа (container / legal_entity / sensitivity) Parser не формирует;
* синхронная ручка работает с `dialog_id`, фоновая — только с `event_id`:
  в фоне диалога нет, а событие жизненного цикла есть;
* ошибка — объект с кодом причины, а не строка: по строке потребитель не
  может решить, повторять запрос или отправлять файл человеку.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import (
    BaseModel, ConfigDict, Field, field_serializer, field_validator, model_serializer, model_validator,
)

FragmentType = Literal["text", "table", "formula", "drawing", "image", "structured"]
DocumentStatus = Literal["pending", "indexed", "error"]
RequestStatus = Literal["queued", "processing", "completed", "partial", "error"]
Operation = Literal["create", "update"]
# Итог разбора одного файла. Отличается от `DocumentStatus`: тот описывает
# состояние записи в хранилище, а этот — чем закончился именно этот разбор.
DocumentOutcome = Literal["completed", "partial", "error"]

# Минимальный набор кодов причины по контракту. Список расширяемый, но
# сужать его нельзя: потребитель принимает решение о повторе по коду.
ReasonCode = Literal[
    "SOURCE_NOT_FOUND",
    "SOURCE_READ_ERROR",
    "UNSUPPORTED_FORMAT",
    "OCR_FAILED",
    "EXTRACTION_FAILED",
    "TABLE_EXTRACTION_FAILED",
    "PARSER_TIMEOUT",
    "INTERNAL_ERROR",
]

FactKind = Literal[
    "number", "range", "date", "duration", "text", "boolean", "identifier", "enum"
]
FactOperator = Literal["=", "<=", ">=", "<", ">", "range"]


def _iso_utc(value: datetime) -> str:
    """ISO-8601 с суффиксом Z, как в примерах контракта."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ===========================================================================
# Ошибка
# ===========================================================================

class ParserError(BaseModel):
    """
    Структурированная ошибка разбора.

    `retryable` отвечает на единственный вопрос потребителя: повторять или
    нет. Неподдерживаемый формат повторять бессмысленно, недоступное
    хранилище — наоборот.
    """

    reason_code: ReasonCode = "INTERNAL_ERROR"
    message: str = ""
    retryable: bool = False
    attempt: int = Field(1, ge=1)

    @classmethod
    def coerce(cls, value: Any) -> Optional["ParserError"]:
        """
        Приводит к объекту то, что пришло строкой.

        Нужно ради совместимости: в Redis могут лежать документы, сложенные
        до перехода на объект ошибки, и терять их из-за формата нельзя.
        """
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(**value)
        return cls(reason_code="INTERNAL_ERROR", message=str(value))


# ===========================================================================
# Вложенные структуры фрагмента
# ===========================================================================

class SourceSpan(BaseModel):
    """[char_start, char_end) в Unicode code points исходного блока."""

    source_unit_id: str = Field(min_length=1)
    page: int = Field(ge=0)
    sheet: Optional[str] = None
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self):
        if self.char_end < self.char_start:
            raise ValueError("char_end меньше char_start")
        return self


class RecognitionLine(BaseModel):
    """
    Одна распознанная строка фрагмента (флаг `RECOGNITION_LINES`).

    `bbox` — в тех же долях страницы, что `position.bbox`. `confidence`
    нет у векторного текстового слоя (текст взят из файла). `rotation` —
    наклон строки в градусах против часовой, только если он больше 5°.
    `page` — только у строки соединённого фрагмента, лежащей не на
    `position.page`.
    """

    text: str
    bbox: List[float]
    source: str          # text_layer | ocr_layer | mineru | tesseract
    confidence: Optional[float] = Field(None, ge=0, le=1)
    rotation: Optional[float] = None
    page: Optional[int] = Field(None, ge=0)

    @model_serializer(mode="wrap")
    def _drop_absent(self, handler):
        # Необязательные ключи не пишутся вовсе: строк на странице сотни,
        # и `null` в каждой удваивал бы выдачу.
        data = handler(self)
        return {k: v for k, v in data.items() if v is not None or k in ("text", "bbox", "source")}


# Поля положения, которых нет у старых потребителей: при значении None они
# не попадают в JSON, и выдача с выключенным `RECOGNITION_LINES` совпадает
# с прежней байт в байт.
_POSITION_OPTIONAL = ("lines", "page_size", "page_rotation")


class Position(BaseModel):
    """Положение фрагмента в исходном документе."""

    page: int = Field(..., ge=0)
    sheet: Optional[str] = None
    bbox: List[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    order: Optional[int] = None
    page_start: Optional[int] = Field(None, ge=0)
    page_end: Optional[int] = Field(None, ge=0)
    source_spans: List[SourceSpan] = Field(default_factory=list)
    offset_reference: Literal["extracted_block_unicode_codepoints_v1"] = "extracted_block_unicode_codepoints_v1"
    text_offsets_exact: bool = False
    bbox_exact: bool = False
    # Строки фрагмента с рамками, размер страницы [ширина, высота] в
    # единицах источника (pt у PDF и MinerU, px у растра Tesseract) и
    # поворот текста страницы (0/90/180/270). Только при RECOGNITION_LINES.
    lines: Optional[List[RecognitionLine]] = None
    page_size: Optional[List[float]] = None
    page_rotation: Optional[int] = None

    @model_serializer(mode="wrap")
    def _drop_absent(self, handler):
        data = handler(self)
        for key in _POSITION_OPTIONAL:
            if data.get(key) is None:
                data.pop(key, None)
        return data

    @model_validator(mode="after")
    def _check_range(self):
        if (self.page_start is None) != (self.page_end is None):
            raise ValueError("Нужны обе границы страниц")
        if self.page_start is not None and self.page_end < self.page_start:
            raise ValueError("page_end меньше page_start")
        return self

    @field_validator("bbox")
    @classmethod
    def _normalize_bbox(cls, v: List[float]) -> List[float]:
        if not v:
            return [0.0, 0.0, 1.0, 1.0]
        if len(v) != 4:
            raise ValueError(f"bbox должен содержать 4 координаты, получено {len(v)}")
        x1, y1, x2, y2 = (float(c) for c in v)
        # Порядок координат приводим к (левый-верх, правый-низ) и зажимаем в [0,1].
        lo_x, hi_x = min(x1, x2), max(x1, x2)
        lo_y, hi_y = min(y1, y2), max(y1, y2)
        clamp = lambda c: max(0.0, min(1.0, c))  # noqa: E731
        return [clamp(lo_x), clamp(lo_y), clamp(hi_x), clamp(hi_y)]


class Provenance(BaseModel):
    """
    Происхождение фрагмента: чем получен и из какого источника.

    `source_file_id` и `source_page` добавлены контрактом: без них RAG не
    может открыть страницу-доказательство и не отличает повторный разбор
    того же файла от нового документа.
    """

    method: str          # cad_source | text_layer_extraction | mineru_ocr | ...
    # Уровень лестницы стратегий, 1..7 по возрастанию стоимости:
    # 1 исходник САПР, 2 текстовый слой, 3 табличный разбор,
    # 4 распознавание без структуры, 5 детекция областей,
    # 6 восстановление растра плюс 5, 7 мультимодальная модель.
    strategy_level: int = Field(..., ge=1, le=7)
    source: str          # vector_pdf | scanned_pdf | document_parser | drawing | ...
    source_file_id: Optional[str] = None
    source_page: Optional[int] = None
    source_unit_id: Optional[str] = None
    processing_profile_version: Optional[str] = None


class GraphNode(BaseModel):
    id: str
    type: str
    name: str


class Relation(BaseModel):
    source: str
    target: str
    type: str


class TableData(BaseModel):
    model_config = ConfigDict(extra="allow")

    headers: List[str] = Field(default_factory=list)
    rows: List[List[Any]] = Field(default_factory=list)
    total_row: Optional[Dict[str, Any]] = None
    table_id: Optional[str] = None
    row_start: int = Field(0, ge=0)
    row_end: Optional[int] = Field(None, ge=0)

    @model_validator(mode="after")
    def _row_range(self):
        if self.row_end is None:
            self.row_end = self.row_start + len(self.rows)
        if self.row_end != self.row_start + len(self.rows):
            raise ValueError("Диапазон строк не соответствует переданной таблице")
        return self


class FormulaData(BaseModel):
    """Разобранное выражение формулы (`content.parsed_expression`)."""

    base_var: str = ""
    operations: List[Dict[str, Any]] = Field(default_factory=list)


class DimensionLink(BaseModel):
    """
    К чему относится величина листа (`DRAWING_DIMENSION_LINKS`): что она
    измеряет, рамка измеряемого элемента и линия от надписи к нему (концы
    размерной линии или выноски). Координаты — доли выправленного листа,
    как у `DrawingField.bbox`.
    """

    target_label: str
    target_bbox: List[float]
    leader: List[List[float]] = Field(default_factory=list)
    method: Literal["vector", "vlm", "raster"]
    confidence: float = Field(0.0, ge=0, le=1)
    # Геометрия размерной линии на растре (DRAWING_DIMENSION_GEOMETRY,
    # `method: "raster"`): вид величины, ось и длина размерной линии в
    # пикселях листа, роль по виду, точки на кромках элемента (дальние концы
    # выносных) и согласие масштаба внутри вида. Без флага ключей нет вовсе.
    dimension_kind: Optional[Literal["linear", "diameter", "radius"]] = None
    axis: Optional[Literal["horizontal", "vertical"]] = None
    span_px: Optional[int] = None
    extent_role: Optional[Literal["overall", "edge", "inner"]] = None
    edges: Optional[List[List[float]]] = None
    scale_ok: Optional[bool] = None

    @model_serializer(mode="wrap")
    def _without_unset_geometry(self, handler):
        data = handler(self)
        for key in ("dimension_kind", "axis", "span_px", "extent_role", "edges", "scale_ok"):
            if isinstance(data, dict) and data.get(key) is None:
                data.pop(key, None)
        return data


class DrawingField(BaseModel):
    """Структурированное поле чертежа."""

    category: str
    value: str
    tolerance: Optional[str] = None
    nature: Literal["executive", "reference", "tool_provided"] = "executive"
    # Пусто, когда единица не названа и не следует из категории. Подставлять
    # «мм» по умолчанию нельзя: так помечался и текст, у которого единицы нет.
    unit: str = ""
    confidence: float = Field(0.0, ge=0, le=1)
    confirmed: bool = False
    bbox: List[float] = Field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])
    source_of_tolerance: Literal[
        "explicit", "general_tolerance_table", "fit_notation", "unknown"
    ] = "unknown"
    provenance: Literal[
        "detected_from_annotation", "reference_table", "expert_verified",
        "full_page_ocr", "vector_text_layer",
    ] = "detected_from_annotation"
    # Сведение прочтений (DRAWING_READINGS_RECONCILED): все прочтения поля
    # разными проходами `[{"source", "value"}]` и согласие между ними —
    # «vector» (значение из текстового слоя), «agreed», «single», «conflict».
    # Без флага ключей нет в ответе вовсе (см. `_without_unset_readings`).
    readings: Optional[List[Dict[str, str]]] = None
    agreement: Optional[Literal["vector", "agreed", "single", "conflict"]] = None
    # Связь величины с измеряемым элементом (DRAWING_DIMENSION_LINKS). Без
    # флага и без найденной связи ключа нет в ответе вовсе.
    link: Optional[DimensionLink] = None
    # Размещение на странице (DRAWING_FIELD_PLACEMENT_V2). `bbox_exact` —
    # рамка стоит на самой надписи (иначе это область, где её прочли);
    # `alternatives` — другие прочтения той же надписи; `needs_review` —
    # прочтения расходятся или запись похожа на ошибку распознавания;
    # `low_quality` — прочтение сомнительное, просмотру его прятать.
    # Без флага ключей нет в ответе вовсе.
    bbox_exact: Optional[bool] = None
    alternatives: Optional[List[str]] = None
    needs_review: Optional[bool] = None
    low_quality: Optional[bool] = None
    # Рамка поля — не место надписи (DRAWING_BLOCK_CLEANUP): прочитано в
    # области на пол-листа, рамка снята ([0, 0, 1, 1]), рисовать её нельзя.
    # Без флага ключа нет в ответе вовсе.
    placeable: Optional[bool] = None
    # Фамилия в графе подписанта не сверена со списком подписантов
    # (DRAWING_LEXICON_FIX): ни на кого не похожа или похожа на двоих.
    # Прочтение остаётся как было. Без флага ключа нет в ответе вовсе.
    unverified_signer: Optional[bool] = None

    @model_serializer(mode="wrap")
    def _without_unset_readings(self, handler):
        data = handler(self)
        for key in ("readings", "agreement", "link", "bbox_exact", "alternatives",
                    "needs_review", "low_quality", "placeable", "unverified_signer"):
            if isinstance(data, dict) and data.get(key) is None:
                data.pop(key, None)
        return data


class Content(BaseModel):
    """
    Содержимое фрагмента. Ключи присутствуют всегда — какой именно заполнен,
    определяется полем `type` фрагмента.
    """

    text: Optional[str] = None
    table_data: Optional[TableData] = None
    image_ref: Optional[str] = None
    formula_mathml: Optional[str] = None
    parsed_expression: Optional[FormulaData] = None
    structured_drawing_fields: Optional[List[DrawingField]] = None
    structured_payload: Optional[Dict[str, Any]] = None


# ===========================================================================
# Извлечённые факты
# ===========================================================================

class FactValue(BaseModel):
    """
    Значение факта. `raw` хранит исходную запись — она остаётся
    доказательством, когда разбор числа спорный.

    Выдумывать значение или единицу, которых нет в документе, нельзя:
    пустое поле честнее подставленного по умолчанию.
    """

    kind: FactKind
    raw: str
    number: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    unit: Optional[str] = None
    operator: Optional[FactOperator] = None

    @field_validator("unit")
    @classmethod
    def _empty_unit_is_none(cls, v: Optional[str]) -> Optional[str]:
        return v or None

    @field_validator("max")
    @classmethod
    def _ordered_range(cls, v: Optional[float], info) -> Optional[float]:
        low = info.data.get("min")
        if v is not None and low is not None and v < low:
            raise ValueError("max диапазона меньше min")
        return v


class ExtractedFact(BaseModel):
    """
    Явно извлечённое значение из фрагмента.

    Parser извлекает факт, но не решает, нужен ли он для конкретного
    пользовательского вопроса: отбор — работа RAG.
    """

    fact_id: str
    fragment_id: str
    # Расширяемый ключ типа факта: фиксированного списка под один проект нет.
    key: str = "document.parameter"
    label: str = ""
    value: FactValue
    confidence: float = Field(1.0, ge=0, le=1)
    confirmed: Optional[bool] = None
    # Координаты внутри фрагмента: для таблиц — {row, column, header}.
    # Без них факт из таблицы нельзя показать в исходной ячейке.
    provenance: Optional[Dict[str, Any]] = None


# ===========================================================================
# Фрагмент и документ
# ===========================================================================

class Fragment(BaseModel):
    fragment_id: str
    type: FragmentType
    content: Content
    position: Optional[Position] = None
    section_title: Optional[str] = None
    confidence: float = Field(..., ge=0, le=1)
    completeness: Optional[float] = Field(..., ge=0, le=1)
    provenance: Provenance
    extracted_facts: List[ExtractedFact] = Field(default_factory=list)
    graph_nodes: List[GraphNode] = Field(default_factory=list)
    relations: List[Relation] = Field(default_factory=list)
    section_path: List[str] = Field(default_factory=list)
    review_required: bool = False
    warnings: List[str] = Field(default_factory=list)
    missing_regions: List[Dict[str, Any]] = Field(default_factory=list)
    completeness_mechanisms: Dict[str, Any] = Field(default_factory=dict)
    structure_score: Optional[float] = Field(None, ge=0, le=1)


class DocumentMetadata(BaseModel):
    doc_id: str
    doc_version: Optional[str] = None
    language: str = "ru"
    source_path: str = ""
    updated_at: Optional[datetime] = None
    status: DocumentStatus = "pending"

    @field_serializer("updated_at")
    def _ser_updated_at(self, value: Optional[datetime], _info) -> Optional[str]:
        return _iso_utc(value) if value else None


class DocumentResult(BaseModel):
    """
    Результат по одному файлу.

    `processed_pages` и `failed_pages` заполняются всегда, а не только при
    `status: partial`: по ним потребитель индексирует разобранное и ставит
    файл на проверку, не гадая, что именно пропало.
    """

    s3_fileid: str
    status: DocumentOutcome = "completed"
    # `sha256:<hex>` содержимого файла и нормализованного текста. Второй
    # отвечает на вопрос «изменился ли смысл», когда байты файла изменились.
    content_hash: Optional[str] = None
    normalized_content_hash: Optional[str] = None
    mime_type: Optional[str] = None
    pages: Optional[int] = None
    processed_pages: List[int] = Field(default_factory=list)
    failed_pages: List[int] = Field(default_factory=list)
    # Страница ожидается, но нет ни результата, ни подтверждённого отказа.
    unknown_pages: List[int] = Field(default_factory=list)
    document_metadata: DocumentMetadata
    fragments: List[Fragment] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    schema_version: Literal["2.0"] = "2.0"
    processing_profile_version: Optional[str] = None
    review_required: bool = False
    # Текст документа неполон — отдельно от вызова человека. Эти две вещи
    # разошлись: качество разбора человека не касается (он решает только
    # размещение, имя и редакцию), поэтому `review_required` у неполного
    # документа снимается. Потребителю от этого полнота текста стала не видна,
    # и документ с непрочитанными страницами проходил у него как полный.
    # ``None`` — старая запись, признака в ней нет.
    text_incomplete: Optional[bool] = None
    # Страницы с блоками, но без прочитанного текста. Отдельно от
    # `unknown_pages`: покрытие страниц у них полное, не прочитан текст.
    unread_text_pages: List[int] = Field(default_factory=list)
    error: Optional[ParserError] = None
    # Отпечаток сборки разбора (NORMALIZER_FINGERPRINT_REPARSE):
    # {"release_sha", "settings_sha256"}. Без флага ключа в ответе нет вовсе.
    build_fingerprint: Optional[Dict[str, str]] = None
    # Двухфазное чтение чертежей (DRAWING_TWO_PHASE): "partial" — листы
    # прочитаны текстом лестницы и одним штампом, полное чтение отложено;
    # "full" — выполнено запрошенное полное чтение. ``None`` — прежний разбор
    # или без чертежей: ключа в ответе нет, старый потребитель видит тот же JSON.
    drawing_reading: Optional[Literal["partial", "full"]] = None

    @field_validator("error", mode="before")
    @classmethod
    def _error_object(cls, v: Any) -> Any:
        return ParserError.coerce(v)

    @model_serializer(mode="wrap")
    def _without_unset_fingerprint(self, handler):
        data = handler(self)
        if isinstance(data, dict):
            # Необязательные ключи без значения не выводятся: ответ без флагов
            # байт в байт прежний.
            for key in ("build_fingerprint", "drawing_reading"):
                if data.get(key) is None:
                    data.pop(key, None)
        return data


# ===========================================================================
# Ответы ручек
# ===========================================================================

class ParseResponse(BaseModel):
    """
    Ответ синхронной ручки POST /internal/v1/parse.

    `dialog_id` здесь остаётся: синхронный разбор вызывается из
    пользовательского диалога.
    """

    request_id: str
    dialog_id: str
    documents: List[DocumentResult] = Field(default_factory=list)


class SyncPendingResponse(BaseModel):
    """
    Ответ 504 синхронной ручки: работа не уложилась в таймаут.

    Это по-прежнему синхронный ответ, поэтому `dialog_id` в нём есть.
    Готовый результат забирается по /internal/v1/parse/results/{request_id}.
    """

    request_id: str
    dialog_id: str
    status: RequestStatus
    documents: List[DocumentResult] = Field(default_factory=list)
    error: Optional[ParserError] = None

    @field_validator("error", mode="before")
    @classmethod
    def _error_object(cls, v: Any) -> Any:
        return ParserError.coerce(v)


class BackgroundAcceptedResponse(BaseModel):
    """
    Ответ POST /internal/v1/parse/background (202 Accepted).

    `dialog_id` из фонового контракта убран: связь события, запроса и
    результата держит `event_id`, пришедший от Backend через RAG, и заменять
    его новым идентификатором нельзя.

    `operation` — общая операция пакета. Когда файлы просят разное, общей
    операции нет, и поле приходит пустым: выдумывать её нельзя.
    """

    request_id: str
    event_id: str = ""
    operation: Optional[Operation] = None
    accepted: bool = True
    status: RequestStatus = "queued"


class ResultsResponse(BaseModel):
    """
    Envelope фонового результата: и для поллинга
    GET /internal/v1/parse/results/{request_id}, и для отправки в
    POST /internal/v1/parser/results на стороне RAG.
    """

    request_id: str
    event_id: str = ""
    operation: Optional[Operation] = None
    status: RequestStatus
    documents: List[DocumentResult] = Field(default_factory=list)
    error: Optional[ParserError] = None

    @field_validator("error", mode="before")
    @classmethod
    def _error_object(cls, v: Any) -> Any:
        return ParserError.coerce(v)
