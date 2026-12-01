"""
Опознание зашифрованного (защищённого паролем) файла по заголовкам.

Проверки дешёвые: документ не расшифровывается и не разбирается целиком —
читаются только служебные части контейнера. Ответ:

* `True`  — файл защищён паролем на открытие;
* `False` — признаков шифрования нет;
* `None`  — формат не из тех, что умеем проверять, или контейнер не прочитан.

PDF, защищённый только паролем владельца (запрет печати или правки), без
пароля открывается и читается — для нас он не зашифрован.
"""
from __future__ import annotations

import io
import struct
import zipfile
from typing import Dict, List, Optional

_CFB_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = b"PK\x03\x04"

# Особые номера секторов в таблице размещения CFB.
_ENDOFCHAIN = 0xFFFFFFFE
_MAX_SECTOR = 0xFFFFFFFA

# Сколько байт потока книги XLS просматривать в поисках FILEPASS. Запись
# стоит сразу за BOF, так что хватает с большим запасом.
_XLS_SCAN_LIMIT = 256 * 1024


def detect_encryption(data: bytes, extension: str) -> Optional[bool]:
    """Защищён ли файл паролем на открытие. Решение — по сигнатуре байтов."""
    if not data:
        return None
    extension = (extension or "").lower().lstrip(".")
    try:
        if data[:5] == b"%PDF-" or extension == "pdf":
            return _pdf_encrypted(data)
        if data[:8] == _CFB_MAGIC:
            return _cfb_encrypted(data, extension)
        if data[:4] == _ZIP_MAGIC:
            return _zip_encrypted(data)
    except Exception:  # noqa: BLE001 — непрочитанный заголовок: «не знаем»
        return None
    return None


# ------------------------------------------------------------------ PDF
def _pdf_encrypted(data: bytes) -> Optional[bool]:
    try:
        import pymupdf
    except ImportError:  # pragma: no cover — библиотеки может не быть
        return None
    document = pymupdf.open(stream=data, filetype="pdf")
    try:
        # needs_pass — нужен пароль пользователя. Только пароль владельца
        # (is_encrypted при needs_pass=False) открытию не мешает.
        return bool(document.needs_pass)
    finally:
        document.close()


# ------------------------------------------------------------------ ZIP
def _zip_encrypted(data: bytes) -> Optional[bool]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        # Бит 0 флагов общего назначения — запись зашифрована (ZipCrypto/AES).
        if any(info.flag_bits & 0x1 for info in infos):
            return True
        # OpenDocument шифрует части сам, а флаг zip не ставит: признак —
        # описание шифрования в манифесте.
        if "META-INF/manifest.xml" in archive.namelist():
            manifest = archive.read("META-INF/manifest.xml")
            if b"encryption-data" in manifest:
                return True
    return False


# ------------------------------------------------------------------ CFB (OLE2)
def _cfb_encrypted(data: bytes, extension: str) -> Optional[bool]:
    cfb = _Cfb(data)
    names = cfb.names()
    # Зашифрованный DOCX/XLSX/XLSM — это не zip, а контейнер CFB с потоками
    # EncryptionInfo и EncryptedPackage (MS-OFFCRYPTO).
    if "encryptedpackage" in names or "encryptioninfo" in names:
        return True
    if "worddocument" in names:
        return _doc_encrypted(cfb.read("worddocument", 64))
    if "workbook" in names or "book" in names:
        stream = "workbook" if "workbook" in names else "book"
        return _xls_encrypted(cfb.read(stream, _XLS_SCAN_LIMIT))
    # Контейнер CFB без знакомых потоков — проверить нечем.
    return None


def _doc_encrypted(fib: Optional[bytes]) -> Optional[bool]:
    """Флаги FIB документа Word 97-2003: fEncrypted (0x0100), fObfuscated."""
    if not fib or len(fib) < 12:
        return None
    ident, = struct.unpack_from("<H", fib, 0)
    if ident != 0xA5EC:
        return None
    flags, = struct.unpack_from("<H", fib, 0x0A)
    return bool(flags & 0x0100)


def _xls_encrypted(stream: Optional[bytes]) -> Optional[bool]:
    """Ищет запись FILEPASS (0x002F) в глобальной части книги до её EOF."""
    if not stream or len(stream) < 4:
        return None
    offset = 0
    first = True
    while offset + 4 <= len(stream):
        kind, size = struct.unpack_from("<HH", stream, offset)
        if first:
            # Книга начинается записью BOF (0x0809 в BIFF8, 0x0409 и др. раньше).
            if kind & 0xFF != 0x09:
                return None
            first = False
        elif kind == 0x002F:
            return True
        elif kind == 0x000A:  # EOF глобальной части: FILEPASS не встретился
            return False
        offset += 4 + size
    return None


class _Cfb:
    """Минимальный читатель контейнера CFB: каталог и начало потоков."""

    def __init__(self, data: bytes):
        if len(data) < 512:
            raise ValueError("короткий заголовок CFB")
        self.data = data
        shift, mini_shift = struct.unpack_from("<HH", data, 0x1E)
        if not 7 <= shift <= 16 or not 1 <= mini_shift < shift:
            raise ValueError("непонятный размер сектора CFB")
        self.sector = 1 << shift
        self.mini_sector = 1 << mini_shift
        (fat_count, self.dir_start, _, self.mini_cutoff, mini_fat_start,
         mini_fat_count, difat_start, difat_count) = struct.unpack_from(
            "<IIIIIIII", data, 0x2C
        )
        self.fat = self._load_fat(fat_count, difat_start, difat_count)
        self.entries = self._load_directory()
        root = self.entries[0] if self.entries else None
        self.mini_stream_start = root["start"] if root else _ENDOFCHAIN
        self.mini_stream_size = root["size"] if root else 0
        self.mini_fat_start = mini_fat_start
        self.mini_fat_count = mini_fat_count
        self._mini_fat: Optional[List[int]] = None

    # -- секторы
    def _sector_bytes(self, sid: int) -> bytes:
        start = (sid + 1) * self.sector
        return self.data[start:start + self.sector]

    def _load_fat(self, count: int, difat_start: int, difat_count: int) -> List[int]:
        sids = [s for s in struct.unpack_from("<109I", self.data, 0x4C)
                if s <= _MAX_SECTOR]
        per_sector = self.sector // 4 - 1
        sid, hops = difat_start, 0
        while sid <= _MAX_SECTOR and hops < max(difat_count, 0) + 1 and hops < 4096:
            chunk = self._sector_bytes(sid)
            if len(chunk) < self.sector:
                break
            values = struct.unpack_from(f"<{per_sector + 1}I", chunk)
            sids.extend(v for v in values[:per_sector] if v <= _MAX_SECTOR)
            sid = values[per_sector]
            hops += 1
        fat: List[int] = []
        for fat_sid in sids[:count or len(sids)]:
            chunk = self._sector_bytes(fat_sid)
            fat.extend(struct.unpack_from(f"<{len(chunk) // 4}I", chunk))
        return fat

    def _chain(self, start: int, table: List[int], limit: int) -> List[int]:
        chain: List[int] = []
        sid = start
        while sid <= _MAX_SECTOR and len(chain) < limit:
            chain.append(sid)
            if sid >= len(table):
                break
            sid = table[sid]
        return chain

    # -- каталог
    def _load_directory(self) -> List[Dict]:
        entries: List[Dict] = []
        for sid in self._chain(self.dir_start, self.fat, 4096):
            chunk = self._sector_bytes(sid)
            for pos in range(0, len(chunk) - 127, 128):
                raw = chunk[pos:pos + 128]
                length, = struct.unpack_from("<H", raw, 64)
                kind = raw[66]
                start, size = struct.unpack_from("<II", raw, 116)
                name = raw[:max(length - 2, 0)].decode("utf-16-le", "ignore")
                entries.append({"name": name, "type": kind, "start": start,
                                "size": size})
        return entries

    def names(self) -> Dict[str, Dict]:
        """Потоки (тип 2) по имени в нижнем регистре."""
        return {e["name"].lower(): e for e in self.entries if e["type"] == 2}

    # -- потоки
    def read(self, name: str, limit: int) -> Optional[bytes]:
        entry = self.names().get(name)
        if entry is None:
            return None
        size = min(entry["size"], limit)
        if entry["size"] < self.mini_cutoff:
            return self._read_mini(entry["start"], size)
        count = size // self.sector + 1
        body = b"".join(
            self._sector_bytes(sid) for sid in self._chain(entry["start"], self.fat, count)
        )
        return body[:size]

    def _read_mini(self, start: int, size: int) -> Optional[bytes]:
        if self._mini_fat is None:
            table: List[int] = []
            for sid in self._chain(self.mini_fat_start, self.fat,
                                   max(self.mini_fat_count, 1)):
                chunk = self._sector_bytes(sid)
                table.extend(struct.unpack_from(f"<{len(chunk) // 4}I", chunk))
            self._mini_fat = table
        container_sids = self._chain(
            self.mini_stream_start, self.fat,
            self.mini_stream_size // self.sector + 1,
        )
        container = b"".join(self._sector_bytes(s) for s in container_sids)
        count = size // self.mini_sector + 1
        body = b"".join(
            container[m * self.mini_sector:(m + 1) * self.mini_sector]
            for m in self._chain(start, self._mini_fat, count)
        )
        return body[:size]
