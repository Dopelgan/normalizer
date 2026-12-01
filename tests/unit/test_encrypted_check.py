"""
Явная проверка шифрования на QG-1 (флаг QG_ENCRYPTED_CHECK).

Все образцы собираются в тесте: двоичных файлов в репозитории нет.
"""
import io
import struct
import zipfile

import pytest

from core.config import settings
from core.gateway.profile import GatewayProfile
from core.gateway.service import ACCEPT, REJECT
from core.quality.encryption import detect_encryption
from core.quality.service import ENCRYPTED_MESSAGE, REASON_ENCRYPTED
from tests.unit.test_intake import gateway, pdf_bytes, quality


# --------------------------------------------------------------- образцы
def encrypted_pdf(user_pw: str = "user") -> bytes:
    pymupdf = pytest.importorskip("pymupdf")
    document = pymupdf.open(stream=pdf_bytes(), filetype="pdf")
    buffer = io.BytesIO()
    document.save(
        buffer,
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw=user_pw,
        owner_pw="owner",
        permissions=0,
    )
    document.close()
    return buffer.getvalue()


def _zip(parts: dict, stored_first: str = "") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        if stored_first:
            archive.writestr(stored_first, parts[stored_first], zipfile.ZIP_STORED)
        for name, body in parts.items():
            if name != stored_first:
                archive.writestr(name, body)
    return buffer.getvalue()


def encrypted_zip() -> bytes:
    """zipfile не пишет шифрованные записи — ставим бит 0 флагов вручную."""
    data = bytearray(_zip({"a.txt": b"secret " * 200}))
    for magic, offset in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):
        pos = data.find(magic)
        flags, = struct.unpack_from("<H", data, pos + offset)
        struct.pack_into("<H", data, pos + offset, flags | 0x1)
    return bytes(data)


def ods(encrypted: bool) -> bytes:
    entry = (
        '<manifest:file-entry manifest:full-path="content.xml" '
        'manifest:media-type="text/xml">'
        + ('<manifest:encryption-data manifest:checksum-type="SHA1/1K"/>'
           if encrypted else "")
        + "</manifest:file-entry>"
    )
    manifest = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<manifest:manifest xmlns:manifest='
        '"urn:oasis:names:tc:opendocument:xmlns:manifest:1.0">'
        + entry + "</manifest:manifest>"
    )
    return _zip(
        {
            "mimetype": b"application/vnd.oasis.opendocument.spreadsheet",
            "META-INF/manifest.xml": manifest.encode(),
            "content.xml": b"<office:document-content/>" + b" " * 600,
        },
        stored_first="mimetype",
    )


def cfb(streams: dict) -> bytes:
    """
    Минимальный контейнер CFB версии 3 (сектор 512 Б), собранный вручную:
    olefile в зависимостях нет. Потоки дополняются до 4096 Б, чтобы лежать
    в обычных секторах, а не в мини-потоке.
    """
    end, free, fatsect = 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFD
    bodies = [(name, body.ljust(4096, b"\0")) for name, body in streams.items()]
    entries_needed = 1 + len(bodies)
    dir_sectors = (entries_needed * 128 + 511) // 512
    # Раскладка: сектор 0 — FAT, затем каталог, затем потоки подряд.
    fat = [fatsect]
    dir_start = len(fat)
    fat += [dir_start + i + 1 for i in range(dir_sectors - 1)] + [end]
    starts = []
    for _, body in bodies:
        start = len(fat)
        count = len(body) // 512
        fat += [start + i + 1 for i in range(count - 1)] + [end]
        starts.append(start)
    assert len(fat) <= 128
    fat += [free] * (128 - len(fat))

    def entry(name: str, kind: int, start: int, size: int, child: int = free,
              right: int = free) -> bytes:
        raw = name.encode("utf-16-le") + b"\0\0"
        out = raw.ljust(64, b"\0")
        out += struct.pack("<HBB", len(raw), kind, 1)
        out += struct.pack("<III", free, right, child)
        out += b"\0" * 16 + b"\0" * 4 + b"\0" * 16
        out += struct.pack("<IIi", start, size, 0)
        return out

    directory = entry("Root Entry", 5, end, 0, child=1 if bodies else free)
    for index, ((name, body), start) in enumerate(zip(bodies, starts), start=1):
        right = index + 1 if index < len(bodies) else free
        directory += entry(name, 2, start, len(body), right=right)
    directory = directory.ljust(dir_sectors * 512, b"\0")

    header = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 16
    header += struct.pack("<HHHHH", 0x3E, 3, 0xFFFE, 9, 6) + b"\0" * 6
    header += struct.pack("<IIIIIIIII", 0, 1, dir_start, 0, 4096, end, 0, end, 0)
    header += struct.pack("<109I", 0, *([free] * 108))
    assert len(header) == 512
    fat_sector = struct.pack("<128I", *fat)
    return header + fat_sector + directory + b"".join(b for _, b in bodies)


def encrypted_ooxml() -> bytes:
    return cfb({"EncryptionInfo": b"\x04\x00\x04\x00", "EncryptedPackage": b"x" * 64})


def legacy_doc(encrypted: bool) -> bytes:
    fib = struct.pack("<HHHHHH", 0xA5EC, 0x00C1, 0, 0, 0,
                      0x0100 if encrypted else 0)
    return cfb({"WordDocument": fib})


def legacy_xls(encrypted: bool) -> bytes:
    stream = struct.pack("<HH", 0x0809, 16) + b"\0" * 16
    if encrypted:
        stream += struct.pack("<HH", 0x002F, 6) + b"\0" * 6
    stream += struct.pack("<HH", 0x000A, 0)
    return cfb({"Workbook": stream})


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.setattr(settings, "QG_ENCRYPTED_CHECK", True)


@pytest.fixture
def flag_off(monkeypatch):
    monkeypatch.setattr(settings, "QG_ENCRYPTED_CHECK", False)


# --------------------------------------------------------------- detect_encryption
class TestDetectEncryption:
    def test_pdf_with_user_password(self):
        assert detect_encryption(encrypted_pdf(), "pdf") is True

    def test_pdf_with_owner_password_only_is_not_encrypted(self):
        assert detect_encryption(encrypted_pdf(user_pw=""), "pdf") is False

    def test_plain_pdf(self):
        assert detect_encryption(pdf_bytes(), "pdf") is False

    def test_ooxml_in_cfb(self):
        assert detect_encryption(encrypted_ooxml(), "docx") is True
        assert detect_encryption(encrypted_ooxml(), "xlsx") is True

    def test_plain_docx(self):
        docx = pytest.importorskip("docx")
        buffer = io.BytesIO()
        docx.Document().save(buffer)
        assert detect_encryption(buffer.getvalue(), "docx") is False

    def test_legacy_doc_flag(self):
        assert detect_encryption(legacy_doc(True), "doc") is True
        assert detect_encryption(legacy_doc(False), "doc") is False

    def test_legacy_xls_filepass(self):
        assert detect_encryption(legacy_xls(True), "xls") is True
        assert detect_encryption(legacy_xls(False), "xls") is False

    def test_zip_flag_bit(self):
        assert detect_encryption(encrypted_zip(), "xlsx") is True
        assert detect_encryption(_zip({"a.txt": b"x" * 600}), "xlsx") is False

    def test_ods_manifest(self):
        assert detect_encryption(ods(True), "ods") is True
        assert detect_encryption(ods(False), "ods") is False

    def test_unknown_is_none(self):
        assert detect_encryption(b"a;b;c\n1;2;3\n", "csv") is None
        assert detect_encryption(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 10, "doc") is None


# --------------------------------------------------------------- QG-1
class TestQualityGateEncrypted:
    @pytest.mark.parametrize(
        "name,data",
        [
            ("x.pdf", encrypted_pdf),
            ("x.docx", encrypted_ooxml),
            ("x.xls", lambda: legacy_xls(True)),
            ("x.ods", lambda: ods(True)),
        ],
    )
    def test_rejected_with_own_code(self, flag_on, name, data):
        verdict = quality().technical_validation(name, data())
        assert verdict is not None
        assert verdict.outcome == REJECT
        assert verdict.stage == "QG-1"
        assert verdict.reason == ENCRYPTED_MESSAGE
        assert verdict.signals["reason_code"] == REASON_ENCRYPTED

    def test_owner_only_pdf_is_accepted(self, flag_on):
        data = encrypted_pdf(user_pw="")
        verdict = quality({"documents/x.pdf": data}).evaluate("x.pdf", "documents/x.pdf")
        assert verdict.outcome == ACCEPT

    def test_flag_off_keeps_old_behaviour(self, flag_off):
        # Без флага кода `encrypted` нет: XLS и ODS проходят QG-1, как раньше.
        assert quality().technical_validation("x.xls", legacy_xls(True)) is None
        assert quality().technical_validation("x.ods", ods(True)) is None
        verdict = quality().technical_validation("x.pdf", encrypted_pdf())
        assert verdict is None or "reason_code" not in verdict.signals


# --------------------------------------------------------------- маленький текст
class TestTinyText:
    csv = ("дата;сумма\n" + "2026-12-01;100\n" * 6).encode("utf-8")[:100]

    def test_csv_100_bytes_with_flag(self, flag_on):
        assert len(self.csv) == 100
        assert quality().technical_validation("x.csv", self.csv) is None
        assert gateway().size_layer(len(self.csv), "documents/x.csv") is None

    def test_csv_100_bytes_without_flag(self, flag_off):
        verdict = quality().technical_validation("x.csv", self.csv)
        assert verdict is not None and verdict.outcome == REJECT
        verdict = gateway().size_layer(len(self.csv), "documents/x.csv")
        assert verdict is not None and verdict.outcome == REJECT

    def test_empty_text_still_rejected(self, flag_on):
        verdict = quality().technical_validation("x.txt", b"")
        assert verdict is not None and verdict.outcome == REJECT

    def test_other_types_keep_512(self, flag_on):
        profile = GatewayProfile()
        assert profile.min_size_for("pdf") == 512
        assert profile.min_size_for("md") == 1
        verdict = gateway().size_layer(100, "documents/x.pdf")
        assert verdict is not None and verdict.outcome == REJECT
