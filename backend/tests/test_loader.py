"""Tests for the CSV loader."""

from __future__ import annotations

import io

import pytest

from app.data.loader import detect_file_encoding, load_csv
from app.utils.errors import DataError


def test_loads_utf8_csv(sample_csv_bytes: bytes) -> None:
    dataset = load_csv(sample_csv_bytes, source_name="sample.csv")
    assert dataset.n_rows == 4
    assert dataset.n_cols == 4
    assert dataset.encoding in {"utf-8", "utf-8-sig"}
    assert dataset.delimiter == ","


def test_loads_semicolon_delimited() -> None:
    raw = b"a;b;c\n1;2;3\n4;5;6\n"
    dataset = load_csv(raw)
    assert dataset.n_rows == 2
    assert dataset.delimiter == ";"


def test_loads_cp1252_with_smart_quotes() -> None:
    raw = "name,quote\nAlice,“hello”\n".encode("cp1252")
    dataset = load_csv(raw)
    assert dataset.n_rows == 1
    assert "hello" in dataset.df.iloc[0]["quote"]


def test_detects_encoding_beyond_the_start_of_the_file(tmp_path) -> None:
    # Issue #8: an Excel export that is plain ASCII until byte 7,635 and then has a cp1252 "Ã".
    path = tmp_path / "excel.csv"
    path.write_bytes(b"name,note\n" + b"Ana,ok\n" * 1089 + "S\u00c3O PAULO,sim\n".encode("cp1252"))
    raw = path.read_bytes()
    assert raw.index(0xC3) > 7600
    assert detect_file_encoding(str(path)) == "cp1252"
    assert load_csv(raw).df["name"].iloc[-1] == "SÃO PAULO"


def test_utf8_character_across_a_read_boundary_is_not_mistaken_for_cp1252(tmp_path) -> None:
    for pad in (4095, (1 << 20) - 1):  # the old sample size, and the chunk size
        path = tmp_path / f"{pad}.csv"
        path.write_bytes(b"a" * pad + "é,x\n1,2\n".encode())
        assert detect_file_encoding(str(path)) == "utf-8", pad


def test_loads_utf16_and_utf8_with_a_byte_order_mark() -> None:
    text = "name\tcity\nJosé\tKöln\n"
    for encoding, detected in (("utf-16", "utf-16"), ("utf-8-sig", "utf-8-sig")):
        dataset = load_csv(text.encode(encoding))
        assert dataset.encoding == detected and list(dataset.df.columns) == ["name", "city"]
        assert dataset.df.iloc[0].tolist() == ["José", "Köln"]


def test_rejects_empty_input() -> None:
    with pytest.raises(DataError):
        load_csv(b"")


def test_accepts_filelike() -> None:
    buf = io.BytesIO(b"a,b\n1,2\n3,4\n")
    dataset = load_csv(buf, source_name="buf.csv")
    assert dataset.n_rows == 2
