import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from bankml.data import ingest
from bankml.data.ingest import (
    BANK_MARKETING,
    ensure_raw_data,
    extract_member,
    fetch_bytes,
    read_raw,
)
from bankml.exceptions import DataIngestionError
from tests.conftest import nested_zip


def test_extract_member_reads_nested_zip() -> None:
    archive = nested_zip("a;b\n1;2\n")
    content = extract_member(archive, inner_archive="bank.zip", member="bank-full.csv")
    assert content == b"a;b\n1;2\n"


def test_extract_member_missing_file_raises() -> None:
    archive = nested_zip("x", member="other.csv")
    with pytest.raises(DataIngestionError, match="does not contain"):
        extract_member(archive, inner_archive="bank.zip", member="bank-full.csv")


def test_extract_member_not_a_zip_raises() -> None:
    with pytest.raises(DataIngestionError):
        extract_member(b"not a zip", inner_archive="bank.zip", member="bank-full.csv")


def test_fetch_bytes_refuses_http() -> None:
    with pytest.raises(DataIngestionError, match="non-HTTPS"):
        fetch_bytes("http://example.com/data.zip")


def test_fetch_bytes_wraps_network_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise OSError("network down")

    monkeypatch.setattr("urllib.request.urlopen", boom)
    with pytest.raises(DataIngestionError, match="network down"):
        fetch_bytes("https://example.com/x.zip")


def test_ensure_raw_data_downloads_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def fake_fetch(url: str, **_kwargs: object) -> bytes:
        calls.append(url)
        return nested_zip("a;b\n1;2\n")

    monkeypatch.setattr(ingest, "fetch_bytes", fake_fetch)
    test_source = replace(BANK_MARKETING, csv_sha256=None)

    first = ensure_raw_data(tmp_path, test_source)
    second = ensure_raw_data(tmp_path, test_source)

    assert first == second == tmp_path / "bank-full.csv"
    assert first.read_text() == "a;b\n1;2\n"
    assert len(calls) == 1  # the second call used the cached file
    assert not list(tmp_path.glob("*.tmp"))  # no temp files left behind


def test_ensure_raw_data_checks_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest, "fetch_bytes", lambda *_a, **_k: nested_zip("a;b\n1;2\n"))
    good = hashlib.sha256(b"a;b\n1;2\n").hexdigest()
    source = replace(BANK_MARKETING, csv_sha256=good)
    assert ensure_raw_data(tmp_path, source).exists()

    wrong = replace(BANK_MARKETING, csv_sha256="0" * 64)
    with pytest.raises(DataIngestionError, match="Checksum mismatch"):
        ensure_raw_data(tmp_path / "other", wrong)
    assert not (tmp_path / "other" / "bank-full.csv").exists()


def test_read_raw_parses_semicolons_and_keeps_strings(raw_csv_path: Path) -> None:
    df = read_raw(raw_csv_path)
    assert df.shape == (6, 17)
    assert str(df["age"].dtype) == "int64"
    assert df.loc[2, "education"] == "unknown"  # not turned into NaN


def test_read_raw_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataIngestionError, match="not found"):
        read_raw(tmp_path / "nope.csv")
