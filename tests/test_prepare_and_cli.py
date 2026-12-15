from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from bankml.cli import app
from bankml.data import ingest
from bankml.data.prepare import prepare_dataset, read_clean
from bankml.exceptions import DataIngestionError, DataValidationError
from tests.conftest import make_raw_frame, make_raw_row, nested_zip, to_semicolon_csv

runner = CliRunner()


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BANKML_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("bankml.cli.configure_logging", lambda *_a, **_k: None)


def test_prepare_dataset_writes_validated_parquet(raw_csv_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "processed" / "clean.parquet"
    report = prepare_dataset(raw_csv_path, out)
    assert report.rows_out == 5
    loaded = read_clean(out)
    assert len(loaded) == 5
    assert loaded["days_since_prev_campaign"].isna().sum() == 3


def test_prepare_dataset_writes_nothing_on_bad_data(tmp_path: Path) -> None:
    bad = make_raw_frame([make_raw_row(age=5)])
    raw = tmp_path / "bank-full.csv"
    raw.write_text(to_semicolon_csv(bad), encoding="utf-8")
    out = tmp_path / "processed" / "clean.parquet"
    with pytest.raises(DataValidationError):
        prepare_dataset(raw, out)
    assert not out.exists()


def test_read_clean_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataIngestionError, match="not found"):
        read_clean(tmp_path / "nope.parquet")


def test_parquet_round_trip_preserves_values(raw_csv_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "c.parquet"
    prepare_dataset(raw_csv_path, out)
    first = read_clean(out)
    second = pd.read_parquet(out)
    pd.testing.assert_frame_equal(first, second)


def test_cli_end_to_end(
    tmp_path: Path, raw_df: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.setattr(
        ingest,
        "BANK_MARKETING",
        replace(ingest.BANK_MARKETING, csv_sha256=None),
    )
    archive = nested_zip(to_semicolon_csv(raw_df))
    monkeypatch.setattr(ingest, "fetch_bytes", lambda *_a, **_k: archive)

    download = runner.invoke(app, ["data", "download"])
    assert download.exit_code == 0, download.output
    assert (tmp_path / "data" / "raw" / "bank-full.csv").exists()

    prepare = runner.invoke(app, ["data", "prepare"])
    assert prepare.exit_code == 0, prepare.output
    assert "6 -> 5 rows" in prepare.stdout

    summary = runner.invoke(app, ["data", "summary"])
    assert summary.exit_code == 0, summary.output
    assert "rows: 5" in summary.stdout
    assert "positive rate: 40.0%" in summary.stdout


def test_cli_prepare_without_download_fails_cleanly() -> None:
    result = runner.invoke(app, ["data", "prepare"])
    assert result.exit_code == 1
    assert "not found" in result.output
