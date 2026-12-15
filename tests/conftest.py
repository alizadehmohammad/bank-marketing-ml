import io
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from bankml.config import get_settings
from bankml.data.constants import RAW_INT_COLUMNS, RAW_TEXT_COLUMNS

RAW_COLUMNS = [
    "age", "job", "marital", "education", "default", "balance", "housing", "loan",
    "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome", "y",
]  # fmt: skip


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def make_raw_row(**overrides: Any) -> dict[str, Any]:
    """One valid raw row, in the exact format of bank-full.csv. Override fields per test."""
    row: dict[str, Any] = {
        "age": 40, "job": "management", "marital": "married", "education": "tertiary",
        "default": "no", "balance": 1500, "housing": "yes", "loan": "no",
        "contact": "cellular", "day": 5, "month": "may", "duration": 180, "campaign": 2,
        "pdays": -1, "previous": 0, "poutcome": "unknown", "y": "no",
    }  # fmt: skip
    row.update(overrides)
    return row


def make_raw_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a DataFrame with the same dtypes that `read_raw` produces."""
    df = pd.DataFrame(rows, columns=RAW_COLUMNS)
    types = {
        **dict.fromkeys(RAW_INT_COLUMNS, "int64"),
        **dict.fromkeys(RAW_TEXT_COLUMNS, "str"),
    }
    return df.astype(types)


@pytest.fixture
def raw_rows() -> list[dict[str, Any]]:
    """A small, deliberately messy dataset (see comments for what each row exercises)."""
    return [
        make_raw_row(),  # plain row
        make_raw_row(job="blue-collar", y="yes", pdays=120, previous=2, poutcome="success"),
        make_raw_row(job="admin.", education="unknown", contact="unknown"),  # missing values
        make_raw_row(job="self-employed", marital="divorced", poutcome="other", pdays=30,
                     previous=1),
        make_raw_row(),  # exact duplicate of row 0
        make_raw_row(age=25, day=29, month="feb", balance=-300, y="yes"),  # negative balance
    ]  # fmt: skip


@pytest.fixture
def raw_df(raw_rows: list[dict[str, Any]]) -> pd.DataFrame:
    return make_raw_frame(raw_rows)


def to_semicolon_csv(df: pd.DataFrame) -> str:
    """Mimic the source file: semicolons as separators and every text field quoted."""
    lines = [";".join(f'"{c}"' for c in df.columns)]
    for record in df.itertuples(index=False):
        cells = [f'"{v}"' if isinstance(v, str) else str(v) for v in record]
        lines.append(";".join(cells))
    return "\n".join(lines) + "\n"


def nested_zip(csv_text: str, *, inner: str = "bank.zip", member: str = "bank-full.csv") -> bytes:
    """Build the download's structure: outer zip -> bank.zip -> bank-full.csv."""
    inner_buffer = io.BytesIO()
    with zipfile.ZipFile(inner_buffer, "w") as zf:
        zf.writestr(member, csv_text)
    outer_buffer = io.BytesIO()
    with zipfile.ZipFile(outer_buffer, "w") as zf:
        zf.writestr(inner, inner_buffer.getvalue())
        zf.writestr("bank-names.txt", "documentation")
    return outer_buffer.getvalue()


@pytest.fixture
def raw_csv_path(tmp_path: Path, raw_df: pd.DataFrame) -> Path:
    path = tmp_path / "raw" / "bank-full.csv"
    path.parent.mkdir(parents=True)
    path.write_text(to_semicolon_csv(raw_df), encoding="utf-8")
    return path
