"""Download, verify and read the UCI Bank Marketing dataset."""

import hashlib
import io
import logging
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bankml.data.constants import RAW_INT_COLUMNS, RAW_TEXT_COLUMNS
from bankml.exceptions import DataIngestionError, DataValidationError
from bankml.utils import atomic_path

logger = logging.getLogger(__name__)

MAX_MEMBER_BYTES = 50 * 1024 * 1024  # refuse implausibly large archive members


@dataclass(frozen=True, slots=True)
class DatasetSource:
    """Where a dataset comes from and how to find the CSV inside the download."""

    url: str
    inner_archive: str  # the download is a zip that contains another zip
    member: str  # the CSV inside the inner zip
    csv_sha256: str | None = "d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d"


BANK_MARKETING = DatasetSource(
    url="https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
    inner_archive="bank.zip",
    member="bank-full.csv",
)

RAW_DTYPES: dict[str, str] = {
    **dict.fromkeys(RAW_INT_COLUMNS, "int64"),
    **dict.fromkeys(RAW_TEXT_COLUMNS, "str"),
}


def fetch_bytes(url: str, *, timeout: float = 60.0) -> bytes:
    """Download a URL into memory. HTTPS only."""
    if not url.lower().startswith("https://"):
        raise DataIngestionError(f"Refusing to download from a non-HTTPS URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "bankml/0.1"})  # noqa: S310
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            data: bytes = response.read()
    except OSError as exc:  # URLError, HTTPError and timeouts all derive from OSError
        raise DataIngestionError(f"Could not download {url}: {exc}") from exc
    return data


def extract_member(archive: bytes, *, inner_archive: str, member: str) -> bytes:
    """Read `member` out of a zip nested in a zip, entirely in memory.

    Nothing is extracted to disk by name, so a malicious archive cannot write outside
    our folder (the "zip slip" attack).
    """
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as outer:
            inner_bytes = outer.read(inner_archive)
        with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
            if inner.getinfo(member).file_size > MAX_MEMBER_BYTES:
                raise DataIngestionError(f"{member} is larger than {MAX_MEMBER_BYTES} bytes")
            return inner.read(member)
    except (zipfile.BadZipFile, KeyError) as exc:
        raise DataIngestionError(
            f"Archive does not contain {inner_archive}/{member}: {exc}"
        ) from exc


def ensure_raw_data(
    raw_dir: Path,
    source: DatasetSource | None = None,
    *,
    force: bool = False,
) -> Path:
    """Make sure the raw CSV exists in `raw_dir`, downloading it if needed."""

    if source is None:
        source = BANK_MARKETING

    """Make sure the raw CSV exists in `raw_dir`, downloading it if needed."""
    target = raw_dir / source.member

    if target.exists() and not force:
        logger.info("Raw data already present at %s", target)
        return target

    logger.info("Downloading %s", source.url)
    csv_bytes = extract_member(
        fetch_bytes(source.url), inner_archive=source.inner_archive, member=source.member
    )
    digest = hashlib.sha256(csv_bytes).hexdigest()
    if source.csv_sha256 is not None and digest != source.csv_sha256:
        raise DataIngestionError(
            f"Checksum mismatch for {source.member}: expected {source.csv_sha256}, got {digest}"
        )
    logger.info("Downloaded %s (%d bytes, sha256=%s)", source.member, len(csv_bytes), digest)

    with atomic_path(target) as tmp:
        tmp.write_bytes(csv_bytes)
    return target


def read_raw(path: Path) -> pd.DataFrame:
    """Read the semicolon-separated raw CSV with explicit dtypes and no silent NA parsing."""
    if not path.exists():
        raise DataIngestionError(f"Raw file not found: {path}. Run `uv run bankml data download`.")
    try:
        return pd.read_csv(
            path,
            sep=";",
            dtype=RAW_DTYPES,
            keep_default_na=False,  # strings like "NA" or "None" must stay strings
            na_values=[],
        )
    except (ValueError, pd.errors.ParserError) as exc:
        raise DataValidationError(f"Could not parse {path.name}: {exc}") from exc
