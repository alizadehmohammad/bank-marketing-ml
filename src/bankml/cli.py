"""Command-line interface."""

import logging

import typer

from bankml import __version__
from bankml.config import get_settings
from bankml.data.ingest import ensure_raw_data
from bankml.data.prepare import prepare_dataset, read_clean
from bankml.exceptions import BankMLError
from bankml.logging_config import configure_logging

app = typer.Typer(no_args_is_help=True, add_completion=False)
data_app = typer.Typer(no_args_is_help=True, help="Download, clean and inspect the dataset.")
app.add_typer(data_app, name="data")
logger = logging.getLogger(__name__)


@app.callback()
def main() -> None:
    """Bank marketing ML toolkit."""
    settings = get_settings()
    configure_logging(settings.log_level, json_logs=settings.log_json)


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def info() -> None:
    """Show the resolved configuration."""
    logger.info("Resolved settings")
    typer.echo(get_settings().model_dump_json(indent=2))


@data_app.command("download")
def data_download(
    force: bool = typer.Option(False, "--force", help="Download again even if the file exists."),
) -> None:
    """Download the raw UCI Bank Marketing CSV into data/raw/."""
    settings = get_settings()
    try:
        path = ensure_raw_data(settings.raw_dir, force=force)
    except BankMLError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Raw data ready: {path}")


@data_app.command("prepare")
def data_prepare() -> None:
    """Validate and clean the raw CSV, then write data/processed/bank_clean.parquet."""
    settings = get_settings()
    raw_path = settings.raw_dir / "bank-full.csv"
    try:
        report = prepare_dataset(raw_path, settings.clean_data_path)
    except BankMLError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(
        f"Cleaned {report.rows_in} -> {report.rows_out} rows "
        f"({report.duplicates_dropped} duplicates dropped), "
        f"positive rate {report.positive_rate:.1%}"
    )
    typer.echo(f"Saved: {settings.clean_data_path}")


@data_app.command("summary")
def data_summary() -> None:
    """Print a short summary of the cleaned dataset."""
    settings = get_settings()
    try:
        df = read_clean(settings.clean_data_path)
    except BankMLError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"rows: {len(df)}  columns: {df.shape[1]}")
    typer.echo(f"positive rate: {df['subscribed'].mean():.1%}")
    missing = df.isna().sum()
    typer.echo("missing values:")
    typer.echo(missing[missing > 0].to_string() if missing.any() else "  none")
