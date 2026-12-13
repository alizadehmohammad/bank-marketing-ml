"""Command-line interface."""

import logging

import typer

from bankml import __version__
from bankml.config import get_settings
from bankml.logging_config import configure_logging

app = typer.Typer(no_args_is_help=True, add_completion=False)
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
