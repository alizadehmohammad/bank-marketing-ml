import pytest
from typer.testing import CliRunner

from bankml import __version__
from bankml.cli import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def _no_logging_side_effects(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("bankml.cli.configure_logging", lambda *_args, **_kwargs: None)


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_info_prints_settings_as_json() -> None:
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    assert '"random_seed": 42' in result.stdout
