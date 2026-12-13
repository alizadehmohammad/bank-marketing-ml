import pytest
from pydantic import ValidationError

from bankml.config import Settings, get_settings


def test_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.log_level == "INFO"
    assert settings.random_seed == 42


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BANKML_LOG_LEVEL", "DEBUG")
    assert get_settings().log_level == "DEBUG"


@pytest.mark.parametrize("bad_level", ["TRACE", "", "info"])
def test_invalid_log_level_is_rejected(monkeypatch: pytest.MonkeyPatch, bad_level: str) -> None:
    monkeypatch.setenv("BANKML_LOG_LEVEL", bad_level)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
