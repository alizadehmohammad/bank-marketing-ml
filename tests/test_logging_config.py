import json
import logging

from bankml.logging_config import JsonFormatter


def test_json_formatter_emits_valid_json() -> None:
    record = logging.LogRecord(
        name="bankml.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello %s",
        args=("world",),
        exc_info=None,
    )
    payload = json.loads(JsonFormatter().format(record))
    assert payload["message"] == "hello world"
    assert payload["level"] == "INFO"
    assert payload["logger"] == "bankml.test"
