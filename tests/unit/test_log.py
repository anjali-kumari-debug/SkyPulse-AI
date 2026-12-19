import json
import logging
import sys

import pytest

from skypulse.log import JsonFormatter, configure_logging


def test_json_log_includes_extra_fields() -> None:
    record = logging.makeLogRecord(
        {"name": "t", "levelname": "INFO", "msg": "hello %s", "args": ("world",), "port": 1}
    )
    entry = json.loads(JsonFormatter().format(record))
    assert entry["message"] == "hello world"
    assert entry["level"] == "INFO"
    assert entry["port"] == 1
    assert entry["time"].endswith("+00:00")


def test_json_log_keeps_exceptions_on_one_line() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.makeLogRecord({"msg": "failed", "exc_info": sys.exc_info()})
    output = JsonFormatter().format(record)
    assert "\n" not in output
    assert "ValueError: boom" in json.loads(output)["exception"]


def test_text_format(capsys: pytest.CaptureFixture[str]) -> None:
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    root.handlers = []  # Keep pytest's handlers from being closed by configure_logging.
    try:
        configure_logging("INFO", "text")
        logging.getLogger("t").info("ready", extra={"port": 8765})
        logging.getLogger("t").debug("hidden")
    finally:
        root.handlers = handlers
        root.setLevel(level)
    output = capsys.readouterr().err
    assert "ready port=8765" in output
    assert "hidden" not in output
