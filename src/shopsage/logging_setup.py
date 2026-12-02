"""
Logging: one setup for the whole application.

* `LOG_FORMAT=pretty` - readable lines for development.
* `LOG_FORMAT=json`   - one JSON object per line for production log collectors.

Extra fields are passed with `extra={"fields": {...}}`, e.g.

    logger.info("document ingested", extra={"fields": {"url": url, "chunks": 4}})

A request id (set by the API middleware) is attached to every record automatically,
so all the log lines of one request can be found together.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
from datetime import UTC, datetime

# The id of the HTTP request currently being handled (empty outside a request).
request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")

# Field names whose values must never reach a log file.
_SECRET_KEYS = re.compile(r"(api[_-]?key|token|secret|password|authorization)", re.IGNORECASE)


def _redact(fields: dict) -> dict:
    return {
        key: ("[redacted]" if _SECRET_KEYS.search(key) else value) for key, value in fields.items()
    }


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        if request_id := request_id_var.get():
            payload["requestId"] = request_id
        payload.update(_redact(getattr(record, "fields", {}) or {}))
        if record.exc_info:
            payload["error"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


class PrettyFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        time = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        fields = _redact(getattr(record, "fields", {}) or {})
        if request_id := request_id_var.get():
            fields = {"req": request_id[:8], **fields}
        extras = " ".join(f"{key}={value}" for key, value in fields.items())
        line = f"{time} {record.levelname:<7} {record.name}: {record.getMessage()}"
        if extras:
            line += f"  | {extras}"
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def configure_logging(level: str = "INFO", log_format: str = "pretty") -> None:
    """Install the formatter on the root logger. Safe to call more than once."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter() if log_format == "json" else PrettyFormatter())

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())

    # Third-party libraries are chatty at INFO; keep them to warnings.
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "urllib3", "gradio", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
