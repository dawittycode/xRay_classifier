from __future__ import annotations

import json
import logging
import re
import sys
from typing import Any

_PHI_KEYS = {"patientname", "patientid", "patientbirthdate", "patientaddress", "referringphysicianname"}
_UID_RE = re.compile(r"\b(?:1\.)\d+(?:\.\d+)+\b")


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: "[REDACTED]" if k.lower() in _PHI_KEYS else redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return _UID_RE.sub("[UID]", value)
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "context", {})
        if isinstance(extra, dict):
            data.update(redact(extra))
        return json.dumps(redact(data), separators=(",", ":"), sort_keys=True)


def configure_logging() -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
