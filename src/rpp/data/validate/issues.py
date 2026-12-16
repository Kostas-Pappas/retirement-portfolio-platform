"""Data-quality issues: one record per finding, with a severity that decides ingestion."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class Severity(StrEnum):
    CRITICAL = "critical"  # blocks ingestion (architecture 3.2)
    WARNING = "warning"  # logged in the report and shown in the dashboard
    INFO = "info"


@dataclass(frozen=True)
class Issue:
    rule: str
    severity: Severity
    message: str
    id: str | None = None
    value_date: str | None = None
    count: int = 1

    def as_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = str(self.severity)
        return d
