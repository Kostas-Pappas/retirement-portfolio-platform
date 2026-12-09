"""Load settings from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from rpp.config.models import Settings


def load_settings(path: Path) -> Settings:
    """Load settings from a YAML file. A relative workspace root resolves against the file."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    ws = raw.get("workspace", {})
    root = Path(ws.get("root", "."))
    if not root.is_absolute():
        ws["root"] = str((path.parent / root).resolve())
    raw["workspace"] = ws
    return Settings.model_validate(raw)
