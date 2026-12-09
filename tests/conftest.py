from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine

from rpp.config.models import Workspace
from rpp.storage.runs import RunStore
from rpp.storage.workspace import init_workspace, open_writer


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    return init_workspace(tmp_path / "ws")


@pytest.fixture
def writer(ws: Workspace) -> Iterator[tuple[RunStore, Engine]]:
    store, engine, _ = open_writer(ws)
    yield store, engine
    engine.dispose()
