"""Workspace initialisation: one folder holding catalog, bundles, runs and snapshots."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Engine

from rpp.config.models import Workspace
from rpp.storage import catalog
from rpp.storage.runs import RecoveryReport, RunStore


def init_workspace(root: Path) -> Workspace:
    ws = Workspace(root=root.resolve())
    for d in (ws.bundles_dir, ws.runs_dir, ws.staging_dir, ws.snapshots_dir):
        d.mkdir(parents=True, exist_ok=True)
    catalog.upgrade(ws.catalog_path)
    return ws


def open_writer(ws: Workspace) -> tuple[RunStore, Engine, RecoveryReport]:
    """Open the single writer and run crash recovery, as every job-runner start must."""
    catalog.upgrade(ws.catalog_path)
    engine = catalog.make_engine(ws.catalog_path)
    store = RunStore(ws, engine)
    return store, engine, store.recover()


def open_reader(ws: Workspace) -> RunStore:
    """Read-only access for the dashboard and reports. Sees completed runs only."""
    return RunStore(ws, catalog.make_engine(ws.catalog_path, read_only=True), read_only=True)
