"""Snapshots are consistent and restores are fully verified."""

from __future__ import annotations

import io
import sqlite3
import tarfile
from contextlib import closing
from pathlib import Path

import pytest
from sqlalchemy import Engine

from rpp.config.models import Workspace
from rpp.storage.runs import RunStore
from rpp.storage.snapshot import SnapshotError, create_snapshot, restore_snapshot
from rpp.storage.workspace import open_reader, open_writer

Writer = tuple[RunStore, Engine]


def _publish(store: RunStore, content: str) -> str:
    with store.begin("test") as r:
        r.write_text("report.html", content)
        r.publish()
    return r.run_id


def test_round_trip_restores_completed_runs_exactly(
    ws: Workspace, writer: Writer, tmp_path: Path
) -> None:
    store, engine = writer
    rid = _publish(store, "<h1>P0 vs 80/20</h1>")
    (ws.bundles_dir / "b1").mkdir()
    (ws.bundles_dir / "b1" / "prices.parquet").write_bytes(b"PAR1fake")
    running = store.begin("test")  # in-flight run must not leak into the snapshot
    running.write_text("partial.txt", "x")

    archive = create_snapshot(ws, engine)
    restored = restore_snapshot(archive, tmp_path / "elsewhere")

    with open_reader(restored) as reader:
        assert [r.run_id for r in reader.completed_runs()] == [rid]
        path = reader.open_completed(rid)  # verifies hashes
    assert (path / "report.html").read_text() == "<h1>P0 vs 80/20</h1>"
    assert (restored.bundles_dir / "b1" / "prices.parquet").read_bytes() == b"PAR1fake"
    assert not (restored.runs_dir / running.run_id).exists()
    running.fail("test cleanup")


def test_snapshot_is_registered(ws: Workspace, writer: Writer) -> None:
    _, engine = writer
    create_snapshot(ws, engine)
    with closing(sqlite3.connect(ws.catalog_path)) as c:
        assert c.execute("SELECT COUNT(*) FROM snapshot").fetchone()[0] == 1


def test_restore_rejects_non_empty_target(ws: Workspace, writer: Writer, tmp_path: Path) -> None:
    _, engine = writer
    archive = create_snapshot(ws, engine)
    target = tmp_path / "t"
    target.mkdir()
    (target / "x").write_text("x")
    with pytest.raises(SnapshotError):
        restore_snapshot(archive, target)


def test_restore_detects_tampered_archive(ws: Workspace, writer: Writer, tmp_path: Path) -> None:
    store, engine = writer
    rid = _publish(store, "original")
    archive = create_snapshot(ws, engine)
    tampered = tmp_path / "tampered.tar.gz"
    with tarfile.open(archive, "r:gz") as src, tarfile.open(tampered, "w:gz") as dst:
        for m in src.getmembers():
            f = src.extractfile(m)
            data = f.read() if f else b""
            if m.name == f"runs/{rid}/report.html":
                data = b"altered"
                m.size = len(data)
            dst.addfile(m, io.BytesIO(data))
    with pytest.raises(SnapshotError):
        restore_snapshot(tampered, tmp_path / "r")


def test_snapshot_refuses_corrupted_run(ws: Workspace, writer: Writer) -> None:
    store, engine = writer
    rid = _publish(store, "ok")
    (ws.runs_dir / rid / "report.html").write_text("corrupted")
    with pytest.raises(SnapshotError):
        create_snapshot(ws, engine)


def test_restored_catalog_has_no_wal_dependency(
    ws: Workspace, writer: Writer, tmp_path: Path
) -> None:
    store, engine = writer
    _publish(store, "x")
    archive = create_snapshot(ws, engine)
    with tarfile.open(archive) as t:
        names = t.getnames()
    assert "catalog.sqlite" in names
    assert not any(n.endswith(("-wal", "-shm")) for n in names)
    restored = restore_snapshot(archive, tmp_path / "r2")
    _, e2, report = open_writer(restored)
    assert report.failed == [] and report.finalised == []
    e2.dispose()
