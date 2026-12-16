"""Consistent workspace snapshots and verified restore (architecture v0.3, section 3.3).

A snapshot is never a raw copy of a live ``catalog.sqlite``. It is built like this:

1. Take a consistent copy of the catalog with SQLite's online backup API.
2. Read the list of completed runs and their artifact hashes *from that copy*.
3. Archive the copy, those run folders (each file re-verified against its recorded hash) and
   the immutable bundle files, together with a ``snapshot_manifest.json`` of SHA-256 hashes.

:func:`restore_snapshot` extracts into an empty folder, verifies every hash, runs SQLite's
``integrity_check``, and re-verifies every completed run, before returning the workspace.
"""

from __future__ import annotations

import io
import json
import sqlite3
import tarfile
import tempfile
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import Engine, insert

from rpp.config.models import Workspace
from rpp.storage.hashing import sha256_file
from rpp.storage.runs import MANIFEST_NAME, PublicationError, verify_run_dir
from rpp.storage.schema import snapshot

SNAPSHOT_MANIFEST = "snapshot_manifest.json"
CATALOG_NAME = "catalog.sqlite"


class SnapshotError(RuntimeError):
    pass


def _backup_catalog(src: Path, dst: Path) -> None:
    # closing(): sqlite3's own context manager commits but does not close, and an open handle
    # locks the file on Windows.
    with closing(sqlite3.connect(src)) as s, closing(sqlite3.connect(dst)) as d:
        s.backup(d)
        # Make the backup self-contained (no WAL side files).
        d.execute("PRAGMA journal_mode=DELETE")


def _completed_runs(catalog_copy: Path) -> dict[str, dict[str, str]]:
    with closing(sqlite3.connect(catalog_copy)) as c:
        rows = c.execute(
            "SELECT a.run_id, a.relpath, a.sha256 FROM artifact a "
            "JOIN run r ON r.run_id = a.run_id WHERE r.status = 'complete'"
        ).fetchall()
        runs = [r[0] for r in c.execute("SELECT run_id FROM run WHERE status = 'complete'")]
    out: dict[str, dict[str, str]] = {r: {} for r in runs}
    for run_id, rel, sha in rows:
        out[run_id][rel] = sha
    return out


def create_snapshot(workspace: Workspace, engine: Engine) -> Path:
    """Create a snapshot archive in ``snapshots/`` and register it in the live catalog."""
    workspace.snapshots_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(UTC)
    snap_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    files: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        cat_copy = Path(tmp) / CATALOG_NAME
        _backup_catalog(workspace.catalog_path, cat_copy)
        runs = _completed_runs(cat_copy)
        archive_path = workspace.snapshots_dir / f"{snap_id}.tar.gz"
        tmp_archive = archive_path.with_suffix(".partial")
        with tarfile.open(tmp_archive, "w:gz") as tar:
            files[CATALOG_NAME] = sha256_file(cat_copy)
            tar.add(cat_copy, arcname=CATALOG_NAME)
            for run_id, artifacts in sorted(runs.items()):
                run_dir = workspace.runs_dir / run_id
                try:
                    verified = {a.relpath: a.sha256 for a in verify_run_dir(run_dir)}
                except PublicationError as e:
                    raise SnapshotError(f"refusing to snapshot a corrupted run: {e}") from e
                if verified != artifacts:
                    raise SnapshotError(f"run {run_id}: files differ from catalog record")
                for rel in [*sorted(artifacts), MANIFEST_NAME]:
                    arc = f"runs/{run_id}/{rel}"
                    files[arc] = sha256_file(run_dir / rel)
                    tar.add(run_dir / rel, arcname=arc)
            if workspace.bundles_dir.is_dir():
                for p in sorted(workspace.bundles_dir.rglob("*")):
                    rel_parts = p.relative_to(workspace.bundles_dir).parts
                    if p.is_file() and not rel_parts[0].startswith("_staging-"):
                        arc = f"bundles/{p.relative_to(workspace.bundles_dir).as_posix()}"
                        files[arc] = sha256_file(p)
                        tar.add(p, arcname=arc)
            manifest = json.dumps(
                {"snapshot_id": snap_id, "created_at": now.isoformat(), "files": files},
                indent=2,
                sort_keys=True,
            ).encode("utf-8")
            info = tarfile.TarInfo(SNAPSHOT_MANIFEST)
            info.size = len(manifest)
            tar.addfile(info, io.BytesIO(manifest))
        tmp_archive.replace(archive_path)
    with engine.begin() as conn:
        conn.execute(
            insert(snapshot).values(
                snapshot_id=snap_id,
                created_at=now,
                archive_relpath=archive_path.relative_to(workspace.root).as_posix(),
                archive_sha256=sha256_file(archive_path),
            )
        )
    return archive_path


def restore_snapshot(archive: Path, target_root: Path) -> Workspace:
    """Restore a snapshot into an empty or new folder and verify it completely."""
    if target_root.exists() and any(target_root.iterdir()):
        raise SnapshotError(f"restore target is not empty: {target_root}")
    target_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(target_root, filter="data")
    manifest_path = target_root / SNAPSHOT_MANIFEST
    if not manifest_path.is_file():
        raise SnapshotError("snapshot manifest missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, sha in manifest["files"].items():
        p = target_root / rel
        if not p.is_file() or sha256_file(p) != sha:
            raise SnapshotError(f"hash mismatch after restore: {rel}")
    ws = Workspace(root=target_root)
    with closing(sqlite3.connect(ws.catalog_path)) as c:
        (result,) = c.execute("PRAGMA integrity_check").fetchone()
    if result != "ok":
        raise SnapshotError(f"catalog integrity check failed: {result}")
    for run_id, artifacts in _completed_runs(ws.catalog_path).items():
        verified = {a.relpath: a.sha256 for a in verify_run_dir(ws.runs_dir / run_id)}
        if verified != artifacts:
            raise SnapshotError(f"restored run {run_id} differs from catalog")
    with closing(sqlite3.connect(ws.catalog_path)) as c:
        c.execute("PRAGMA journal_mode=WAL")  # back to normal workspace mode
    for d in (ws.bundles_dir, ws.staging_dir, ws.snapshots_dir):
        d.mkdir(parents=True, exist_ok=True)
    return ws
