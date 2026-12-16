"""Run publication protocol (architecture v0.3, section 3.3).

1. Outputs are written to ``runs/_staging/<run_id>/``.
2. On publish, every file is hashed and a ``manifest.json`` is written, then the hashes are
   re-verified.
3. The staging folder is renamed atomically to ``runs/<run_id>/``.
4. Only then, in one SQLite transaction, the run is marked ``complete`` together with its
   artifact hashes.

Readers only ever see runs whose catalog status is ``complete``. An interrupted run leaves either
a staging folder or an unmarked final folder; :meth:`RunStore.recover` resolves both on the next
start, so a half-published result is never visible.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from sqlalchemy import Engine, insert, select, update

from rpp.config.models import Workspace
from rpp.storage.hashing import sha256_bytes, sha256_file
from rpp.storage.schema import artifact, run

MANIFEST_NAME = "manifest.json"
_KIND_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


class PublicationError(RuntimeError):
    """Raised when a staged run fails validation or cannot be published."""


@dataclass(frozen=True)
class ArtifactRecord:
    relpath: str
    sha256: str
    bytes: int


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    kind: str
    status: str
    created_at: datetime
    completed_at: datetime | None
    manifest_sha256: str | None


@dataclass
class RecoveryReport:
    finalised: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    removed_orphan_staging: list[str] = field(default_factory=list)
    unregistered_final_dirs: list[str] = field(default_factory=list)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _iter_files(root: Path) -> Iterator[Path]:
    for p in sorted(root.rglob("*")):
        if p.is_file():
            yield p


def _hash_tree(root: Path) -> list[ArtifactRecord]:
    out = []
    for p in _iter_files(root):
        rel = p.relative_to(root).as_posix()
        if rel == MANIFEST_NAME:
            continue
        out.append(ArtifactRecord(rel, sha256_file(p), p.stat().st_size))
    return out


def _read_manifest(run_dir: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((run_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    return data


def verify_run_dir(run_dir: Path) -> list[ArtifactRecord]:
    """Check that every artifact listed in the manifest exists with the recorded hash.

    Returns the artifact list. Raises :class:`PublicationError` on any mismatch or extra file.
    """
    if not (run_dir / MANIFEST_NAME).is_file():
        raise PublicationError(f"{run_dir}: manifest missing")
    manifest = _read_manifest(run_dir)
    listed = {a["relpath"]: a for a in manifest["artifacts"]}
    actual = {a.relpath: a for a in _hash_tree(run_dir)}
    if set(listed) != set(actual):
        raise PublicationError(
            f"{run_dir}: files differ from manifest "
            f"(missing={sorted(set(listed) - set(actual))}, "
            f"extra={sorted(set(actual) - set(listed))})"
        )
    for rel, a in actual.items():
        if listed[rel]["sha256"] != a.sha256:
            raise PublicationError(f"{run_dir}: hash mismatch for {rel}")
    return list(actual.values())


class StagedRun:
    """A run being written. Use as a context manager; publish explicitly on success."""

    def __init__(self, store: RunStore, run_id: str, kind: str, created_at: datetime) -> None:
        self._store = store
        self.run_id = run_id
        self.kind = kind
        self.created_at = created_at
        self.path = store.workspace.staging_dir / run_id
        self._done = False

    def file(self, relpath: str) -> Path:
        """Return a path inside the staging folder for writing, creating parent folders."""
        if (
            relpath == MANIFEST_NAME
            or relpath.startswith(("/", ".."))
            or ".." in Path(relpath).parts
        ):
            raise ValueError(f"invalid artifact path: {relpath!r}")
        p = self.path / relpath
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def write_bytes(self, relpath: str, data: bytes) -> None:
        self.file(relpath).write_bytes(data)

    def write_text(self, relpath: str, text: str) -> None:
        self.file(relpath).write_text(text, encoding="utf-8")

    def publish(self, metadata: dict[str, Any] | None = None) -> Path:
        if self._done:
            raise PublicationError(f"run {self.run_id} already finished")
        artifacts = _hash_tree(self.path)
        manifest = {
            "run_id": self.run_id,
            "kind": self.kind,
            "created_at": self.created_at.isoformat(),
            "artifacts": [a.__dict__ for a in artifacts],
            "metadata": metadata or {},
        }
        manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
        (self.path / MANIFEST_NAME).write_bytes(manifest_bytes)
        verify_run_dir(self.path)  # re-verify after writing: catches concurrent modification
        final = self._store.workspace.runs_dir / self.run_id
        if final.exists():
            raise PublicationError(f"target already exists: {final}")
        os.replace(self.path, final)
        self._store._mark_complete(self.run_id, sha256_bytes(manifest_bytes), artifacts)
        self._done = True
        return final

    def fail(self, error: str) -> None:
        if self._done:
            return
        self._store._mark_failed(self.run_id, error)
        shutil.rmtree(self.path, ignore_errors=True)
        self._done = True

    def __enter__(self) -> StagedRun:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if exc is not None:
            self.fail(f"{exc_type.__name__ if exc_type else 'Error'}: {exc}")
        elif not self._done:
            self.fail("context exited without publish()")


class RunStore:
    """The single writer of run results. Readers should use :meth:`completed_runs` only."""

    def __init__(self, workspace: Workspace, engine: Engine, *, read_only: bool = False) -> None:
        self.workspace = workspace
        self.engine = engine
        self.read_only = read_only
        if not read_only:
            workspace.staging_dir.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        """Release all SQLite connections (open handles lock files on Windows)."""
        self.engine.dispose()

    def __enter__(self) -> RunStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _require_writer(self) -> None:
        if self.read_only:
            raise PublicationError("this RunStore is read-only")

    # ----- writing -----
    def begin(self, kind: str) -> StagedRun:
        self._require_writer()
        if not _KIND_RE.match(kind):
            raise ValueError(f"invalid run kind: {kind!r}")
        now = _utcnow()
        run_id = f"{now.strftime('%Y%m%dT%H%M%S%fZ')}-{kind}-{uuid.uuid4().hex[:8]}"
        with self.engine.begin() as conn:
            conn.execute(
                insert(run).values(run_id=run_id, kind=kind, status="running", created_at=now)
            )
        staged = StagedRun(self, run_id, kind, now)
        staged.path.mkdir(parents=True)
        return staged

    def _mark_complete(
        self, run_id: str, manifest_sha: str, artifacts: list[ArtifactRecord]
    ) -> None:
        with self.engine.begin() as conn:
            if artifacts:
                conn.execute(
                    insert(artifact), [{"run_id": run_id, **a.__dict__} for a in artifacts]
                )
            res = conn.execute(
                update(run)
                .where(run.c.run_id == run_id, run.c.status == "running")
                .values(status="complete", completed_at=_utcnow(), manifest_sha256=manifest_sha)
            )
            if res.rowcount != 1:
                raise PublicationError(f"run {run_id} is not in 'running' state")

    def _mark_failed(self, run_id: str, error: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                update(run)
                .where(run.c.run_id == run_id, run.c.status == "running")
                .values(status="failed", error=error[:2000])
            )

    # ----- recovery -----
    def recover(self) -> RecoveryReport:
        """Resolve runs left in 'running' state by a crash. Safe to call at every start."""
        self._require_writer()
        report = RecoveryReport()
        with self.engine.connect() as conn:
            running = [
                r.run_id
                for r in conn.execute(select(run.c.run_id).where(run.c.status == "running"))
            ]
            known = {r.run_id for r in conn.execute(select(run.c.run_id))}
        for run_id in running:
            final = self.workspace.runs_dir / run_id
            staging = self.workspace.staging_dir / run_id
            if final.is_dir():
                # Crash after the atomic rename but before the catalog mark: the folder passed
                # validation before the rename, so re-verify and finalise.
                try:
                    artifacts = verify_run_dir(final)
                    manifest_sha = sha256_file(final / MANIFEST_NAME)
                    self._mark_complete(run_id, manifest_sha, artifacts)
                    report.finalised.append(run_id)
                    continue
                except PublicationError as e:
                    self._mark_failed(run_id, f"recovery: {e}")
                    report.failed.append(run_id)
                    continue
            shutil.rmtree(staging, ignore_errors=True)
            self._mark_failed(run_id, "interrupted before publication")
            report.failed.append(run_id)
        for d in sorted(self.workspace.staging_dir.iterdir()):
            if d.is_dir() and d.name not in running:
                shutil.rmtree(d, ignore_errors=True)
                report.removed_orphan_staging.append(d.name)
        for d in sorted(self.workspace.runs_dir.iterdir()):
            if d.is_dir() and d.name != "_staging" and d.name not in known:
                report.unregistered_final_dirs.append(d.name)
        return report

    # ----- reading -----
    def completed_runs(self, kind: str | None = None) -> list[RunRecord]:
        q = select(run).where(run.c.status == "complete").order_by(run.c.created_at)
        if kind is not None:
            q = q.where(run.c.kind == kind)
        with self.engine.connect() as conn:
            return [
                RunRecord(
                    r.run_id, r.kind, r.status, r.created_at, r.completed_at, r.manifest_sha256
                )
                for r in conn.execute(q)
            ]

    def run_status(self, run_id: str) -> str | None:
        with self.engine.connect() as conn:
            row = conn.execute(select(run.c.status).where(run.c.run_id == run_id)).first()
        return None if row is None else str(row.status)

    def open_completed(self, run_id: str, *, verify: bool = True) -> Path:
        """Return the folder of a completed run, verifying artifact hashes by default."""
        if self.run_status(run_id) != "complete":
            raise PublicationError(f"run {run_id} is not complete")
        path = self.workspace.runs_dir / run_id
        if verify:
            verify_run_dir(path)
        return path
