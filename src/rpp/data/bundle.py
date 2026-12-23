"""BQuant data bundle format, version 1 (architecture §3.1, A3-02).

A bundle is a folder (or a zip of one) produced inside BQuant::

    <bundle_id>/
      manifest.json
      raw/<query_id>.parquet      one file per BQL query, the response exactly as returned

The bundle stores *what was downloaded*: raw BQL responses plus the exact BQL text, request
timestamps, row counts and SHA-256 checksums. Interpreting the responses (normalisation,
point-in-time timestamps, validation) happens on the PC at ingest, in tested code, so a
mapping can be corrected without downloading again.

This module is imported inside BQuant, so it uses only the standard library and pandas.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

FORMAT = "rpp-bquant-bundle"
FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"
RAW_DIR = "raw"


class BundleError(RuntimeError):
    """The bundle is unreadable, incomplete or fails its own checksums."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class QueryRecord:
    """One BQL query in a bundle, as recorded in the manifest."""

    query_id: str
    dataset: str
    field: str
    ids: tuple[str, ...]
    bql: str
    required: bool
    status: str  # "ok" | "error"
    requested_at: str
    completed_at: str
    file: str | None
    sha256: str | None
    rows: int | None
    columns: tuple[str, ...]
    response_name: str | None
    error: str | None

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> QueryRecord:
        return cls(
            query_id=d["query_id"],
            dataset=d["dataset"],
            field=d["field"],
            ids=tuple(d["ids"]),
            bql=d["bql"],
            required=bool(d["required"]),
            status=d["status"],
            requested_at=d["requested_at"],
            completed_at=d["completed_at"],
            file=d.get("file"),
            sha256=d.get("sha256"),
            rows=d.get("rows"),
            columns=tuple(d.get("columns") or ()),
            response_name=d.get("response_name"),
            error=d.get("error"),
        )


@dataclass(frozen=True)
class Bundle:
    root: Path
    manifest: dict[str, Any]
    manifest_sha256: str

    @property
    def bundle_id(self) -> str:
        return str(self.manifest["bundle_id"])

    @property
    def queries(self) -> list[QueryRecord]:
        return [QueryRecord.from_json(q) for q in self.manifest["queries"]]

    @property
    def securities(self) -> list[dict[str, Any]]:
        return list(self.manifest["spec"]["securities"])


def safe_extract_zip(archive: Path, target: Path, *more: Path) -> Path:
    """Extract a bundle zip into an empty folder, refusing absolute or escaping paths.

    ``more`` are the other parts of a bundle that was split for the download."""
    target.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    for part in (archive, *more):
        with zipfile.ZipFile(part) as zf:
            for info in zf.infolist():
                p = PurePosixPath(info.filename)
                if p.is_absolute() or ".." in p.parts or info.filename.startswith(("/", "\\")):
                    raise BundleError(f"unsafe path in bundle zip: {info.filename!r}")
                if info.filename in seen:
                    raise BundleError(f"{info.filename!r} is in two of the zips: one bundle only")
                seen.add(info.filename)
            zf.extractall(target)
    manifests = sorted(target.rglob(MANIFEST_NAME))
    if len(manifests) != 1:
        names = ", ".join(p.name for p in (archive, *more))
        raise BundleError(f"expected one {MANIFEST_NAME} in {names}, found {len(manifests)}")
    return manifests[0].parent


def open_bundle(root: Path) -> Bundle:
    """Read a bundle folder and verify its format and every file checksum (critical)."""
    mpath = root / MANIFEST_NAME
    if not mpath.is_file():
        raise BundleError(f"no {MANIFEST_NAME} in {root}")
    raw = mpath.read_bytes()
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as e:
        raise BundleError(f"manifest is not valid JSON: {e}") from e
    if manifest.get("format") != FORMAT or manifest.get("format_version") != FORMAT_VERSION:
        raise BundleError(
            f"unsupported bundle format {manifest.get('format')!r} "
            f"v{manifest.get('format_version')!r}; expected {FORMAT} v{FORMAT_VERSION}"
        )
    for key in ("bundle_id", "created_at", "spec", "queries"):
        if key not in manifest:
            raise BundleError(f"manifest missing {key!r}")
    bundle = Bundle(root=root, manifest=manifest, manifest_sha256=hashlib.sha256(raw).hexdigest())
    listed: set[str] = set()
    for q in bundle.queries:
        if q.status != "ok":
            continue
        if not q.file or not q.sha256:
            raise BundleError(f"query {q.query_id} is ok but has no file or checksum")
        rel = PurePosixPath(q.file)
        if rel.is_absolute() or ".." in rel.parts:
            raise BundleError(f"unsafe file path in manifest: {q.file!r}")
        f = root / rel
        if not f.is_file():
            raise BundleError(f"missing file {q.file}")
        if sha256_file(f) != q.sha256:
            raise BundleError(f"checksum mismatch for {q.file}")
        listed.add(rel.as_posix())
    raw_dir = root / RAW_DIR
    if raw_dir.is_dir():
        extra = {p.relative_to(root).as_posix() for p in raw_dir.rglob("*") if p.is_file()}
        if extra - listed:
            raise BundleError(f"files not in the manifest: {sorted(extra - listed)}")
    return bundle
