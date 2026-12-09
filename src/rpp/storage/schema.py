"""Catalog schema (SQLAlchemy Core). Step 5.1 holds the storage tables only.

Domain tables (instrument, listing, fund_meta, tax_profile, tax_lot, trial, ...) are added by
later migrations in the steps that need them.
"""

from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    MetaData,
    String,
    Table,
    Text,
)

metadata = MetaData()

RUN_STATUSES = ("running", "complete", "failed")

run = Table(
    "run",
    metadata,
    Column("run_id", String(64), primary_key=True),
    Column("kind", String(64), nullable=False),
    Column("status", String(16), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("completed_at", DateTime(timezone=True)),
    Column("manifest_sha256", String(64)),
    Column("error", Text),
    CheckConstraint(f"status IN {RUN_STATUSES!r}", name="ck_run_status"),
)

artifact = Table(
    "artifact",
    metadata,
    Column("run_id", String(64), ForeignKey("run.run_id"), primary_key=True),
    Column("relpath", String(512), primary_key=True),
    Column("sha256", String(64), nullable=False),
    Column("bytes", BigInteger, nullable=False),
)

snapshot = Table(
    "snapshot",
    metadata,
    Column("snapshot_id", String(64), primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("archive_relpath", String(512), nullable=False),
    Column("archive_sha256", String(64), nullable=False),
)
