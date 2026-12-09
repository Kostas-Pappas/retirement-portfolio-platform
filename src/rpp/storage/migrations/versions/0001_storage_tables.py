"""Storage tables: run, artifact, snapshot.

Revision ID: 0001
Revises:
"""

import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "run",
        sa.Column("run_id", sa.String(64), primary_key=True),
        sa.Column("kind", sa.String(64), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True)),
        sa.Column("manifest_sha256", sa.String(64)),
        sa.Column("error", sa.Text),
        sa.CheckConstraint("status IN ('running', 'complete', 'failed')", name="ck_run_status"),
    )
    op.create_table(
        "artifact",
        sa.Column("run_id", sa.String(64), sa.ForeignKey("run.run_id"), primary_key=True),
        sa.Column("relpath", sa.String(512), primary_key=True),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("bytes", sa.BigInteger, nullable=False),
    )
    op.create_table(
        "snapshot",
        sa.Column("snapshot_id", sa.String(64), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("archive_relpath", sa.String(512), nullable=False),
        sa.Column("archive_sha256", sa.String(64), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("snapshot")
    op.drop_table("artifact")
    op.drop_table("run")
