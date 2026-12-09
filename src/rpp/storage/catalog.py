"""SQLite catalog: engine creation and migrations.

The catalog runs in WAL mode so one writer (the job runner) and many readers (dashboard,
reports) can work at the same time across processes (A3-03).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, event

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def _on_connect_writer(dbapi_conn: Any, _record: Any) -> None:
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA foreign_keys=ON")
    cur.execute("PRAGMA busy_timeout=5000")
    cur.close()


def _on_connect_reader(dbapi_conn: Any, _record: Any) -> None:
    # Readers never change the journal mode; the writer owns it.
    cur = dbapi_conn.cursor()
    cur.execute("PRAGMA busy_timeout=5000")
    cur.close()


def make_engine(catalog_path: Path, *, read_only: bool = False) -> Engine:
    if read_only:
        url = f"sqlite:///file:{catalog_path.as_posix()}?mode=ro&uri=true"
    else:
        url = f"sqlite:///{catalog_path.as_posix()}"
    engine = create_engine(url, future=True)
    event.listen(engine, "connect", _on_connect_reader if read_only else _on_connect_writer)
    return engine


def _alembic_config(catalog_path: Path) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    cfg.set_main_option("sqlalchemy.url", f"sqlite:///{catalog_path.as_posix()}")
    return cfg


def upgrade(catalog_path: Path) -> None:
    """Create or migrate the catalog to the latest schema."""
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    command.upgrade(_alembic_config(catalog_path), "head")
