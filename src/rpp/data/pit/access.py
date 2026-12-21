"""Point-in-time access to ingested data (principle 2).

Each completed ``ingest`` run holds canonical Parquet tables under ``data/``. Tables are read
across every ingested bundle with DuckDB; nothing is ever overwritten, so the same key can have
several vintages (one per bundle).

:func:`as_of` gives the view a decision at ``decision_ts`` may use: rows with
``available_at <= decision_ts``; in strict mode rows of unknown availability are excluded. Where
several vintages of a key are available, the latest-ingested one is used. A changed value from a
later bundle is stamped at ingest as available only from that bundle's creation, so corrections
flow in without look-ahead. Note that a first download already holds Bloomberg's current
(possibly revised) values: vintages start at the first bundle, not at first publication.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from rpp.config.models import Workspace
from rpp.storage.workspace import open_reader

INGEST_KIND = "ingest"
TABLE_KEYS: dict[str, list[str]] = {
    "prices": ["id", "field", "value_date"],
    "reference": ["id", "field"],
    "dividends": ["id", "ex_date", "dividend_type"],
    "splits": ["id", "effective_date"],
    "macro_release": ["id", "value_date"],
    "holdings": ["fund", "as_of_date", "security", "position_type"],
}


def table_files(ws: Workspace, table: str) -> list[Path]:
    if table not in TABLE_KEYS:
        raise ValueError(f"unknown table {table!r}")
    with open_reader(ws) as reader:
        runs = [reader.open_completed(r.run_id) for r in reader.completed_runs(INGEST_KIND)]
    return [
        p / "data" / f"{table}.parquet" for p in runs if (p / "data" / f"{table}.parquet").is_file()
    ]


def load_table(ws: Workspace, table: str) -> pd.DataFrame:
    """All vintages of a table across every ingested bundle."""
    files = table_files(ws, table)
    if not files:
        return pd.DataFrame()
    con = duckdb.connect(":memory:")
    try:
        # duckdb 1.0's stubs type the path as str, though lists are accepted at runtime.
        reader: Any = con.read_parquet
        rel = reader([str(f) for f in files], union_by_name=True)
        return rel.df()
    finally:
        con.close()


def as_of(
    df: pd.DataFrame, table: str, decision_ts: datetime, *, strict: bool = True
) -> pd.DataFrame:
    """Rows usable at ``decision_ts`` (timezone-aware), one vintage per key."""
    if decision_ts.tzinfo is None:
        raise ValueError("decision_ts must be timezone-aware")
    if df.empty:
        return df
    ts = pd.Timestamp(decision_ts).tz_convert("UTC")
    avail = pd.to_datetime(df["available_at"], utc=True)
    usable = avail.le(ts)
    if not strict:
        usable |= avail.isna()
    out = df[usable].sort_values("ingested_at", kind="stable")
    return out.drop_duplicates(TABLE_KEYS[table], keep="last").reset_index(drop=True)
