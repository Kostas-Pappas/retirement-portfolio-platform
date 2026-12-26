"""Bundle ingestion: verify -> normalise -> validate -> publish (architecture §3.1-3.3).

Every ingestion publishes one run through the run publication protocol, so it is atomic,
hashed, recoverable and included in snapshots:

* accepted bundle: run kind ``ingest`` with ``data/<table>.parquet``, the data-quality report and
  a copy of the bundle manifest; the raw bundle is kept, immutable, in ``bundles/<bundle_id>/``;
* any critical issue: run kind ``ingest-rejected`` with the report only. Nothing it contains is
  readable as data.

Re-ingesting a bundle that is already ingested is refused (``AlreadyIngestedError``, exit code
2, no run is written); so is a bundle id reused with different content. Existing records are
never overwritten: a later bundle that changes a price is stored as a new vintage, reported as a
revision, and stamped ``available_at = max(rule time, bundle created_at)`` with source
``revision:bundle_created_at``, because nothing shows the correction was public earlier.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from rpp.config.models import Workspace
from rpp.data.bundle import MANIFEST_NAME, Bundle, BundleError, open_bundle, safe_extract_zip
from rpp.data.ingest.normalize import REBASED_FIELDS, Canonical, IngestRules, normalize
from rpp.data.ingest.stocks import (
    STOCKS_KIND,
    StockThresholds,
    is_stock_bundle,
    normalize_stocks,
)
from rpp.data.pit.access import INGEST_KIND, load_table
from rpp.data.validate.issues import Issue, Severity
from rpp.data.validate.report import report_json, report_markdown
from rpp.data.validate.rules import Thresholds, has_critical, run_rules
from rpp.storage.workspace import open_reader, open_writer

REJECTED_KIND = "ingest-rejected"


class AlreadyIngestedError(RuntimeError):
    pass


@dataclass(frozen=True)
class IngestResult:
    bundle_id: str
    accepted: bool
    run_id: str
    run_dir: Path
    counts: dict[str, int]


def ingest_bundle(
    ws: Workspace,
    source: Path,
    *parts: Path,
    rules: IngestRules | None = None,
    thresholds: Thresholds | None = None,
) -> IngestResult:
    """Ingest a bundle zip or folder; ``parts`` are the other zips of a split bundle."""
    rules = rules or IngestRules()
    th = thresholds or Thresholds()
    with tempfile.TemporaryDirectory(prefix="rpp-bundle-") as tmp:
        root = source
        try:
            if source.is_file():
                root = safe_extract_zip(source, Path(tmp), *parts)
            elif parts:
                raise BundleError("give either one folder or the zip parts, not both")
            bundle = open_bundle(root)
        except BundleError as e:
            issue = Issue("bundle_integrity", Severity.CRITICAL, str(e))
            context = _etf_context(None, None, rules, th, False)
            return _publish(ws, None, root.name, None, [issue], context)
        _refuse_duplicate(ws, bundle)
        ingested_at = datetime.now(UTC)
        if is_stock_bundle(bundle):
            return _ingest_stocks(ws, bundle, StockThresholds(), ingested_at)
        canon, issues = normalize(bundle, rules, ingested_at)
        issues += run_rules(bundle, canon, th)
        if not has_critical(issues):
            created = pd.Timestamp(bundle.manifest["created_at"])
            created = created.tz_localize("UTC") if created.tzinfo is None else created
            issues += _align_rebased(ws, canon)
        if not has_critical(issues):
            issues += _revisions(ws, canon, created)
        ok = not has_critical(issues)
        context = _etf_context(bundle, canon, rules, th, ok)
        tables = canon.tables() if ok else None
        return _publish(ws, bundle, bundle.bundle_id, tables, issues, context)


def _ingest_stocks(
    ws: Workspace, bundle: Bundle, th: StockThresholds, ingested_at: datetime
) -> IngestResult:
    tables, issues = normalize_stocks(bundle, th, ingested_at)
    accepted = bool(tables) and not has_critical(issues)
    failed = [q for q in bundle.queries if q.status != "ok"]
    context: dict[str, Any] = {
        "rules": "values are known from the day after their date; reference data from the download",
        "thresholds": th.as_json(),
        "row_counts": {t: len(df) for t, df in tables.items()} if accepted else {},
        "queries": [  # thousands: only the failed ones are listed
            {"query_id": q.query_id, "status": q.status, "rows": q.rows, "required": q.required}
            for q in failed
        ],
    }
    return _publish(
        ws, bundle, bundle.bundle_id, tables if accepted else None, issues, context, STOCKS_KIND
    )


def ingested_bundles(ws: Workspace) -> list[dict[str, Any]]:
    out = []
    with open_reader(ws) as reader:
        for kind in (INGEST_KIND, STOCKS_KIND, REJECTED_KIND):
            for r in reader.completed_runs(kind):
                run_dir = reader.open_completed(r.run_id, verify=False)  # metadata only
                meta = json.loads((run_dir / MANIFEST_NAME).read_text())
                out.append({"run_id": r.run_id, "kind": kind, **meta["metadata"]})
    return sorted(out, key=lambda d: str(d.get("ingested_at")))


def _refuse_duplicate(ws: Workspace, bundle: Bundle) -> None:
    for b in ingested_bundles(ws):
        if b["kind"] == REJECTED_KIND or b.get("bundle_id") != bundle.bundle_id:
            continue
        if b.get("manifest_sha256") == bundle.manifest_sha256:
            raise AlreadyIngestedError(
                f"bundle {bundle.bundle_id} is already ingested ({b['run_id']})"
            )
        raise AlreadyIngestedError(
            f"bundle id {bundle.bundle_id} was ingested with different content: refusing"
        )


# table -> (key, compared columns, date column, group for backfill and reporting)
_VINTAGED: dict[str, tuple[list[str], list[str], str, list[str]]] = {
    "prices": (["id", "field", "value_date"], ["value"], "value_date", ["id", "field"]),
    "dividends": (
        ["id", "ex_date", "dividend_type"],
        ["amount", "pay_date", "currency"],
        "ex_date",
        ["id"],
    ),
    "splits": (["id", "effective_date"], ["ratio"], "effective_date", ["id"]),
}


def _differs(new: pd.Series, old: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(new) and pd.api.types.is_numeric_dtype(old):
        n, o = new.astype("float64"), old.astype("float64")
        both_nan = n.isna() & o.isna()
        return ~both_nan & ~((n - o).abs() <= 1e-9 * o.abs().clip(lower=1))
    return new.astype(str).where(new.notna(), "<NA>") != old.astype(str).where(old.notna(), "<NA>")


def _align_rebased(ws: Workspace, canon: Canonical) -> list[Issue]:
    """Put rebased fields (a TR index) on the level of the data already stored.

    A bundle's TR index is chained from its own first day (Bloomberg restarts it at the price on
    each request's first day), so its level depends on the bundle's start date. Before revisions
    are checked, each id's series is scaled so that, on the last day it shares with the latest
    stored vintage (both values present), it equals the stored value. Only then does a changed
    value mean a real change in the returns. A series that shares no day with the stored one
    cannot be placed: the bundle is refused (re-download from a date inside the stored range).
    """
    px = canon.prices
    if px.empty or not px["field"].isin(REBASED_FIELDS).any():
        return []
    old = load_table(ws, "prices")
    if old.empty:
        return []
    old = old[old["field"].isin(REBASED_FIELDS)]
    old = old.sort_values("ingested_at", kind="stable").drop_duplicates(
        ["id", "field", "value_date"], keep="last"
    )
    old = old.assign(value_date=pd.to_datetime(old["value_date"]))
    out: list[Issue] = []
    new_dates = pd.to_datetime(px["value_date"])
    for (sid, fld), g in old.groupby(["id", "field"]):
        mask = (px["id"] == sid) & (px["field"] == fld)
        if not mask.any():
            continue
        new = pd.Series(px.loc[mask, "value"].to_numpy(float), index=new_dates[mask].to_numpy())
        ref = pd.Series(g["value"].to_numpy(float), index=g["value_date"].to_numpy())
        both = pd.concat([new, ref], axis=1, join="inner", keys=["n", "o"]).dropna()
        both = both[(both["n"] != 0) & (both["o"] != 0)].sort_index()
        if both.empty:
            out.append(
                Issue(
                    "rebased_no_common_day",
                    Severity.CRITICAL,
                    f"{fld} shares no day with the stored series "
                    f"({ref.index.min().date()}..{ref.index.max().date()}), so its level cannot "
                    "be placed: re-download from a date inside the stored range",
                    id=str(sid),
                    count=int(mask.sum()),
                )
            )
            continue
        factor = float(both["o"].iloc[-1] / both["n"].iloc[-1])
        px.loc[mask, "value"] = px.loc[mask, "value"] * factor
    return out


def _revisions(ws: Workspace, canon: Canonical, bundle_created: pd.Timestamp) -> list[Issue]:
    """Compare with the latest earlier vintage. Changed values (revisions) and old dates that
    first appear now (backfills) are stamped as known only from this bundle's creation."""
    out: list[Issue] = []
    tables = canon.tables()
    for table, (key, cols, date_col, group) in _VINTAGED.items():
        new_t = tables[table]
        old = load_table(ws, table)
        if old.empty or new_t.empty:
            continue
        old = old.assign(**{date_col: pd.to_datetime(old[date_col])})
        old = old.sort_values("ingested_at", kind="stable").drop_duplicates(key, keep="last")
        new = new_t.assign(**{date_col: pd.to_datetime(new_t[date_col])}).reset_index()
        j = new.merge(old[[*key, *cols]], on=key, how="left", suffixes=("", "_old"), indicator=True)
        matched = j["_merge"] == "both"
        changed = matched & pd.concat([_differs(j[c], j[f"{c}_old"]) for c in cols], axis=1).any(
            axis=1
        )
        last_old = old.groupby(group)[date_col].max().rename("_old_max").reset_index()
        j = j.merge(last_old, on=group, how="left")
        backfill = (j["_merge"] == "left_only") & (j[date_col] <= j["_old_max"])
        for mask, label in ((changed, "revision"), (backfill, "backfill")):
            if not mask.any():
                continue
            idx = j.loc[mask, "index"].to_numpy()
            current = pd.to_datetime(new_t.loc[idx, "available_at"], utc=True)
            new_t.loc[idx, "available_at"] = current.fillna(bundle_created).clip(
                lower=bundle_created
            )
            new_t.loc[idx, "available_at_source"] = f"{label}:bundle_created_at"
            what = (
                "values differ from earlier bundles (kept as new vintages"
                if label == "revision"
                else "dates inside earlier bundles' coverage appear for the first time (backfill"
            )
            for gkey, g in j[mask].groupby(group):
                gk = gkey if isinstance(gkey, tuple) else (gkey,)
                out.append(
                    Issue(
                        label,
                        Severity.WARNING,
                        f"{table} {'/'.join(map(str, gk[1:])) or ''}: {len(g)} {what}, "
                        f"available only from {bundle_created.isoformat()})",
                        id=str(gk[0]),
                        value_date=str(pd.Timestamp(g[date_col].iloc[0]).date()),
                        count=len(g),
                    )
                )
    return out


def _etf_context(
    bundle: Bundle | None, canon: Canonical | None, rules: IngestRules, th: Thresholds, ok: bool
) -> dict[str, Any]:
    return {
        "rules": rules.as_json(),
        "thresholds": th.as_json(),
        "row_counts": {t: len(df) for t, df in canon.tables().items()} if canon and ok else {},
        "dropped_missing_values": canon.dropped_missing if canon else {},
        "queries": [
            {k: q[k] for k in ("query_id", "status", "rows", "required")}
            for q in (bundle.manifest["queries"] if bundle else [])
        ],
    }


def _publish(
    ws: Workspace,
    bundle: Bundle | None,
    bundle_id: str,
    tables: dict[str, pd.DataFrame] | None,
    issues: list[Issue],
    context: dict[str, Any],
    kind: str = INGEST_KIND,
) -> IngestResult:
    """Write the report and, for an accepted bundle (``tables`` given), its tables as one run."""
    accepted = tables is not None
    rep = report_json(bundle_id, accepted, issues, context)
    store, engine, _ = open_writer(ws)
    try:
        with store, store.begin(kind if accepted else REJECTED_KIND) as run:
            run.write_text("dq_report.json", json.dumps(rep, indent=2, default=str))
            run.write_text("dq_report.md", report_markdown(rep))
            if bundle is not None:
                run.write_bytes("bundle_manifest.json", (bundle.root / MANIFEST_NAME).read_bytes())
            if tables is not None:
                assert bundle is not None
                for name, df in tables.items():
                    _write_parquet(df, run.file(f"data/{name}.parquet"))
                _keep_bundle(ws, bundle)
            run_dir = run.publish(
                {
                    "bundle_id": bundle_id,
                    "manifest_sha256": bundle.manifest_sha256 if bundle else None,
                    "accepted": accepted,
                    "ingested_at": datetime.now(UTC).isoformat(timespec="seconds"),
                    "row_counts": context["row_counts"],
                    "issue_counts": rep["counts"],
                    "rules": context["rules"],
                    "thresholds": context["thresholds"],
                }
            )
            run_id = run.run_id
    finally:
        engine.dispose()
    return IngestResult(bundle_id, accepted, run_id, run_dir, rep["counts"])


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: None if v is None or v != v else v)
    df.to_parquet(path, index=False)


def _keep_bundle(ws: Workspace, bundle: Bundle) -> None:
    """Copy the raw bundle into ``bundles/<bundle_id>/`` atomically; reuse an identical copy."""
    for leftover in ws.bundles_dir.glob("_staging-*"):  # from an interrupted earlier ingest
        shutil.rmtree(leftover, ignore_errors=True)
    final = ws.bundles_dir / bundle.bundle_id
    if final.exists():
        existing = open_bundle(final)
        if existing.manifest_sha256 != bundle.manifest_sha256:
            raise BundleError(f"{final} exists with different content")
        return
    tmp = ws.bundles_dir / f"_staging-{bundle.bundle_id}"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(bundle.root, tmp)
    open_bundle(tmp)  # verify the copy before it becomes visible
    os.replace(tmp, final)
