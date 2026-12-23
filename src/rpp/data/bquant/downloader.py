"""BQuant downloader (step 5.2): runs INSIDE a BQuant notebook and writes a data bundle.

It issues one BQL string query per (dataset, field, role group), stores each response exactly as
returned (``raw/<query_id>.parquet``) and records the BQL text, timestamps, row counts and
checksums in ``manifest.json``. A failing optional query is recorded and the download goes on, so
the first bundle also shows which Bloomberg items work for which securities.

Every data item used below was checked against the BQL data-item catalogue (name and parameter
names). Two parameter *values* are not confirmed by the catalogue and are therefore set in the
spec, not here: ``price_ca_adj`` (default ``RAW``, unadjusted tradable prices for the ledger;
also passed to ``dividends()``, whose catalogue default is ``FULL``, so amounts match prices)
and the security tickers. The first bundle confirms or rejects them.

Dependencies inside BQuant: the standard library, pandas, a Parquet engine (pyarrow) and PyYAML.
It never installs or upgrades anything (numpy must not change in BQuant).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import platform
import shutil
import sys
import uuid
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from rpp.data.bundle import FORMAT, FORMAT_VERSION, MANIFEST_NAME, RAW_DIR, sha256_file

DOWNLOADER_VERSION = "1.3.0"
# BQL refuses very long daily series ("BQLLargeQueryError": ~30 years of one id fails, 12 years of
# 9 ids works; 2026-12-21). Long ranges are split into windows and big id lists into batches.
DEFAULT_MAX_YEARS = 10
DEFAULT_MAX_IDS = 25
NO_DATA = "no data returned (0 response items)"
CHAIN_OVERLAP_DAYS = 14  # covers any holiday run, so two windows share at least one trading day
ROLES = ("etf_listing", "stock", "index", "fx", "rate", "macro")
# What a series is for. Only one purpose may deflate real returns (decision D5-01).
PURPOSES = ("real_return_deflator", "linker_indexation", "cash_base")


class _Item(Protocol):
    name: str

    def df(self) -> Any: ...


class BqlService(Protocol):
    def execute(self, query: str) -> Sequence[_Item]: ...


@dataclass(frozen=True)
class FieldPlan:
    """One data item to download for the securities with the given roles."""

    dataset: str
    field: str
    template: str  # BQL item expression; {start} / {end} / {ca_adj} are filled in
    roles: tuple[str, ...]
    required: bool
    # Days each date window repeats from the previous one. Needed for items Bloomberg rebases at
    # the start of every request (tot_return_index_gross_dvds starts at the price on the first
    # day of the range: real bundle 2026-12-21), so ingest can chain the windows on a common day.
    overlap_days: int = 0


_ALL = ROLES
_PRICED = ("etf_listing", "stock", "index", "fx", "rate", "macro")
_LISTED = ("etf_listing", "stock")  # tradable listings: ISIN, exchange, corporate actions
_RANGE = "dates=range({start},{end})"

# Verified against the BQL data-item catalogue (see docs/step-5.2.md for the signatures used).
FIELD_PLAN: tuple[FieldPlan, ...] = (
    # Reference data: current values, so available_at is the download time (never back-dated).
    FieldPlan("reference", "name", "name()", _ALL, False),
    FieldPlan("reference", "crncy", "crncy()", _ALL, True),
    FieldPlan("reference", "security_typ", "security_typ()", _ALL, False),
    FieldPlan("reference", "id_isin", "id_isin()", _LISTED, True),
    FieldPlan("reference", "exch_code", "exch_code()", _LISTED, False),
    FieldPlan("reference", "fund_expense_ratio", "fund_expense_ratio()", ("etf_listing",), False),
    FieldPlan(
        "reference", "fund_euro_direct_ucits", "fund_euro_direct_ucits()", ("etf_listing",), False
    ),
    FieldPlan("reference", "fund_incept_dt", "fund_incept_dt()", ("etf_listing",), False),
    FieldPlan(
        "reference", "replication_strategy", "replication_strategy()", ("etf_listing",), False
    ),
    # The fund's own primary benchmark, as a bare ticker ("QW1A" for DBXN: check 5, 2026-12-21).
    FieldPlan("reference", "fund_benchmark_prim", "fund_benchmark_prim()", ("etf_listing",), False),
    FieldPlan("reference", "fund_domicile_typ", "fund_domicile_typ()", ("etf_listing",), False),
    FieldPlan("reference", "cntry_of_domicile", "cntry_of_domicile()", ("etf_listing",), False),
    # Daily prices. px_last uses the spec's ca_adj (RAW = unadjusted, for the ledger).
    FieldPlan(
        "prices", "px_last", "px_last(" + _RANGE + ",fill=NA,ca_adj={ca_adj})", _PRICED, True
    ),
    FieldPlan(
        "prices",
        "px_bid",
        "px_bid(" + _RANGE + ",fill=NA,ca_adj={ca_adj})",
        ("etf_listing",),
        False,
    ),
    FieldPlan(
        "prices",
        "px_ask",
        "px_ask(" + _RANGE + ",fill=NA,ca_adj={ca_adj})",
        ("etf_listing",),
        False,
    ),
    FieldPlan("prices", "px_volume", "px_volume(" + _RANGE + ",fill=NA)", ("etf_listing",), False),
    FieldPlan(
        "prices",
        "tot_return_index_gross_dvds",
        "tot_return_index_gross_dvds(" + _RANGE + ",fill=NA)",
        ("etf_listing",),
        False,
        overlap_days=CHAIN_OVERLAP_DAYS,
    ),
    # NAV per share (decision D5-05: NAV first). Daily only: per=M returned no values for any of
    # the 29 funds in check 5 (2026-12-21), while per=D gave DBXN's NAV from 2007-06-08.
    FieldPlan(
        "prices",
        "fund_net_asset_val",
        "fund_net_asset_val(" + _RANGE + ",fill=NA)",
        ("etf_listing",),
        False,
    ),
    FieldPlan(
        "aum",
        "fund_total_assets",
        # currency=EUR: without it AUM comes in the fund's own currency (XMJP GY in JPY).
        "fund_total_assets(" + _RANGE + ",per=M,fill=NA,currency=EUR)",
        ("etf_listing",),
        False,
    ),
    # Corporate actions.
    FieldPlan(
        "dividends",
        "dividends",
        "dividends(ex_date=range({start},{end}),ca_adj={ca_adj})",
        _LISTED,
        False,
    ),
    FieldPlan(
        "splits",
        "stock_splits",
        "stock_splits(effective_date=range({start},{end}))",
        _LISTED,
        False,
    ),
    # Macro release dates (stored; used for available_at only once their meaning is confirmed).
    FieldPlan(
        "macro_release", "eco_release_dt", "eco_release_dt(" + _RANGE + ")", ("macro",), False
    ),
)


@dataclass(frozen=True)
class DownloadSpec:
    name: str
    start: date
    end: date
    price_ca_adj: str
    securities: tuple[dict[str, Any], ...]
    text: str  # the spec file exactly as read, hashed into the manifest
    cash_rate: dict[str, Any] | None = None
    max_years_per_query: int = DEFAULT_MAX_YEARS
    max_ids_per_query: int = DEFAULT_MAX_IDS
    holdings: dict[str, Any] | None = None  # {"funds": [...], "dates": [...]} (ISO strings)

    @classmethod
    def from_yaml_text(cls, text: str, today: date | None = None) -> DownloadSpec:
        import yaml  # imported here so the rest of the module works without PyYAML

        d = yaml.safe_load(text)
        if not isinstance(d, dict):
            raise ValueError("spec must be a mapping")
        secs = d.get("securities") or []
        seen: set[str] = set()
        for s in secs:
            if s.get("role") not in ROLES:
                raise ValueError(f"security {s.get('id')!r}: role must be one of {ROLES}")
            if not isinstance(s.get("id"), str) or not s["id"].strip():
                raise ValueError("every security needs a Bloomberg id string")
            if s["id"] in seen:
                raise ValueError(f"duplicate security id {s['id']!r}")
            if "'" in s["id"]:
                raise ValueError(f"quote character in id {s['id']!r}")
            if s.get("purpose") is not None and s["purpose"] not in PURPOSES:
                raise ValueError(f"security {s['id']!r}: purpose must be one of {PURPOSES}")
            seen.add(s["id"])
        deflators = [s["id"] for s in secs if s.get("purpose") == "real_return_deflator"]
        if len(deflators) > 1:
            raise ValueError(f"only one real_return_deflator allowed, got {deflators}")
        if not secs:
            raise ValueError("spec lists no securities")
        start = _as_date(d["start"])
        end = _as_date(d["end"]) if d.get("end") else (today or date.today()) - timedelta(days=1)
        if end < start:
            raise ValueError(f"end {end} is before start {start}")
        ca_adj = str(d.get("price_ca_adj", "RAW"))
        if not ca_adj.isalnum():
            raise ValueError(f"price_ca_adj must be a plain word, got {ca_adj!r}")
        cash = d.get("cash_rate")
        if cash is not None:
            cash = _check_cash(cash, {s["id"]: s for s in secs})
        max_years = int(d.get("max_years_per_query", DEFAULT_MAX_YEARS))
        max_ids = int(d.get("max_ids_per_query", DEFAULT_MAX_IDS))
        if max_years < 1 or max_ids < 1:
            raise ValueError("max_years_per_query and max_ids_per_query must be >= 1")
        hold = d.get("holdings")
        if hold is not None:
            hold = _check_holdings(hold, {s["id"]: s for s in secs})
        return cls(
            name=str(d["name"]),
            start=start,
            end=end,
            price_ca_adj=ca_adj,
            securities=tuple(dict(s) for s in secs),
            text=text,
            cash_rate=cash,
            max_years_per_query=max_years,
            max_ids_per_query=max_ids,
            holdings=hold,
        )

    def ids_for(self, roles: Sequence[str]) -> list[str]:
        return [s["id"] for s in self.securities if s["role"] in roles]

    def as_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "price_ca_adj": self.price_ca_adj,
            "securities": list(self.securities),
            "cash_rate": self.cash_rate,
            "max_years_per_query": self.max_years_per_query,
            "max_ids_per_query": self.max_ids_per_query,
            "holdings": self.holdings,
        }


def _check_cash(cash: dict[str, Any], secs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Validate the cash-rate splice and return it with ISO date strings (JSON-safe)."""
    if cash.get("day_count") != "ACT/360":
        raise ValueError("cash_rate.day_count must be ACT/360 (decision D5-02)")
    out: dict[str, Any] = {"day_count": "ACT/360"}
    if set(cash) - {"day_count", "base"}:
        raise ValueError(f"cash_rate allows only day_count and base, got {sorted(cash)}")
    for part in ("base",):
        segs = []
        for seg in cash.get(part) or []:
            sid = seg.get("id")
            if sid not in secs or secs[sid]["role"] != "rate":
                raise ValueError(
                    f"cash_rate.{part}: {sid!r} must be a listed security with role rate"
                )
            lo = _as_date(seg["from"]).isoformat() if seg.get("from") else None
            hi = _as_date(seg["to"]).isoformat() if seg.get("to") else None
            if lo and hi and hi < lo:
                raise ValueError(f"cash_rate.{part}: {sid} ends before it starts")
            segs.append({"id": sid, "from": lo, "to": hi})
        out[part] = segs
    base = out["base"]
    if not base:
        raise ValueError("cash_rate.base needs at least one segment")
    for a, b in itertools.pairwise(base):
        if (
            not a["to"]
            or not b["from"]
            or date.fromisoformat(b["from"]) != (date.fromisoformat(a["to"]) + timedelta(days=1))
        ):
            raise ValueError("cash_rate.base segments must be contiguous with explicit dates")
    return out


def _check_holdings(hold: dict[str, Any], secs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Validate the holdings request: listed ETF funds and explicit snapshot dates."""
    if set(hold) - {"funds", "dates"}:
        raise ValueError(f"holdings allows only funds and dates, got {sorted(hold)}")
    funds = list(hold.get("funds") or [])
    dates = sorted({_as_date(x).isoformat() for x in hold.get("dates") or []})
    if not funds or not dates:
        raise ValueError("holdings needs at least one fund and one date")
    for f in funds:
        if f not in secs or secs[f]["role"] != "etf_listing":
            raise ValueError(f"holdings: {f!r} must be a listed security with role etf_listing")
    if len(set(funds)) != len(funds):
        raise ValueError("holdings: duplicate fund")
    return {"funds": funds, "dates": dates}


def quarter_ends(start: date, end: date) -> list[date]:
    """Calendar quarter-end dates in [start, end] (a helper for holdings schedules)."""
    out: list[date] = []
    y, q = start.year, (start.month - 1) // 3
    while True:
        m = 3 * (q + 1)
        d = date(y, m, 31 if m in (3, 12) else 30)
        if d > end:
            return out
        if d >= start:
            out.append(d)
        q += 1
        if q == 4:
            y, q = y + 1, 0


def date_windows(
    start: date, end: date, max_years: int, overlap_days: int = 0
) -> list[tuple[date, date]]:
    """Split [start, end] into consecutive windows of at most ``max_years``.

    Without overlap the windows tile the range exactly. With ``overlap_days`` each later window
    also repeats the last ``overlap_days`` days of the one before it.
    """
    out: list[tuple[date, date]] = []
    lo = start
    while True:
        try:
            nxt = lo.replace(year=lo.year + max_years)
        except ValueError:  # 29 February
            nxt = lo.replace(year=lo.year + max_years, day=28) + timedelta(days=1)
        hi = min(end, nxt - timedelta(days=1))
        out.append((lo, hi))
        if hi >= end:
            return out
        lo = hi + timedelta(days=1)
        if overlap_days:
            lo = max(out[-1][0] + timedelta(days=1), lo - timedelta(days=overlap_days))


def _as_date(v: Any) -> date:
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    return date.fromisoformat(str(v))


def build_queries(spec: DownloadSpec) -> list[dict[str, Any]]:
    """Expand the field plan into concrete BQL string queries (one data item each).

    Time series are split into date windows of at most ``max_years_per_query`` and id batches of
    at most ``max_ids_per_query``. A plan that needs one query keeps the plain id
    ``<dataset>__<field>``; otherwise the parts are ``<dataset>__<field>__NNN``. Windows tile the
    range, except for items with ``overlap_days`` (rebased per request), whose windows repeat a few
    days so that ingest can chain them.
    """
    out: list[dict[str, Any]] = []
    for fp in FIELD_PLAN:
        ids = spec.ids_for(fp.roles)
        if not ids:
            continue
        windows = (
            date_windows(spec.start, spec.end, spec.max_years_per_query, fp.overlap_days)
            if "{start}" in fp.template
            else [(spec.start, spec.end)]
        )
        n = spec.max_ids_per_query
        batches = [ids[i : i + n] for i in range(0, len(ids), n)]
        parts = [(w, b) for w in windows for b in batches]
        for k, ((lo, hi), batch) in enumerate(parts):
            item = fp.template.format(
                start=lo.isoformat(), end=hi.isoformat(), ca_adj=spec.price_ca_adj
            )
            universe = "[" + ",".join(f"'{i}'" for i in batch) + "]"
            qid = f"{fp.dataset}__{fp.field}" + (f"__{k:03d}" if len(parts) > 1 else "")
            out.append(
                {
                    "query_id": qid,
                    "dataset": fp.dataset,
                    "field": fp.field,
                    "ids": batch,
                    "bql": f"get({item}) for({universe})",
                    "required": fp.required,
                }
            )
    if spec.holdings:
        for fund in spec.holdings["funds"]:
            for d in spec.holdings["dates"]:
                tag = fund.lower().replace(" ", "-")
                out.append(
                    {
                        "query_id": f"holdings__{tag}__{d.replace('-', '')}",
                        "dataset": "holdings",
                        "field": d,  # the snapshot date asked for
                        "ids": [fund],
                        "bql": f"get(id()) for(holdings('{fund}',dates={d}))",
                        "required": False,
                    }
                )
    return out


def _utc() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _parquet_safe(df: Any) -> Any:
    """Index to columns; mixed object columns to strings so Parquet can store them as-is."""
    df = df.reset_index()
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].map(lambda v: None if v is None or v != v else str(v))
    df.columns = [str(c) for c in df.columns]
    return df


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for mod in ("pandas", "numpy", "pyarrow", "bql"):
        try:
            out[mod] = getattr(__import__(mod), "__version__", "unknown")
        except ImportError:
            out[mod] = None
    return out


def run_download(
    bq: BqlService,
    spec: DownloadSpec,
    out_dir: Path,
    *,
    log: Callable[[str], None] = print,
) -> Path:
    """Run every query, write the bundle folder and a zip of it. Returns the zip path."""
    created = datetime.now(UTC)
    bundle_id = f"bq-{created:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / f"{bundle_id}.partial"
    (work / RAW_DIR).mkdir(parents=True)
    records: list[dict[str, Any]] = []
    for q in build_queries(spec):
        rec = dict(q, requested_at=_utc(), file=None, sha256=None, rows=None, columns=[])
        rec["response_name"] = None
        rec["error"] = None
        try:
            resp = list(bq.execute(q["bql"]))
            if len(resp) == 0:
                # Seen for holdings of swap-based funds, ETCs and dates before a fund reported.
                raise RuntimeError(NO_DATA)
            if len(resp) != 1:
                raise RuntimeError(f"expected 1 response item, got {len(resp)}")
            df = _parquet_safe(resp[0].df())
            rel = f"{RAW_DIR}/{q['query_id']}.parquet"
            df.to_parquet(work / rel, index=False)
            rec.update(
                status="ok",
                file=rel,
                sha256=sha256_file(work / rel),
                rows=len(df),
                columns=list(df.columns),
                response_name=str(resp[0].name),
            )
            log(f"ok     {q['query_id']}: {len(df)} rows, columns {list(df.columns)}")
        except Exception as e:  # recorded in the manifest; ingest decides if it is critical
            rec.update(status="error", error=f"{type(e).__name__}: {e}")
            flag = "ERROR " if q["required"] else "failed"
            log(f"{flag} {q['query_id']}: {rec['error']}")
        rec["completed_at"] = _utc()
        records.append(rec)
    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "bundle_id": bundle_id,
        "created_at": created.isoformat(timespec="seconds"),
        "source": "bloomberg-bquant-bql",
        "downloader_version": DOWNLOADER_VERSION,
        "environment": _versions(),
        "spec_sha256": hashlib.sha256(spec.text.encode("utf-8")).hexdigest(),
        "spec": spec.as_json(),
        "queries": records,
    }
    (work / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    final = out_dir / bundle_id
    os.replace(work, final)
    zpath = out_dir / f"{bundle_id}.zip"
    with zipfile.ZipFile(zpath.with_suffix(".zip.partial"), "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(final.rglob("*")):
            if p.is_file():
                zf.write(p, f"{bundle_id}/{p.relative_to(final).as_posix()}")
    os.replace(zpath.with_suffix(".zip.partial"), zpath)
    n_err = sum(r["status"] != "ok" for r in records)
    n_req = sum(r["status"] != "ok" and r["required"] for r in records)
    log(f"bundle {bundle_id}: {len(records)} queries, {n_err} failed ({n_req} required)")
    log(f"download this file: {zpath}")
    return zpath


def remove_partials(out_dir: Path) -> None:
    """Delete leftovers of an interrupted download (never a finished bundle)."""
    for p in out_dir.glob("*.partial"):
        shutil.rmtree(p) if p.is_dir() else p.unlink()
