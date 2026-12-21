"""Raw BQL responses -> canonical long tables with point-in-time timestamps (principle 2).

Every canonical row carries ``available_at`` (UTC) and ``available_at_source``:

* ``bloomberg:<field>``: a Bloomberg timestamp, e.g. a dividend declaration date;
* ``rule:<name>``: an explicit, configured publication rule (principle 2 allows these where
  Bloomberg gives no announcement time);
* ``download_time``: current-value reference data, knowable only from the download onwards;
* ``unknown``: excluded from strict point-in-time use.

The raw column layout of BQL responses (an ``ID`` index, ``DATE`` and ``CURRENCY`` metadata
columns and a value column named after the response item) is checked, not assumed: anything
unexpected is a critical ``schema`` issue that blocks ingestion.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from rpp.data.bundle import Bundle, QueryRecord
from rpp.data.validate.issues import Issue, Severity

UNKNOWN = "unknown"


@dataclass(frozen=True)
class IngestRules:
    """Publication rules, recorded in every ingest run's metadata."""

    price_available_after_days: int = 1  # close of value_date known by 00:00 UTC next day
    rate_available_after_hours: int = 36  # e.g. EUR STR for T is published T+1 ~08:00 CET
    macro_release_after_days: int = 1  # Bloomberg release date (eco_release_dt) + 1 day
    macro_publication_lag_days: int = 45  # fallback when no release date is matched
    dividend_available_after_days: int = 1  # declared date + 1 day
    # Fund holdings snapshot dated D is treated as public from D + this lag. ASSUMPTION: Bloomberg
    # showed iShares holdings reported 2026-12-10 when queried 2026-12-21 (11 days); 30 days is a
    # conservative cover until the real lag is known. Holdings feed diagnostics, not trades.
    holdings_available_after_days: int = 30
    # Fallbacks when Bloomberg gives no announcement date: a dividend or split is certainly
    # public by its ex / effective date (00:00 UTC).

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


HOLDINGS_COLUMNS = [
    "fund", "as_of_date", "security", "position_type", "report_date", "weight", "position",
    "market_value", "currency", "available_at", "available_at_source",
]  # fmt: skip


@dataclass
class Canonical:
    reference: pd.DataFrame
    prices: pd.DataFrame
    dividends: pd.DataFrame
    splits: pd.DataFrame
    macro_release: pd.DataFrame
    holdings: pd.DataFrame = field(default_factory=lambda: _empty(HOLDINGS_COLUMNS))
    dropped_missing: dict[str, int] = field(default_factory=dict)

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "reference": self.reference,
            "prices": self.prices,
            "dividends": self.dividends,
            "splits": self.splits,
            "macro_release": self.macro_release,
            "holdings": self.holdings,
        }


PRICE_COLUMNS = [
    "id", "field", "value_date", "value", "currency", "available_at", "available_at_source",
]  # fmt: skip
REFERENCE_COLUMNS = ["id", "field", "value", "available_at", "available_at_source"]
DIVIDEND_COLUMNS = [
    "id", "ex_date", "pay_date", "record_date", "declared_date", "amount", "currency",
    "dividend_type", "frequency", "net_gross", "act_est", "status", "raw",
    "available_at", "available_at_source",
]  # fmt: skip
SPLIT_COLUMNS = [
    "id", "effective_date", "declared_date", "ratio", "raw", "available_at", "available_at_source",
]  # fmt: skip
MACRO_RELEASE_COLUMNS = ["id", "value_date", "release_date"]

# Raw column names (case-insensitive) for the event datasets, as returned by BQL in PK's first
# real bundle (2026-12-16): dividends() -> ID, EX_DATE, DATE, PAY_DATE, FREQUENCY, DECLARED_DATE,
# TYPE, CURRENCY, NET_GROSS, ACT_EST_DEC, STATUS, RECORD_DATE + the amount in the column named
# after the response; stock_splits() -> ID, DATE, EFFECTIVE_DATE, ANNOUNCED_DATE + the response
# column. A layout without the required columns is a critical schema issue, never a guess.
_DIV_CANDIDATES: dict[str, tuple[str, ...]] = {
    "ex_date": ("ex_date",),
    "pay_date": ("pay_date",),
    "record_date": ("record_date",),
    "declared_date": ("declared_date",),
    "currency": ("currency",),
    "dividend_type": ("type",),
    "frequency": ("frequency",),
    "net_gross": ("net_gross",),
    "act_est": ("act_est_dec",),
    "status": ("status",),
}
_SPLIT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "effective_date": ("effective_date",),
    "declared_date": ("announced_date",),
}
_PARTIAL_ERRORS = ("partial errors", "partial_errors")


def _col(df: pd.DataFrame, *names: str) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lower:
            return str(lower[n.lower()])
    return None


def _empty(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in columns})


def _utc_ts(values: Any) -> pd.Series:
    return pd.to_datetime(values, utc=True)


def _read(bundle: Bundle, q: QueryRecord) -> pd.DataFrame:
    assert q.file is not None
    return pd.read_parquet(bundle.root / q.file)


def _value_col(df: pd.DataFrame, q: QueryRecord) -> str | None:
    if q.response_name and q.response_name in df.columns:
        return q.response_name
    meta = {"id", "date", "currency", "index", "orig_ids"}
    rest = [str(c) for c in df.columns if str(c).lower() not in meta]
    return rest[0] if len(rest) == 1 else None


def normalize(
    bundle: Bundle, rules: IngestRules, ingested_at: datetime
) -> tuple[Canonical, list[Issue]]:
    issues: list[Issue] = []
    roles = {s["id"]: s["role"] for s in bundle.securities}
    core_ids = {i for i, r in roles.items() if r in ("etf_listing", "stock", "index")}
    ref_parts: list[pd.DataFrame] = []
    px_parts: list[pd.DataFrame] = []
    div_parts: list[pd.DataFrame] = []
    split_parts: list[pd.DataFrame] = []
    rel_parts: list[pd.DataFrame] = []
    hold_parts: list[pd.DataFrame] = []
    dropped: dict[str, int] = {}

    for q in bundle.queries:
        if q.status != "ok" and q.dataset == "holdings" and _no_data(q.error):
            issues.append(
                Issue(
                    rule="holdings_unavailable",
                    severity=Severity.INFO,
                    message=f"{q.query_id}: Bloomberg has no holdings for this fund and date",
                    id=q.ids[0] if q.ids else None,
                )
            )
            continue
        if q.status != "ok":
            issues.append(
                Issue(
                    rule="query_failed",
                    severity=Severity.CRITICAL if q.required else Severity.WARNING,
                    message=f"{q.query_id} failed in BQuant: {q.error}",
                )
            )
            continue
        df = _read(bundle, q)
        id_col = _col(df, "ID")
        if id_col is None:
            issues.append(_schema(q, "no ID column", df))
            continue
        df, partial = _partial_errors(df, q, id_col, core_ids)
        issues += partial
        if q.dataset == "holdings":
            part = _holdings(df, q, id_col, rules, issues)
            if part is not None:
                hold_parts.append(part)
            continue
        if q.dataset in ("dividends", "splits"):
            cands: dict[str, tuple[str, ...]] = (
                _DIV_CANDIDATES if q.dataset == "dividends" else _SPLIT_CANDIDATES
            )
            part = _events(df, q, id_col, cands, rules, issues, dropped)
            if part is not None:
                (div_parts if q.dataset == "dividends" else split_parts).append(part)
            continue
        vcol = _value_col(df, q)
        if vcol is None:
            issues.append(_schema(q, "cannot identify the value column", df))
            continue
        if q.dataset == "reference":
            vals = df[vcol]
            keep = vals.notna()
            ref_parts.append(
                pd.DataFrame(
                    {
                        "id": df.loc[keep, id_col].astype(str),
                        "field": q.field,
                        "value": vals[keep].map(_to_text),
                        "available_at": _utc_ts(q.completed_at),
                        "available_at_source": "download_time",
                    }
                )
            )
            continue
        date_col = _col(df, "DATE")
        if date_col is None:
            issues.append(_schema(q, "time series without a DATE column", df))
            continue
        values = pd.to_numeric(df[vcol], errors="coerce")
        if q.dataset == "macro_release":
            ok = df[vcol].notna()
            rel_parts.append(
                pd.DataFrame(
                    {
                        "id": df.loc[ok, id_col].astype(str),
                        "value_date": pd.to_datetime(df.loc[ok, date_col]).dt.normalize(),
                        "release_date": df.loc[ok, vcol].map(_to_text),
                    }
                )
            )
            continue
        keep = values.notna()
        dropped[q.query_id] = int((~keep).sum())
        vd = pd.to_datetime(df.loc[keep, date_col]).dt.normalize()
        ids = df.loc[keep, id_col].astype(str)
        role = ids.map(roles)
        is_macro = role.eq("macro").to_numpy()
        is_rate = role.eq("rate").to_numpy()
        lag_h = np.select(
            [is_macro, is_rate],
            [24 * rules.macro_publication_lag_days, rules.rate_available_after_hours],
            24 * rules.price_available_after_days,
        )
        avail = vd.dt.tz_localize("UTC") + pd.to_timedelta(lag_h, unit="h")
        source = np.select(
            [is_macro, is_rate],
            [
                f"rule:lag_{rules.macro_publication_lag_days}d",
                f"rule:t_plus_{rules.rate_available_after_hours}h",
            ],
            f"rule:close_plus_{rules.price_available_after_days}d",
        ).astype(object)
        # The macro lag assumes observations dated at period end. Any other date convention is
        # unconfirmed, so those rows get no availability (excluded from strict runs).
        odd = is_macro & ~vd.dt.is_month_end.to_numpy()
        avail = avail.mask(odd)
        source[odd] = UNKNOWN
        ccy_col = _col(df, "CURRENCY")
        px_parts.append(
            pd.DataFrame(
                {
                    "id": ids,
                    "field": q.field,
                    "value_date": vd,
                    "value": values[keep].astype("float64"),
                    "currency": df.loc[keep, ccy_col].map(_to_text) if ccy_col else None,
                    "available_at": avail,
                    "available_at_source": source,
                    "_part": q.query_id,
                }
            )
        )

    px_parts = _chain_rebased(px_parts, issues)
    prices = _concat(px_parts, PRICE_COLUMNS)
    macro_release = _concat(rel_parts, MACRO_RELEASE_COLUMNS)
    _apply_release_dates(prices, macro_release, rules)
    canon = Canonical(
        reference=_concat(ref_parts, REFERENCE_COLUMNS),
        prices=prices,
        dividends=_concat(div_parts, DIVIDEND_COLUMNS),
        splits=_concat(split_parts, SPLIT_COLUMNS),
        macro_release=macro_release,
        holdings=_concat(hold_parts, HOLDINGS_COLUMNS),
        dropped_missing=dropped,
    )
    for t in canon.tables().values():
        t.insert(0, "bundle_id", bundle.bundle_id)
        t["ingested_at"] = pd.Timestamp(ingested_at)
    return canon, issues


def _apply_release_dates(prices: pd.DataFrame, rel: pd.DataFrame, rules: IngestRules) -> None:
    """Macro observations known from Bloomberg's release date + 1 day, where one is matched.

    In PK's first real bundle, eco_release_dt returned one row per month-end observation with its
    actual release date (e.g. 2026-09-30 -> 2026-10-16). Unmatched rows keep the lag rule.
    """
    if prices.empty or rel.empty:
        return
    r = rel.assign(
        value_date=pd.to_datetime(rel["value_date"]),
        release=pd.to_datetime(rel["release_date"], errors="coerce"),
    ).dropna(subset=["release"])
    r = r[r["release"] >= r["value_date"]].drop_duplicates(["id", "value_date"], keep="last")
    key = pd.MultiIndex.from_frame(r[["id", "value_date"]])
    release = pd.Series(r["release"].to_numpy(), index=key)
    macro = prices["available_at_source"].astype(str).str.startswith("rule:lag_")
    idx = pd.MultiIndex.from_arrays(
        [prices.loc[macro, "id"], pd.to_datetime(prices.loc[macro, "value_date"])]
    )
    found = release.reindex(idx)
    hit = found.notna().to_numpy()
    rows = prices.index[macro][hit]
    known = pd.to_datetime(found[hit].to_numpy()).tz_localize("UTC") + pd.Timedelta(
        days=rules.macro_release_after_days
    )
    prices.loc[rows, "available_at"] = known
    prices.loc[rows, "available_at_source"] = "bloomberg:eco_release_dt"


def _events(
    df: pd.DataFrame,
    q: QueryRecord,
    id_col: str,
    cands: dict[str, tuple[str, ...]],
    rules: IngestRules,
    issues: list[Issue],
    dropped: dict[str, int],
) -> pd.DataFrame | None:
    found = {k: _col(df, *v) for k, v in cands.items()}
    value_key = "amount" if q.dataset == "dividends" else "ratio"
    found[value_key] = q.response_name if q.response_name in df.columns else None
    anchor = "ex_date" if q.dataset == "dividends" else "effective_date"
    required = (anchor, value_key) if q.dataset == "dividends" else (anchor,)
    if len(df) and any(found.get(k) is None for k in required):
        issues.append(_schema(q, f"needs columns for {required}; mapping must be confirmed", df))
        return None
    if len(df):
        # BQL returns placeholder rows (no date, no value) for securities without events.
        empty = df[found[anchor]].isna() & (
            df[found[value_key]].isna() if found.get(value_key) else True
        )
        dropped[q.query_id] = int(empty.sum())
        df = df[~empty]
    out = pd.DataFrame({"id": df[id_col].astype(str)})
    for k in (*cands, value_key):
        c = found.get(k)
        if k == value_key:
            out[k] = pd.to_numeric(df[c], errors="coerce") if c else np.nan
        elif k.endswith("_date"):
            out[k] = pd.to_datetime(df[c], errors="coerce").dt.normalize() if c else pd.NaT
        else:
            out[k] = df[c].map(_to_text) if c else None
    out["raw"] = [json.dumps(r, default=str, sort_keys=True) for r in df.to_dict("records")]
    decl = found.get("declared_date")
    if decl:
        dd = pd.to_datetime(df[decl], errors="coerce").dt.normalize()
        avail = dd.dt.tz_localize("UTC") + pd.Timedelta(days=rules.dividend_available_after_days)
        source = pd.Series(np.where(avail.notna(), f"bloomberg:{decl}", UNKNOWN), index=df.index)
    else:
        avail = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
        source = pd.Series(UNKNOWN, index=df.index)
    # Fallback when Bloomberg gives no announcement date: a dividend or split is certainly
    # public by its ex / effective date (00:00 UTC).
    fallback = pd.Series(pd.to_datetime(out[anchor]), index=df.index).dt.tz_localize("UTC")
    use_fb = avail.isna() & fallback.notna()
    out["available_at"] = avail.where(~use_fb, fallback).to_numpy()
    out["available_at_source"] = source.where(~use_fb, f"rule:{anchor}").to_numpy()
    return out


# Items Bloomberg rebases at the start of each request: tot_return_index_gross_dvds starts at the
# day's price (real bundle 2026-12-21: -18% "jumps" for IVV on 2015-01-02 and 2025-01-02, the first
# days of the 2nd and 3rd 10-year windows). Their windows overlap (downloader 1.2) and are chained.
REBASED_FIELDS = frozenset({"tot_return_index_gross_dvds"})


def _no_data(error: str | None) -> bool:
    # downloader 1.2 message, and 1.1's for the same case (real bundle 2026-12-21)
    e = error or ""
    return "0 response items" in e or "expected 1 response item, got 0" in e


def _chain_rebased(parts: list[pd.DataFrame], issues: list[Issue]) -> list[pd.DataFrame]:
    """Chain the date windows of rebased fields into one level series per id.

    Windows are taken in date order. Each later window is scaled so that its value on the last
    day it shares with the chain so far (both values present) equals the chain's value, then only
    its later days are appended. A window with no shared day cannot be chained: its rows are
    dropped with a warning rather than kept at a wrong level.
    """
    keep = [p.drop(columns="_part") for p in parts if not p["field"].isin(REBASED_FIELDS).any()]
    reb = [p for p in parts if p["field"].isin(REBASED_FIELDS).any()]
    if not reb:
        return keep
    allr = pd.concat(reb, ignore_index=True)
    for (sid, fld), g in allr.groupby(["id", "field"], sort=True):
        windows = sorted(
            (w.sort_values("value_date") for _, w in g.groupby("_part")),
            key=lambda w: w["value_date"].min(),
        )
        chain = windows[0]
        for w in windows[1:]:
            common = chain.merge(w, on="value_date", suffixes=("_c", "_w"))
            common = common[common["value_c"].notna() & common["value_w"].notna()]
            common = common[common["value_w"] != 0]
            if common.empty:
                lo, hi = w["value_date"].min().date(), w["value_date"].max().date()
                issues.append(
                    Issue(
                        "chain_gap",
                        Severity.WARNING,
                        f"{fld}: window {lo}..{hi} shares no day with the earlier data, so it "
                        "cannot be chained; its rows are dropped",
                        id=str(sid),
                        count=len(w),
                    )
                )
                continue
            last = common.iloc[-1]
            w = w.assign(value=w["value"] * (last["value_c"] / last["value_w"]))
            chain = pd.concat([chain, w[w["value_date"] > chain["value_date"].max()]])
        keep.append(chain.drop(columns="_part"))
    return keep


def _holdings(
    df: pd.DataFrame, q: QueryRecord, id_col: str, rules: IngestRules, issues: list[Issue]
) -> pd.DataFrame | None:
    """One fund's holdings snapshot (``get(id()) for(holdings(fund, dates=D))``).

    Layout seen in PK's probe (2026-12-21): ID (the holding), SOURCE, POSITION_TYPE (L/S),
    REPORT_DATE, POSITION, POSITION_CHANGE, WEIGHTS (percent, sums to 100), CURRENCY,
    REPORTED_MKT_VAL, DATE, ORIG_IDS (the fund). Every line is kept as returned (cash, futures
    and negative weights included); analyses choose which lines to use. Weight is stored as a
    fraction. A security listed twice with the same position type is summed.
    """
    need = {"weights": _col(df, "WEIGHTS"), "report_date": _col(df, "REPORT_DATE")}
    missing = [k for k, v in need.items() if v is None]
    if missing:
        issues.append(_schema(q, f"holdings without {missing}", df))
        return None
    fund = q.ids[0]
    as_of = pd.Timestamp(q.field).normalize()
    pt, pos, mv, ccy = (
        _col(df, c) for c in ("POSITION_TYPE", "POSITION", "REPORTED_MKT_VAL", "CURRENCY")
    )
    out = pd.DataFrame(
        {
            "security": df[id_col].astype(str).str.split().str.join(" "),
            "position_type": df[pt].map(_to_text).fillna("") if pt else "",
            "report_date": pd.to_datetime(df[need["report_date"]], errors="coerce").dt.normalize(),
            "weight": pd.to_numeric(df[need["weights"]], errors="coerce") / 100.0,
            "position": pd.to_numeric(df[pos], errors="coerce") if pos else np.nan,
            "market_value": pd.to_numeric(df[mv], errors="coerce") if mv else np.nan,
            "currency": df[ccy].map(_to_text) if ccy else None,
        }
    )
    out = out[out["weight"].notna()]
    if out.empty:
        issues.append(
            Issue("holdings_empty", Severity.WARNING, f"{q.query_id}: no holdings", id=fund)
        )
        return None
    out = out.groupby(["security", "position_type"], as_index=False, dropna=False).agg(
        report_date=("report_date", "max"),
        weight=("weight", "sum"),
        position=("position", "sum"),
        market_value=("market_value", "sum"),
        currency=("currency", "first"),
    )
    total = float(out["weight"].sum())
    if abs(total - 1.0) > 0.02:
        issues.append(
            Issue(
                "holdings_weight_sum",
                Severity.WARNING,
                f"{q.query_id}: weights sum to {total:.4f}, not 1",
                id=fund,
            )
        )
    out.insert(0, "fund", fund)
    out.insert(1, "as_of_date", as_of)
    out["available_at"] = (
        as_of + pd.Timedelta(days=rules.holdings_available_after_days)
    ).tz_localize("UTC")
    out["available_at_source"] = f"rule:snapshot_plus_{rules.holdings_available_after_days}d"
    return out[HOLDINGS_COLUMNS]


def _partial_errors(
    df: pd.DataFrame, q: QueryRecord, id_col: str, critical_ids: set[str]
) -> tuple[pd.DataFrame, list[Issue]]:
    """BQL adds a 'Partial Errors' column when an item fails for some ids: surface it.

    Critical only for a required item on a tradable or benchmark security; e.g. crncy() is
    "unsupported security type" for the HICP index, which is harmless (a warning).
    """
    col = _col(df, *_PARTIAL_ERRORS)
    if col is None:
        return df, []
    bad = df[col].notna() & df[col].astype(str).str.strip().ne("")
    issues = [
        Issue(
            "partial_error",
            Severity.CRITICAL if q.required and str(sid) in critical_ids else Severity.WARNING,
            f"{q.query_id}: Bloomberg reported an error for this id: {msg}",
            id=str(sid),
            count=int(n),
        )
        for (sid, msg), n in df[bad].groupby([id_col, col]).size().items()
    ]
    return df.drop(columns=[col]), issues


def _schema(q: QueryRecord, why: str, df: pd.DataFrame) -> Issue:
    return Issue(
        rule="schema",
        severity=Severity.CRITICAL,
        message=f"{q.query_id}: {why}; columns returned: {list(df.columns)}",
    )


def _to_text(v: Any) -> str | None:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, str) and not v.strip():
        return None  # BQL sends '' where a series has no currency (EONIA, HICP)
    if isinstance(v, pd.Timestamp):
        return str(v.date().isoformat() if v == v.normalize() else v.isoformat())
    return str(v)


def _concat(parts: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]
    if not parts:
        return _empty(columns)
    out = pd.concat(parts, ignore_index=True)
    return out[columns]
