"""Data-quality rules for one bundle (architecture §3.2).

Critical rules block ingestion; warnings are reported. Thresholds are explicit and recorded in
the report. Rules not built in step 5.2, because the data they check arrives later: exchange
holiday calendars, spliced-series continuity at proxy joins and holdings-weight sums (step 5.4).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from rpp.data.bundle import Bundle
from rpp.data.ingest.normalize import UNKNOWN, Canonical
from rpp.data.validate.issues import Issue, Severity

POSITIVE_FIELDS = (
    "px_last", "px_bid", "px_ask", "tot_return_index_gross_dvds", "fund_net_asset_val"
)  # fmt: skip
DAILY_ROLES = ("etf_listing", "stock", "index", "fx")  # rates can sit flat; macro is monthly
SIGNED_ROLES = ("rate",)  # rates can be negative (EUR STR 2019-2022): only finiteness is checked
MARKET_ROLES = ("etf_listing", "index")  # peers that explain market-wide moves


@dataclass(frozen=True)
class Thresholds:
    max_gap_business_days: int = 5
    stale_run_days: int = 5
    jump_robust_sigmas: float = 8.0
    corporate_action_window_days: int = 2
    peer_window_days: int = 1  # a peer's move on the same day, or one day either side
    peer_min_ratio: float = 0.5  # the peer moved the same way by at least half as much
    tr_unexplained_distribution: float = 0.002  # 20bp in one day with no dividend on record
    late_start_days: int = 45  # monthly series first print can lag the start by a month
    max_examples: int = 5

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


def run_rules(bundle: Bundle, canon: Canonical, th: Thresholds) -> list[Issue]:
    spec = {s["id"]: s for s in bundle.securities}
    px = canon.prices
    out: list[Issue] = []
    out += _unknown_ids(spec, canon)
    out += _duplicates(px)
    out += _duplicate_events(canon)
    if out:  # identity or uniqueness broken: series checks would be meaningless
        return out
    out += _bad_values(px, [i for i, s in spec.items() if s.get("role") in SIGNED_ROLES])
    out += _identity(spec, canon.reference, px)
    out += _missing_series(spec, px)
    out += _late_start(spec, px, _planned_starts(bundle), th)
    last = px[px["field"] == "px_last"]
    events = _event_dates(canon)
    market = {
        str(sid): _log_returns(g)
        for sid, g in last.groupby("id")
        if spec.get(str(sid), {}).get("role") in MARKET_ROLES
    }
    for sid, g in last.groupby("id"):
        role = spec.get(str(sid), {}).get("role")
        if role not in DAILY_ROLES:
            continue
        s = g.set_index(pd.to_datetime(g["value_date"]))["value"].sort_index()
        out += _gaps(str(sid), s, th)
        out += _stale(str(sid), s, th)
        peers = {k: v for k, v in market.items() if k != str(sid)} if role in MARKET_ROLES else {}
        out += _jumps(str(sid), s, events.get(str(sid), []), peers, th)
    out += _bid_ask(px, th)
    out += _tr_vs_pr(px, canon.dividends, th)
    macro_ids = [i for i, s in spec.items() if s.get("role") == "macro"]
    odd = px[px["id"].isin(macro_ids) & (px["available_at_source"] == UNKNOWN)]
    for sid, g in odd.groupby("id"):
        out.append(
            Issue(
                "macro_date_convention",
                Severity.WARNING,
                f"{len(g)} observations not dated at month end: the publication-lag rule assumes "
                "period-end dates, so these rows have unknown availability until confirmed",
                id=str(sid),
                value_date=str(pd.Timestamp(g["value_date"].iloc[0]).date()),
                count=len(g),
            )
        )
    unknown = sum(
        int((t["available_at_source"] == UNKNOWN).sum())
        for t in (px, canon.dividends, canon.splits)
    )
    if unknown:
        out.append(
            Issue(
                "availability_unknown",
                Severity.INFO,
                f"{unknown} rows have no availability date and are excluded from strict "
                "point-in-time runs",
                count=unknown,
            )
        )
    return out


def has_critical(issues: list[Issue]) -> bool:
    return any(i.severity is Severity.CRITICAL for i in issues)


def _unknown_ids(spec: dict[str, Any], canon: Canonical) -> list[Issue]:
    seen: set[str] = set()
    for t in canon.tables().values():
        if "id" in t.columns:
            seen |= set(t["id"].dropna().astype(str))
    extra = sorted(seen - set(spec))
    if not extra:
        return []
    return [Issue("unknown_security", Severity.CRITICAL, f"ids not in the spec: {extra}")]


def _duplicates(px: pd.DataFrame) -> list[Issue]:
    d = px[px.duplicated(["id", "field", "value_date"], keep=False)]
    if d.empty:
        return []
    return [
        Issue(
            "duplicate_key",
            Severity.CRITICAL,
            f"{len(d)} rows share (id, field, value_date) within the bundle",
            count=len(d),
        )
    ]


def _duplicate_events(canon: Canonical) -> list[Issue]:
    """Corporate actions are vintaged by (id, ex_date, dividend_type) and (id, effective_date):
    two rows on one key in a bundle would leave only one visible, so refuse them."""
    out: list[Issue] = []
    for table, key in (
        ("dividends", ["id", "ex_date", "dividend_type"]),
        ("splits", ["id", "effective_date"]),
    ):
        df = canon.tables()[table]
        d = df[df.duplicated(key, keep=False)] if not df.empty else df
        if not d.empty:
            out.append(
                Issue(
                    "duplicate_key",
                    Severity.CRITICAL,
                    f"{len(d)} {table} rows share ({', '.join(key)}) within the bundle",
                    id=str(d["id"].iloc[0]),
                    count=len(d),
                )
            )
    return out


def _bad_values(px: pd.DataFrame, signed_ids: list[str]) -> list[Issue]:
    out: list[Issue] = []
    v = px["value"].astype("float64")
    must_be_positive = px["field"].isin(POSITIVE_FIELDS) & ~px["id"].isin(signed_ids)
    bad = (~np.isfinite(v)) | (must_be_positive & (v <= 0)) | (v < 0) & (px["field"] == "px_volume")
    for (sid, fld), g in px[bad].groupby(["id", "field"]):
        out.append(
            Issue(
                "bad_value",
                Severity.CRITICAL,
                f"{fld}: {len(g)} non-finite or non-positive values",
                id=str(sid),
                value_date=str(pd.Timestamp(g["value_date"].iloc[0]).date()),
                count=len(g),
            )
        )
    return out


def _identity(spec: dict[str, Any], ref: pd.DataFrame, px: pd.DataFrame) -> list[Issue]:
    out: list[Issue] = []
    refmap = {(r.id, r.field): r.value for r in ref.itertuples()}
    for sid, s in spec.items():
        exp_name = s.get("expected_name_contains")
        got_name = refmap.get((sid, "name"))
        if exp_name and (got_name is None or str(exp_name).lower() not in str(got_name).lower()):
            out.append(
                Issue(
                    "name_mismatch",
                    _severity(s),
                    f"expected the Bloomberg name to contain {exp_name!r}, got {got_name!r}: "
                    "the ticker may point at a different series",
                    id=sid,
                )
            )
        exp_isin = s.get("expected_isin")
        got_isin = refmap.get((sid, "id_isin"))
        if exp_isin and got_isin != exp_isin:
            out.append(
                Issue(
                    "isin_mismatch",
                    Severity.CRITICAL,
                    f"expected ISIN {exp_isin}, Bloomberg returned {got_isin}",
                    id=sid,
                )
            )
        exp_ccy = s.get("expected_currency")
        got_ccy = refmap.get((sid, "crncy"))
        if exp_ccy and got_ccy != exp_ccy:
            out.append(
                Issue(
                    "currency_mismatch",
                    Severity.CRITICAL,
                    f"expected currency {exp_ccy}, reference data says {got_ccy}",
                    id=sid,
                )
            )
        if got_ccy:
            rows = px[(px["id"] == sid) & px["field"].isin(POSITIVE_FIELDS[:3])]
            rows = rows[rows["currency"].notna()].sort_values("value_date", kind="stable")
            series_ccy = set(rows["currency"])
            latest = set(rows.groupby("field")["currency"].last())
            if latest - {got_ccy}:
                out.append(
                    Issue(
                        "currency_mismatch",
                        Severity.CRITICAL,
                        f"latest price currency {sorted(latest)} differs from reference {got_ccy}",
                        id=sid,
                    )
                )
            elif series_ccy - {got_ccy}:
                # Early history quoted in another currency (seen for SXR8/SXRV/SXR1 GY): kept
                # as returned with its own currency; the ledger only uses current-currency closes.
                old = rows[rows["currency"] != got_ccy]["value_date"]
                out.append(
                    Issue(
                        "currency_history",
                        Severity.WARNING,
                        f"{len(old)} price rows up to {pd.Timestamp(old.max()).date()} are in "
                        f"{sorted(series_ccy - {got_ccy})}, later rows in {got_ccy}",
                        id=sid,
                    )
                )
    return out


def _severity(s: dict[str, Any]) -> Severity:
    """Securities marked ``required: false`` only warn."""
    return Severity.WARNING if s.get("required") is False else Severity.CRITICAL


def _missing_series(spec: dict[str, Any], px: pd.DataFrame) -> list[Issue]:
    have = set(px.loc[px["field"] == "px_last", "id"])
    return [
        Issue("no_data", _severity(s), "no px_last observations", id=sid)
        for sid, s in spec.items()
        if sid not in have
    ]


def _planned_starts(bundle: Bundle) -> dict[str, str]:
    """Spec start per id, or a cash-splice segment's own start where one is configured."""
    sp = bundle.manifest["spec"]
    starts = {s["id"]: sp["start"] for s in sp["securities"]}
    cash = sp.get("cash_rate") or {}
    for seg in cash.get("base", []):
        if seg.get("from"):
            starts[seg["id"]] = max(seg["from"], sp["start"])
    return starts


def _late_start(
    spec: dict[str, Any], px: pd.DataFrame, starts: dict[str, str], th: Thresholds
) -> list[Issue]:
    """A series that begins well after its planned start leaves that window uncovered."""
    out: list[Issue] = []
    first = px[px["field"] == "px_last"].groupby("id")["value_date"].min()
    for sid, d in first.items():
        role = spec.get(str(sid), {}).get("role")
        start = starts.get(str(sid))
        if start is None:
            continue
        if pd.Timestamp(d) > pd.Timestamp(start) + pd.Timedelta(days=th.late_start_days):
            out.append(
                Issue(
                    "series_starts_late",
                    Severity.WARNING,
                    f"{role} series starts {pd.Timestamp(d).date()}, after its planned start "
                    f"{start}: the earlier window has no data (needs a proxy or a later start)",
                    id=str(sid),
                    value_date=str(pd.Timestamp(d).date()),
                )
            )
    return out


def _event_dates(canon: Canonical) -> dict[str, list[pd.Timestamp]]:
    ev: dict[str, list[pd.Timestamp]] = {}
    for df, col in ((canon.dividends, "ex_date"), (canon.splits, "effective_date")):
        for r in df[["id", col]].dropna().itertuples(index=False):
            ev.setdefault(str(r[0]), []).append(pd.Timestamp(r[1]))
    return ev


def _gaps(sid: str, s: pd.Series, th: Thresholds) -> list[Issue]:
    idx = s.index
    if len(idx) < 2:
        return []
    bdays = np.busday_count(
        idx[:-1].values.astype("datetime64[D]"), idx[1:].values.astype("datetime64[D]")
    )
    long = np.flatnonzero(bdays > th.max_gap_business_days)
    if not len(long):
        return []
    ex = ", ".join(f"{idx[i].date()}→{idx[i + 1].date()}" for i in long[: th.max_examples])
    return [
        Issue(
            "missing_observations",
            Severity.WARNING,
            f"{len(long)} gaps over {th.max_gap_business_days} business days, e.g. {ex}",
            id=sid,
            value_date=str(idx[long[0]].date()),
            count=len(long),
        )
    ]


def _stale(sid: str, s: pd.Series, th: Thresholds) -> list[Issue]:
    same = s.diff().eq(0)
    run_id = (~same).cumsum()
    runs = same.groupby(run_id).sum()
    long = runs[runs >= th.stale_run_days - 1]
    if long.empty:
        return []
    starts = [s.index[run_id.eq(k)][0].date() for k in long.index[: th.max_examples]]
    return [
        Issue(
            "stale_price",
            Severity.WARNING,
            f"{len(long)} runs of {th.stale_run_days}+ identical closes, starting {starts}",
            id=sid,
            value_date=str(starts[0]),
            count=len(long),
        )
    ]


def _log_returns(g: pd.DataFrame) -> pd.Series:
    s = g.set_index(pd.to_datetime(g["value_date"]))["value"].sort_index()
    s = s[s > 0]
    return np.log(s).diff().dropna()


def _market_wide(d: pd.Timestamp, r: float, peers: dict[str, pd.Series], th: Thresholds) -> bool:
    """A peer (another ETF listing or index) moved the same way by at least half as much."""
    w = pd.Timedelta(days=th.peer_window_days)
    for p in peers.values():
        near = p[(p.index >= d - w) & (p.index <= d + w)]
        if ((np.sign(near) == np.sign(r)) & (near.abs() >= th.peer_min_ratio * abs(r))).any():
            return True
    return False


def _jumps(
    sid: str,
    s: pd.Series,
    events: list[pd.Timestamp],
    peers: dict[str, pd.Series],
    th: Thresholds,
) -> list[Issue]:
    s = s[s > 0]  # non-positive prices are already a critical issue
    r = np.log(s).diff().dropna()
    if len(r) < 20:
        return []
    mad = float(np.median(np.abs(r - np.median(r)))) * 1.4826
    if mad == 0:
        return []
    big = r[np.abs(r) > th.jump_robust_sigmas * mad]
    w = pd.Timedelta(days=th.corporate_action_window_days)
    unexplained = [
        d
        for d in big.index
        if not any(abs(d - e) <= w for e in events) and not _market_wide(d, big[d], peers, th)
    ]
    if not unexplained:
        return []
    ex = [f"{d.date()} ({big[d]:+.1%})" for d in unexplained[: th.max_examples]]
    return [
        Issue(
            "jump_without_corporate_action",
            Severity.WARNING,
            f"{len(unexplained)} daily moves above {th.jump_robust_sigmas} robust sigmas with no "
            f"dividend or split within {th.corporate_action_window_days} days and no matching "
            f"move in another ETF or index: {ex}",
            id=sid,
            value_date=str(unexplained[0].date()),
            count=len(unexplained),
        )
    ]


def _bid_ask(px: pd.DataFrame, th: Thresholds) -> list[Issue]:
    b = px[px["field"] == "px_bid"].set_index(["id", "value_date"])["value"]
    a = px[px["field"] == "px_ask"].set_index(["id", "value_date"])["value"]
    j = pd.concat({"bid": b, "ask": a}, axis=1).dropna()
    crossed = j[j["bid"] > j["ask"]]
    out: list[Issue] = []
    for sid, g in crossed.groupby(level="id"):
        out.append(
            Issue(
                "bid_above_ask",
                Severity.WARNING,
                f"{len(g)} days with bid above ask",
                id=str(sid),
                value_date=str(g.index[0][1]),
                count=len(g),
            )
        )
    return out


def _tr_vs_pr(px: pd.DataFrame, divs: pd.DataFrame, th: Thresholds) -> list[Issue]:
    """Implied distributions (TR vs price return) must match recorded dividends."""
    out: list[Issue] = []
    tr = px[px["field"] == "tot_return_index_gross_dvds"]
    for sid, g in tr.groupby("id"):
        p = px[(px["id"] == sid) & (px["field"] == "px_last")]
        j = (
            pd.concat(
                {
                    "tr": g.set_index(pd.to_datetime(g["value_date"]))["value"],
                    "px": p.set_index(pd.to_datetime(p["value_date"]))["value"],
                },
                axis=1,
            )
            .dropna()
            .sort_index()
        )
        if len(j) < 2:
            continue
        implied = (j["tr"] / j["tr"].shift()) / (j["px"] / j["px"].shift()) - 1
        ex = pd.to_datetime(pd.Series(divs.loc[divs["id"] == sid, "ex_date"]).dropna())
        w = pd.Timedelta(days=th.corporate_action_window_days)
        flagged = [
            d
            for d, v in implied.dropna().items()
            if abs(v) > th.tr_unexplained_distribution and not any(abs(d - e) <= w for e in ex)
        ]
        if flagged:
            exs = [f"{d.date()} ({implied[d]:+.2%})" for d in flagged[: th.max_examples]]
            out.append(
                Issue(
                    "tr_vs_price_unexplained",
                    Severity.WARNING,
                    f"{len(flagged)} days where total return and price return differ by more "
                    f"than {th.tr_unexplained_distribution:.2%} with no dividend recorded: {exs}",
                    id=str(sid),
                    value_date=str(flagged[0].date()),
                    count=len(flagged),
                )
            )
    return out
