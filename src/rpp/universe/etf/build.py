"""Step 5.4a: from ingested data to UCITS candidate metrics, scores and holdings overlap.

Everything is read point-in-time: the caller passes canonical tables already filtered with
:func:`rpp.data.pit.as_of` for the decision date, so no metric uses data published later.

Conventions (each is an assumption written down, not a guess hidden in code):

* Levels are converted to EUR with ``EURUSD Curncy`` (USD per EUR) on the same date, carrying the
  last known fixing over a missing day. Other currencies (e.g. JPY AUM) are not converted: the
  value is left missing and the report says so.
* Tracking difference compares the fund's ``tot_return_index_gross_dvds`` with its block index's
  ``px_last``, both in EUR, over the last three years (annualised). It is not computed when the
  index is a rate (money market), or when the block is currency-hedged but the index is not.
* ``accumulating`` = no dividend in the dividends table for the last three years.
* ``spread_bps`` = median of (ask - bid) / mid over the last 252 days with both quotes.
* ``ucits`` = Bloomberg ``fund_euro_direct_ucits`` is "Yes". ``kid`` is ASSUMED true for every
  candidate: all are EU-listed products sold to retail investors, which need a PRIIPs KID (no
  Bloomberg field for it was checked); PK to confirm per fund.
* ``withholding_drag`` is not modelled yet (left missing, so it ranks no fund above another).

Block history (:func:`block_history`), the longest EUR total-return series for a block:

* Layers: the chosen UCITS fund's ``tot_return_index_gross_dvds`` in EUR, then the US ETF's, then
  the index's ``px_last`` in EUR. A fund whose quote currency changed (SXR8 was quoted in USD in
  2010) is used only from its latest currency: earlier rows are dropped, the lower layer covers
  them. A money-market block whose index is a rate uses the EUR cash index instead (EONIA to
  2019-09-30, EUR STR after, ACT/360, decision D5-02).
* A hedged block whose index is not hedged uses the index in its own currency: an ASSUMPTION
  that leaves out the hedge carry (the interest-rate difference), which the tracking adjustment
  then estimates from the first years of the UCITS fund.
* Each proxy layer gets a tracking adjustment that makes it match the UCITS fund over the first
  three years both exist (:func:`estimate_tracking`); none when they share under six months.
* A fund layer is used only from when it trades regularly: from the end of its last gap of more
  than ``MAX_GAP_DAYS`` calendar days (early UCITS listings often went weeks without a price,
  which would turn into one coarse multi-week return). The lower layer covers the time before.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from rpp.data.pit.cash import compound_act360
from rpp.data.pit.cash import splice as cash_splice
from rpp.universe.etf.overlap import overlap_matrix
from rpp.universe.etf.registry import Block
from rpp.universe.etf.scoring import Scorer, tracking_difference
from rpp.universe.etf.spec import CASH_RATE
from rpp.universe.proxies.splice import Adjustment, estimate_tracking, joins, splice

FX_ID = "EURUSD Curncy"
TD_YEARS = 3.0
SPREAD_DAYS = 252
# Holding lines that are securities (not cash, FX forwards, futures or other funds' share lines).
SECURITY_SUFFIXES = (" Equity", " Corp", " Govt")
RATE_INDICES = ("ESTRON Index", "EONIA Index")
TR_FIELD = "tot_return_index_gross_dvds"
MAX_GAP_DAYS = 10  # longest regular closure is ~5 calendar days (Easter, Christmas)


@dataclass
class UniverseData:
    """Canonical tables (one vintage per key) as of the decision date."""

    prices: pd.DataFrame
    reference: pd.DataFrame
    dividends: pd.DataFrame
    holdings: pd.DataFrame

    def __post_init__(self) -> None:
        px = self.prices.copy()
        px["value_date"] = pd.to_datetime(px["value_date"])
        self._px = {k: g for k, g in px.groupby(["id", "field"])}
        ref = self.reference
        self._ref = {(r.id, r.field): r.value for r in ref.itertuples()} if len(ref) else {}

    def ref(self, sid: str, fld: str) -> str | None:
        v = self._ref.get((sid, fld))
        return None if v is None else str(v)

    def series(self, sid: str, fld: str) -> pd.Series:
        g = self._px.get((sid, fld))
        if g is None:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="value_date"))
        s = g.set_index("value_date")["value"].astype(float).sort_index()
        return s[~s.index.duplicated(keep="last")]

    def currency(self, sid: str, fld: str) -> str | None:
        """Latest per-row price currency, else the reference currency."""
        g = self._px.get((sid, fld))
        if g is not None and "currency" in g:
            c = g.sort_values("value_date")["currency"].dropna()
            if len(c):
                return str(c.iloc[-1])
        return self.ref(sid, "crncy")

    def fund_tr_eur(self, sid: str) -> tuple[pd.Series, str]:
        """A fund's TR index in EUR from its latest quote currency on (see the module notes)."""
        tr = self.series(sid, TR_FIELD)
        g = self._px.get((sid, "px_last"))
        note = ""
        ccy = self.currency(sid, "px_last")
        if g is not None and "currency" in g and not tr.empty:
            c = g.set_index("value_date")["currency"].dropna().sort_index()
            older = c[c != ccy]
            if len(older):
                cut = older.index.max()
                tr = tr[tr.index > cut]
                note = f"{sid}: rows to {cut.date()} quoted in {older.iloc[-1]} dropped"
        eur = self.in_eur(tr, ccy)
        if eur is None:
            return pd.Series(dtype=float), f"{sid}: currency {ccy} not convertible"
        return eur, note

    def cash_index(self, cash_rate: dict[str, Any] | None = None) -> pd.Series:
        """EUR cash growth index from the configured rate splice (decision D5-02)."""
        fix = cash_splice(self.prices, cash_rate or CASH_RATE).dropna(subset=["rate"])
        return compound_act360(fix) if len(fix) else pd.Series(dtype=float)

    def in_eur(self, s: pd.Series, ccy: str | None) -> pd.Series | None:
        if s.empty or ccy == "EUR":
            return s
        if ccy == "USD":
            fx = self.series(FX_ID, "px_last")
            f = fx.reindex(fx.index.union(s.index)).ffill().reindex(s.index)
            return (s / f).dropna()
        return None  # not convertible with the FX data downloaded


def candidate_metrics(blocks: list[Block], data: UniverseData, as_of: pd.Timestamp) -> pd.DataFrame:
    """One row per UCITS candidate with the score inputs, hard-filter inputs and notes."""
    rows = []
    for b in blocks:
        idx_eur = None
        idx_note = ""
        if b.index:
            if b.index.id in RATE_INDICES:
                idx_note = "index is a rate: no tracking difference"
            elif b.hedged_to:
                idx_note = "hedged block, unhedged index: no tracking difference"
            else:
                ix = data.series(b.index.id, "px_last")
                ccy = b.index.currency or data.currency(b.index.id, "px_last")
                idx_eur = data.in_eur(ix[ix.index <= as_of], ccy)
                if idx_eur is None:
                    idx_note = f"index currency {ccy} not convertible"
        for c in b.ucits:
            sid = c.listing or ""
            notes = [idx_note] if idx_note else []
            px = data.series(sid, "px_last")
            px = px[px.index <= as_of]
            first = px.index.min() if len(px) else pd.NaT
            hist = (as_of - first).days / 365.25 if pd.notna(first) else 0.0
            ter = _num(data.ref(sid, "fund_expense_ratio"))
            aum = data.series(sid, "fund_total_assets")
            aum = aum[aum.index <= as_of]
            aum_eur = np.nan
            if len(aum):
                conv = data.in_eur(aum.tail(1), data.currency(sid, "fund_total_assets"))
                if conv is None or conv.empty:
                    notes.append(f"AUM in {data.currency(sid, 'fund_total_assets')} not converted")
                else:
                    aum_eur = float(conv.iloc[-1])
            td = np.nan
            if idx_eur is not None and not idx_eur.empty:
                tr = data.series(sid, "tot_return_index_gross_dvds")
                tr_eur = data.in_eur(tr[tr.index <= as_of], data.currency(sid, "px_last"))
                if tr_eur is not None:
                    td = tracking_difference(tr_eur, idx_eur, TD_YEARS)
                if np.isnan(td):
                    notes.append(f"under {TD_YEARS:g}y of common fund/index history")
            rows.append(
                {
                    "block": b.id,
                    "isin": c.isin,
                    "listing": sid,
                    "label": c.label,
                    "satellite": b.optional,
                    "waive_ucits": b.group == "real_assets" and b.id == "RA_GOLD",
                    "ucits": data.ref(sid, "fund_euro_direct_ucits") == "Yes",
                    "kid": True,  # ASSUMPTION, see the module docstring
                    "ter": ter / 100 if ter is not None else np.nan,
                    "aum_eur": aum_eur,
                    "history_years": round(hist, 2),
                    "tracking_difference_3y": td,
                    "spread_bps": _spread_bps(data, sid, as_of),
                    "withholding_drag": np.nan,
                    "accumulating": float(_accumulating(data, sid, as_of)),
                    "notes": "; ".join(notes),
                }
            )
    return pd.DataFrame(rows)


@dataclass
class BlockHistory:
    """A block's spliced EUR total-return history and how it was built."""

    block: str
    listing: str | None
    series: pd.DataFrame  # date -> ret, layer, level (see rpp.universe.proxies.splice)
    adjustments: dict[str, float]  # layer -> annual drag applied
    joins: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    # layer -> (weekly correlation, annualised tracking error) of the adjusted proxy against the
    # UCITS fund over the fit window: a wrong proxy or a currency error shows up here.
    fit: dict[str, tuple[float, float]] = field(default_factory=dict)


def block_history(
    block: Block,
    data: UniverseData,
    as_of: pd.Timestamp,
    listing: str | None = None,
    cash_rate: dict[str, Any] | None = None,
) -> BlockHistory:
    """Index -> US ETF -> UCITS EUR total-return history of one block, up to ``as_of``.

    ``listing`` picks the UCITS fund (default: the block's first candidate)."""
    notes: list[str] = []
    if listing is None and block.ucits:
        listing = block.ucits[0].listing
    levels: dict[str, pd.Series] = {}
    if listing:
        s, n = data.fund_tr_eur(listing)
        notes += [n] if n else []
        if len(s):
            levels["ucits"] = s
    if block.us_etf:
        s, n = data.fund_tr_eur(block.us_etf.id)
        notes += [n] if n else []
        if len(s):
            levels["us_etf"] = s
    if block.index:
        if block.index.id in RATE_INDICES:
            s = data.cash_index(cash_rate)
            notes.append("index layer = EUR cash index (EONIA to 2019-09-30, then EUR STR)")
        else:
            ix = data.series(block.index.id, "px_last")
            ccy = block.index.currency or data.currency(block.index.id, "px_last")
            if block.hedged_to:
                notes.append(f"hedged block: index used in {ccy}, hedge carry not modelled")
                conv: pd.Series | None = ix
            else:
                conv = data.in_eur(ix, ccy)
            if conv is None:
                notes.append(f"index currency {ccy} not convertible: index layer left out")
                s = pd.Series(dtype=float)
            else:
                s = conv
        if len(s):
            levels["index"] = s
    levels = {k: v[v.index <= as_of] for k, v in levels.items()}
    for name in ("ucits", "us_etf"):
        if name in levels:
            levels[name], cut = regular_from(levels[name])
            if cut is not None:
                notes.append(f"{name}: used from {cut.date()}, after its last price gap")
    levels = {k: v for k, v in levels.items() if len(v.dropna())}
    if not levels:
        raise ValueError(f"{block.id}: no data for any layer")
    adj: dict[str, Adjustment] = {}
    applied: dict[str, float] = {}
    fit: dict[str, tuple[float, float]] = {}
    for name in ("us_etf", "index"):
        if name in levels and "ucits" in levels:
            t = estimate_tracking(levels[name], levels["ucits"])
            if np.isnan(t):
                notes.append(f"{name}: under 6 months shared with the UCITS fund, no adjustment")
                t = 0.0
            adj[name] = Adjustment(tracking=t)
            applied[name] = t
            fit[name] = proxy_fit(levels[name], levels["ucits"])
    out = splice(levels, adj)
    return BlockHistory(block.id, listing, out, applied, joins(out), notes, fit)


def proxy_fit(proxy: pd.Series, target: pd.Series, years: float = 3.0) -> tuple[float, float]:
    """Weekly (Friday) return correlation and annualised tracking error of ``proxy`` against
    ``target`` over the first ``years`` both exist (the window the adjustment is fitted on).
    Weekly, because a US ETF and a Xetra fund close hours apart. The adjustment is a constant
    drag, so it changes neither number."""
    both = pd.concat([proxy, target], axis=1, join="inner").dropna()
    if len(both) < 2:
        return float("nan"), float("nan")
    both = both[both.index <= both.index.min() + pd.DateOffset(days=round(365.25 * years))]
    wk = both.resample("W-FRI").last().dropna().pct_change().dropna()
    if len(wk) < 26:
        return float("nan"), float("nan")
    flat = (wk.std() == 0).any()  # a constant series has no correlation
    corr = float("nan") if flat else float(wk.iloc[:, 0].corr(wk.iloc[:, 1]))
    te = float((wk.iloc[:, 0] - wk.iloc[:, 1]).std() * np.sqrt(52))
    return corr, te


def regular_from(
    s: pd.Series, max_gap_days: int = MAX_GAP_DAYS
) -> tuple[pd.Series, pd.Timestamp | None]:
    """``s`` from the end of its last gap of more than ``max_gap_days`` calendar days."""
    s = s.dropna()
    gaps = s.index.to_series().diff().dt.days
    late = gaps[gaps > max_gap_days]
    if late.empty:
        return s, None
    cut = pd.Timestamp(late.index[-1])
    return s[s.index >= cut], cut


def score_candidates(
    blocks: list[Block], data: UniverseData, as_of: pd.Timestamp, scorer: Scorer | None = None
) -> pd.DataFrame:
    return (scorer or Scorer()).score(candidate_metrics(blocks, data, as_of))


def holdings_overlap(
    data: UniverseData, funds: list[str], as_of: pd.Timestamp
) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """Overlap by weight between ``funds`` on the latest snapshot date (<= ``as_of``) that has
    usable weights for at least two of them. Snapshots whose weights sum to ~0 are skipped."""
    h = data.holdings
    if h.empty:
        return pd.DataFrame(), None
    h = h.assign(as_of_date=pd.to_datetime(h["as_of_date"]))
    h = h[h["fund"].isin(funds) & (h["as_of_date"] <= as_of)]
    h = h[h["security"].str.endswith(SECURITY_SUFFIXES)]
    good = h.groupby(["fund", "as_of_date"])["weight"].sum()
    good = good[good > 0.5].reset_index()
    for d in sorted(good["as_of_date"].unique(), reverse=True):
        have = set(good.loc[good["as_of_date"] == d, "fund"])
        if len(have) >= 2:
            snap = h[(h["as_of_date"] == d) & h["fund"].isin(have)]
            return overlap_matrix(snap[["fund", "security", "weight"]]), pd.Timestamp(d)
    return pd.DataFrame(), None


def _num(v: str | None) -> float | None:
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


def _spread_bps(data: UniverseData, sid: str, as_of: pd.Timestamp) -> float:
    bid, ask = data.series(sid, "px_bid"), data.series(sid, "px_ask")
    if bid.empty or ask.empty:
        return float("nan")
    both = pd.concat([bid, ask], axis=1, join="inner", keys=["b", "a"]).dropna()
    both = both[(both.index <= as_of) & (both["b"] > 0) & (both["a"] >= both["b"])]
    both = both.tail(SPREAD_DAYS)
    if both.empty:
        return float("nan")
    mid = (both["a"] + both["b"]) / 2
    return float(((both["a"] - both["b"]) / mid).median() * 1e4)


def _accumulating(data: UniverseData, sid: str, as_of: pd.Timestamp) -> bool:
    d = data.dividends
    if d.empty:
        return True
    ex = pd.to_datetime(d.loc[d["id"] == sid, "ex_date"])
    return not ((ex <= as_of) & (ex > as_of - pd.DateOffset(years=3))).any()
