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
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rpp.universe.etf.overlap import overlap_matrix
from rpp.universe.etf.registry import Block
from rpp.universe.etf.scoring import Scorer, tracking_difference

FX_ID = "EURUSD Curncy"
TD_YEARS = 3.0
SPREAD_DAYS = 252
# Holding lines that are securities (not cash, FX forwards, futures or other funds' share lines).
SECURITY_SUFFIXES = (" Equity", " Corp", " Govt")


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
            return pd.Series(dtype=float)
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
            role_rate = b.index.id in ("ESTRON Index", "EONIA Index")
            if role_rate:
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
