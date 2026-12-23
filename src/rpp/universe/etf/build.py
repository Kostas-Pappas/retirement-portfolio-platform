"""Step 5.4a: from ingested data to UCITS candidate metrics, scores and holdings overlap.

Everything is read point-in-time: the caller passes canonical tables already filtered with
:func:`rpp.data.pit.as_of` for the decision date, so no metric uses data published later.

Conventions (each is an assumption written down, not a guess hidden in code):

* Levels are converted to EUR with ``EURUSD Curncy`` (USD per EUR) on the same date, carrying the
  last known fixing over a missing day. Other currencies (e.g. JPY AUM) are not converted: the
  value is left missing and the report says so.
* Tracking difference compares the fund's NAV total return (else its
  ``tot_return_index_gross_dvds``) with the index it tracks: its own benchmark when the block file
  names one, else the block index; both in EUR, over the last three years (annualised). It is
  not computed against a rate index (money market), or for a currency-hedged block with an
  unhedged index.
* ``accumulating`` = no dividend in the dividends table for the last three years.
* ``spread_bps`` = median of (ask - bid) / mid over the last 252 days with both quotes.
* ``ucits`` = Bloomberg ``fund_euro_direct_ucits`` is "Yes". ``kid`` is ASSUMED true for every
  candidate: all are EU-listed products sold to retail investors, which need a PRIIPs KID (no
  Bloomberg field for it was checked); PK to confirm per fund.
* ``withholding_drag`` is estimated from holdings and the tax config
  (:mod:`rpp.universe.etf.withholding`); without a tax config it is missing for every fund.

Block history (:func:`block_history`), the longest EUR total-return series for a block:

* Layers: the chosen UCITS fund's ``tot_return_index_gross_dvds`` in EUR, then the US ETF's, then
  the index's ``px_last`` in EUR. A fund whose quote currency changed (SXR8 was quoted in USD in
  2010) is used only from its latest currency: earlier rows are dropped, the lower layer covers
  them. A money-market block whose index is a rate uses the EUR cash index instead (EONIA to
  2019-09-30, EUR STR after, ACT/360, decision D5-02).
* An EUR-hedged block with a USD index gets a SYNTHETIC hedge (decision D5-10, architecture
  §4.1): the USD index return plus the EUR minus the US overnight rate, both ACT/360. ASSUMPTIONS:
  the hedge is rolled daily at overnight rates, so the cross-currency basis, the forward term
  premium and the currency effect on returns between rolls are left out; what is lasting in them
  goes into the tracking adjustment.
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
from rpp.tax.model import TaxConfig
from rpp.universe.etf.overlap import overlap_matrix
from rpp.universe.etf.registry import Block, Layer
from rpp.universe.etf.scoring import Scorer, tracking_difference
from rpp.universe.etf.spec import CASH_RATE, USD_RATE_ID
from rpp.universe.etf.withholding import dividend_yields, withholding_drag
from rpp.universe.proxies.splice import Adjustment, estimate_tracking, joins, splice

FX_ID = "EURUSD Curncy"
TD_YEARS = 3.0
SPREAD_DAYS = 252
# Holding lines that are securities (not cash, FX forwards, futures or other funds' share lines).
SECURITY_SUFFIXES = (" Equity", " Corp", " Govt")
RATE_INDICES = ("ESTRON Index", "EONIA Index")
TR_FIELD = "tot_return_index_gross_dvds"
NAV_FIELD = "fund_net_asset_val"
SPIKE_MULTIPLE = 8.0  # a return this many times the usual move, undone the next period
SPIKE_WINDOW = 60
SPIKE_FLOOR = 0.01  # moves under 1% are never flagged (money-market noise)
MIN_WEEKS = 50  # matched weekly returns in the trailing 52 weeks for closes to qualify
# Weekly tracking-error budgets by proxy type (PK decision D5-06, 2026-12-22, from the NAV
# bundle bd1d93f1). An index is priced at the same close as the fund's NAV, so its budget is
# tight; a US ETF (and a fund's own exchange closes) close hours apart from the NAV, so time
# zones alone give 4.7-8.2% (Eurozone, Japan, Pacific, EM, gold) and the budget is wide. A wrong
# US ETF is then caught by the correlation and drag-stability warnings.
INDEX_TE_BUDGET = {"equity": 0.025, "fixed_income": 0.01, "real_assets": 0.025}
ASYNC_TE_BUDGET = 0.10  # us_etf and ucits_close


def te_budget(group: str, layer: str, async_index: bool = False) -> float:
    """Weekly tracking-error budget for a proxy ``layer`` of a block in ``group``."""
    if layer == "index" and not async_index:
        return INDEX_TE_BUDGET.get(group, INDEX_TE_BUDGET["equity"])
    return ASYNC_TE_BUDGET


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

    def fund_nav_tr_eur(self, sid: str) -> tuple[pd.Series, str]:
        """A fund's NAV total return in EUR (decision D5-05): NAV per share with each dividend
        reinvested at the NAV of the day before its ex-date (the first NAV day on or after it).
        Rows in an older NAV currency are dropped. A dividend in the other of EUR/USD is
        converted at the last EURUSD fixing on or before the ex-date; any other currency is not
        reinvested and is named in the note."""
        nav = self.series(sid, NAV_FIELD)
        if nav.empty:
            return nav, ""
        notes = []
        ccy = self.currency(sid, NAV_FIELD)
        g = self._px.get((sid, NAV_FIELD))
        if g is not None and "currency" in g:
            c = g.set_index("value_date")["currency"].dropna().sort_index()
            older = c[c != ccy]
            if len(older):
                cut = older.index.max()
                nav = nav[nav.index > cut]
                notes.append(f"{sid}: NAV to {cut.date()} in {older.iloc[-1]} dropped")
        ret = nav.pct_change()
        d = self.dividends
        if len(d) and len(nav) > 1:
            mine = d[(d["id"] == sid) & d["amount"].notna()]
            for r in mine.itertuples():
                ex = pd.Timestamp(r.ex_date)
                if not (nav.index[0] < ex <= nav.index[-1]):
                    continue
                k = int(nav.index.searchsorted(ex))
                amount = float(r.amount)
                dccy = getattr(r, "currency", None)
                if dccy not in (None, "", ccy):
                    # e.g. IQQ6: EUR NAV, USD distributions. EURUSD = USD per EUR, at the last
                    # fixing on or before the ex-date.
                    fx = self.series(FX_ID, "px_last")
                    fx = fx[fx.index <= ex]
                    if {dccy, ccy} != {"EUR", "USD"} or fx.empty:
                        notes.append(f"{sid}: dividend {ex.date()} in {dccy} not reinvested")
                        continue
                    rate = float(fx.iloc[-1])
                    amount = amount / rate if dccy == "USD" else amount * rate
                ret.iloc[k] += amount / float(nav.iloc[k - 1])
        tr = (1.0 + ret.fillna(0.0)).cumprod() * float(nav.iloc[0])
        eur = self.in_eur(tr, ccy)
        if eur is None:
            return pd.Series(dtype=float), f"{sid}: NAV currency {ccy} not convertible"
        return eur, "; ".join(notes)

    def cash_index(self, cash_rate: dict[str, Any] | None = None) -> pd.Series:
        """EUR cash growth index from the configured rate splice (decision D5-02)."""
        fix = cash_splice(self.prices, cash_rate or CASH_RATE).dropna(subset=["rate"])
        return compound_act360(fix) if len(fix) else pd.Series(dtype=float)

    def usd_hedge_carry(self, cash_rate: dict[str, Any] | None = None) -> pd.Series:
        """Growth index of a daily-rolled USD->EUR hedge: EUR cash over USD cash (synthetic, D5-10).
        Empty without the US rate."""
        usd = {"day_count": "ACT/360", "base": [{"id": USD_RATE_ID}]}
        us, eur = self.cash_index(usd), self.cash_index(cash_rate)
        if us.empty or eur.empty:
            return pd.Series(dtype=float)
        days = us.index.union(eur.index)
        return (eur.reindex(days).ffill() / us.reindex(days).ffill()).dropna()

    def in_eur(self, s: pd.Series, ccy: str | None) -> pd.Series | None:
        if s.empty or ccy == "EUR":
            return s
        if ccy == "USD":
            fx = self.series(FX_ID, "px_last")
            f = fx.reindex(fx.index.union(s.index)).ffill().reindex(s.index)
            return (s / f).dropna()
        return None  # not convertible with the FX data downloaded


def candidate_metrics(
    blocks: list[Block], data: UniverseData, as_of: pd.Timestamp, tax: TaxConfig | None = None
) -> pd.DataFrame:
    """One row per UCITS candidate with the score inputs, hard-filter inputs and notes."""
    rows = []
    yields = dividend_yields(data, as_of) if tax is not None else {}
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
            ref_eur = idx_eur
            if c.benchmark:  # a fund is measured against the index it tracks (D5-05)
                own = data.series(c.benchmark, "px_last")
                conv_own = data.in_eur(
                    own[own.index <= as_of], data.currency(c.benchmark, "px_last") or "EUR"
                )
                if conv_own is not None and len(conv_own):
                    ref_eur = conv_own
                    notes.append(f"TD vs own benchmark {c.benchmark}")
            if ref_eur is not None and not ref_eur.empty:
                fund_tr, _ = data.fund_nav_tr_eur(sid)  # NAV first (D5-05), else closes
                if fund_tr.empty:
                    tr = data.series(sid, "tot_return_index_gross_dvds")
                    fund_tr = data.in_eur(tr[tr.index <= as_of], data.currency(sid, "px_last"))
                if fund_tr is not None and len(fund_tr):
                    td = tracking_difference(fund_tr[fund_tr.index <= as_of], ref_eur, TD_YEARS)
                if np.isnan(td):
                    notes.append(f"under {TD_YEARS:g}y of common fund/index history")
            drag = np.nan
            if tax is not None:
                drag, drag_note = withholding_drag(b, sid, data, as_of, tax, yields)
                notes += [drag_note] if drag_note else []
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
                    "withholding_drag": drag,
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
    # layer -> drag on consecutive 3-year windows and the latest 3 years (stability check)
    drag_windows: dict[str, list[tuple[pd.Timestamp, float]]] = field(default_factory=dict)
    # fund benchmark vs block index (weekly corr, TE) when the history uses the fund's own index
    basis: tuple[float, float] | None = None
    # active-return flags (date -> active return) on the fund's own layers used, not cleared
    flags: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    # layer -> weekly beta and cumulative active return in each stress window both cover
    exposure: dict[str, dict[str, float]] = field(default_factory=dict)
    # days on which the index in use repeats its last level (month-end levels copied to each day)
    repeated: pd.DatetimeIndex = field(default_factory=lambda: pd.DatetimeIndex([]))


def block_history(
    block: Block,
    data: UniverseData,
    as_of: pd.Timestamp,
    listing: str | None = None,
    cash_rate: dict[str, Any] | None = None,
) -> BlockHistory:
    """Index -> US ETF -> UCITS EUR total-return history of one block, up to ``as_of``
    (decision D5-05: NAV first).

    ``listing`` picks the UCITS fund (default: the block's first candidate). Layers:

    * ``ucits``: the fund's NAV total return (dividends reinvested on the ex-date), from the end
      of its last NAV gap of more than ``MAX_GAP_DAYS`` and from the day it qualifies against
      the next proxy (:func:`qualify_from`, budget of that proxy's type);
    * ``ucits_close``: the fund's exchange-close total return, only before its NAV is used and
      only from the day its closes qualify (:func:`qualify_from`, ``ASYNC_TE_BUDGET``);
    * ``us_etf``: the US ETF's exchange-close total return;
    * ``index``: the fund's own benchmark when the block file names one and it has data (DBXN:
      iBoxx QW1A), else the block index; the basis between the two is reported.

    Proxy drags are fitted on the first three years the proxy shares with the fund's own series
    (NAV, else qualified closes) and checked on the later windows (:func:`drag_windows`).
    """
    notes: list[str] = []
    cand = next((c for c in block.ucits if c.listing == listing), None)
    if listing is None and block.ucits:
        cand = block.ucits[0]
        listing = cand.listing
    levels: dict[str, pd.Series] = {}
    index_s, index_id = _index_layer(block, cand, data, cash_rate, notes)
    if len(index_s):
        levels["index"] = index_s
    if block.us_etf:
        s, n = data.fund_tr_eur(block.us_etf.id)
        notes += [n] if n else []
        if len(s):
            levels["us_etf"] = s
    if listing:
        nav, n = data.fund_nav_tr_eur(listing)
        notes += [n] if n else []
        if len(nav):
            levels["ucits"] = nav
        close, n = data.fund_tr_eur(listing)
        notes += [n] if n else []
        if len(close):
            levels["ucits_close"] = close
    levels = {k: v[v.index <= as_of].dropna() for k, v in levels.items()}
    gap_cut: dict[str, pd.Timestamp] = {}
    for name in ("ucits", "ucits_close", "us_etf"):
        if name in levels and len(levels[name]):
            levels[name], cut = regular_from(levels[name])
            if cut is not None:
                gap_cut[name] = cut
                if name == "us_etf":
                    notes.append(f"{name}: used from {cut.date()}, after its last gap")
    cleared = {pd.Timestamp(d) for d in (cand.cleared if cand is not None else ())}
    # The fund's NAV and closes are checked against the index layer where there is one: it is
    # priced at (about) the NAV's close, so a bad print stands out; a US ETF closes hours later,
    # and real crash days then show as reversals of the active return.
    ref_layer = "index" if "index" in levels else "us_etf"
    ref = levels.get(ref_layer)
    flags: list[pd.Series] = []
    # The NAV is validated like the closes (decision D5-05): used only from the day it
    # qualifies against the next proxy, with the proxy type's budget; the proxy covers before.
    if "ucits" in levels and len(levels["ucits"]) > 1:
        nav = levels.pop("ucits")
        if ref is None:
            levels["ucits"] = nav
            notes.append("ucits: no proxy to validate the NAV against: used as it is")
        else:
            q, fl = qualify_from(nav, ref, te_budget(block.group, ref_layer, block.async_index),
                                 cleared)  # fmt: skip
            if q is None:
                notes.append(f"ucits: NAV never qualifies against {ref_layer}: not used")
            else:
                levels["ucits"] = nav[nav.index >= q]
                flags.append(fl[fl.index >= q])
                gap = " (after its last gap)" if "ucits" in gap_cut else ""
                notes.append(f"ucits: NAV from {nav.index[0].date()}{gap}, qualifies from "
                             f"{q.date()} against {ref_layer}")  # fmt: skip
    all_closes = levels.get("ucits_close")
    if "ucits_close" in levels:
        closes = levels.pop("ucits_close")
        nav_start = levels["ucits"].index[0] if len(levels.get("ucits", [])) else None
        if nav_start is not None:
            closes = closes[closes.index <= nav_start]
        if len(closes) > 1 and (nav_start is None or closes.index[0] < nav_start):
            if ref is None:
                notes.append("ucits_close: no proxy to qualify the closes against: not used")
            else:
                # Own exchange closes are asynchronous to any proxy: their budget (D5-06).
                q, fl = qualify_from(closes, ref, ASYNC_TE_BUDGET, cleared)
                if q is None:
                    notes.append("ucits_close: closes never qualify: not used")
                elif nav_start is not None and q >= nav_start:
                    notes.append(f"ucits_close: closes qualify from {q.date()}, not before the "
                                 "NAV: not used")  # fmt: skip
                else:
                    levels["ucits_close"] = closes[closes.index >= q]
                    flags.append(fl[fl.index >= q])
                    gap = " (after its last gap)" if "ucits_close" in gap_cut else ""
                    notes.append(f"ucits_close: closes from {closes.index[0].date()}{gap}, "
                                 f"qualify from {q.date()} (no NAV before)")  # fmt: skip
        elif nav_start is not None:
            notes.append(f"ucits: no closes used before the NAV ({nav_start.date()})")
    levels = {k: v for k, v in levels.items() if len(v) > 1}
    if not levels:
        raise ValueError(f"{block.id}: no data for any layer")
    fund = levels.get("ucits")
    if fund is None:
        fund = levels.get("ucits_close")
    adj: dict[str, Adjustment] = {}
    applied: dict[str, float] = {}
    fit: dict[str, tuple[float, float]] = {}
    windows: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    exposure: dict[str, dict[str, float]] = {}
    if fund is not None:
        for name in ("ucits_close", "us_etf", "index"):
            if name not in levels or levels[name] is fund:
                continue
            # The fund's closes are measured against its NAV over all the days they share, not
            # only up to the NAV start where the close layer ends.
            proxy = all_closes if name == "ucits_close" and all_closes is not None else levels[name]
            t = estimate_tracking(proxy, fund)
            if np.isnan(t):
                notes.append(f"{name}: under 6 months shared with the fund, no adjustment")
                t = 0.0
            adj[name] = Adjustment(tracking=t)
            applied[name] = t
            fit[name] = proxy_fit(proxy, fund)
            windows[name] = drag_windows(proxy, fund)
            exposure[name] = exposure_stats(proxy, fund, t)
    basis = None
    if index_id and block.index and index_id != block.index.id:
        policy, _ = _block_index(block, data, cash_rate, [])
        if len(policy) and "index" in levels:
            # Both in EUR, from the fund benchmark's own first day.
            own_start = data.series(index_id, "px_last").index.min()
            basis = proxy_fit(levels["index"][levels["index"].index >= own_start], policy, 99.0)
            notes.append(
                f"index layer = fund benchmark {index_id}; basis vs block index {block.index.id}: "
                f"weekly corr {basis[0]:.3f}, TE {basis[1]:.2%}/y"
            )
    out = splice(levels, adj)
    fl_all = pd.concat(flags).sort_index() if flags else pd.Series(dtype=float)
    return BlockHistory(
        block.id, listing, out, applied, joins(out), notes, fit, windows, basis, fl_all, exposure,
        _repeated_index_days(block, cand, data),
    )  # fmt: skip


def _repeated_index_days(block: Block, cand: Any, data: UniverseData) -> pd.DatetimeIndex:
    """Days on which the index in use shows the same level as the day before, in its own currency
    (converted to EUR a repeated USD level still moves). The fund's benchmark counts from its
    first day, the block index before it, then ``early_index``."""
    ids = [cand.benchmark if cand is not None else None,
           block.index.id if block.index else None,
           block.early_index.id if block.early_index else None]  # fmt: skip
    out = pd.DatetimeIndex([])
    end: pd.Timestamp | None = None
    for sid in ids:
        s = data.series(sid, "px_last").dropna() if sid else pd.Series(dtype=float)
        if s.empty or sid in RATE_INDICES:
            continue
        flat = s.index[s.diff() == 0]
        out = out.union(flat if end is None else flat[flat < end])
        end = s.index[0] if end is None else min(end, s.index[0])
    return out


def _index_layer(
    block: Block,
    cand: Any,
    data: UniverseData,
    cash_rate: dict[str, Any] | None,
    notes: list[str],
) -> tuple[pd.Series, str | None]:
    if cand is not None and cand.benchmark:
        own = data.series(cand.benchmark, "px_last")
        if len(own):
            conv = data.in_eur(own, data.currency(cand.benchmark, "px_last") or "EUR")
            if conv is not None and len(conv):
                policy, _ = _block_index(block, data, cash_rate, [])
                name = f"block index {block.index.id if block.index else ''}"
                conv = _with_earlier(conv, policy, name, "fund benchmark", notes)
                return conv, cand.benchmark
        notes.append(f"fund benchmark {cand.benchmark} has no data: block index used")
    return _block_index(block, data, cash_rate, notes)


def _with_earlier(
    own: pd.Series, earlier: pd.Series, name: str, what: str, notes: list[str]
) -> pd.Series:
    """``own`` with the returns of the index ``earlier`` before it starts (D5-09: TENGDNU starts
    2006-07-31, the REIT block index in 2005; D5-10: IDCOT7TR 2004-12, LT09TRUU 1994).

    The two are joined on their first shared day, at most ``MAX_GAP_DAYS`` after the first day of
    ``own`` (``earlier`` may have a holiday then), so no day's return is lost or doubled.
    """
    own, earlier = own.dropna(), earlier.dropna()
    if own.empty or earlier.empty or earlier.index[0] >= own.index[0]:
        return own  # nothing earlier to add
    start = own.index[0].date()
    shared = own.index.intersection(earlier.index)
    if shared.empty or (shared[0] - own.index[0]).days > MAX_GAP_DAYS:
        notes.append(f"index layer: {name} has no price within {MAX_GAP_DAYS} days of {start}, "
                     f"when the {what} starts: its earlier history is not used")  # fmt: skip
        return own
    join = shared[0]
    notes.append(f"index layer: {name} before {join.date()}, when the {what} starts")
    before = earlier[earlier.index < join] / earlier[join] * own[join]
    return pd.concat([before, own[own.index >= join]])


def _block_index(
    block: Block,
    data: UniverseData,
    cash_rate: dict[str, Any] | None,
    notes: list[str],
) -> tuple[pd.Series, str | None]:
    """The block index in EUR (hedged for a hedged block), with ``early_index`` before it."""
    if not block.index:
        return pd.Series(dtype=float), None
    if block.index.id in RATE_INDICES:
        notes.append("index layer = EUR cash index (EONIA to 2019-09-30, then EUR STR)")
        return data.cash_index(cash_rate), block.index.id
    carry = pd.Series(dtype=float)
    if block.hedged_to:
        carry = data.usd_hedge_carry(cash_rate)
        notes.append(
            f"SYNTHETIC hedge: {block.index.id} in USD plus EUR minus US overnight rate"
            if len(carry)
            else f"hedged block: index used in USD, hedge carry not modelled (no {USD_RATE_ID})"
        )

    def level(layer: Layer) -> pd.Series | None:
        s = data.series(layer.id, "px_last")
        ccy = layer.currency or data.currency(layer.id, "px_last")
        if not block.hedged_to:
            out = data.in_eur(s, ccy)
            if out is None:
                notes.append(f"index currency {ccy} not convertible: {layer.id} left out")
            return out
        if carry.empty or s.empty:
            return s
        k = carry.reindex(carry.index.union(s.index)).ffill().reindex(s.index)
        return (s * k).dropna()

    main = level(block.index)
    if main is None:
        return pd.Series(dtype=float), None
    if block.early_index:
        early = level(block.early_index)
        if early is not None:
            main = _with_earlier(main, early, block.early_index.id, "block index", notes)
    return main, block.index.id


def _weekly(a: pd.Series, b: pd.Series) -> pd.DataFrame:
    both = pd.concat([a, b], axis=1, join="inner").dropna()
    return both.resample("W-FRI").last().dropna().pct_change().dropna()


def active_flags(s: pd.Series, ref: pd.Series) -> pd.Series:
    """Suspect reversals (:func:`suspect_moves`) in the active return of ``s`` against ``ref``,
    daily on shared days and weekly: a bad print moves the fund but not its proxy, while a real
    crash day moves both and is not flagged. Date -> active return; flags are listed, never
    deleted."""
    both = pd.concat([s, ref], axis=1, join="inner").dropna()
    r = both.pct_change().dropna()
    daily = suspect_moves(r.iloc[:, 0] - r.iloc[:, 1])
    wk = _weekly(s, ref)
    weekly = suspect_moves(wk.iloc[:, 0] - wk.iloc[:, 1]) if len(wk) else wk.iloc[:, 0]
    out = pd.concat([daily, weekly])
    return out[~out.index.duplicated()].sort_index()


def qualify_from(
    s: pd.Series,
    ref: pd.Series,
    te_budget: float,
    cleared: set[pd.Timestamp] | None = None,
    months_in_a_row: int = 3,
) -> tuple[pd.Timestamp | None, pd.Series]:
    """First day the fund's NAV or exchange closes ``s`` may be used (decision D5-05), or None,
    and the active-return flags found (:func:`active_flags`, less the ``cleared`` dates).

    At each month-end, the trailing 52 weeks must hold at least ``MIN_WEEKS`` matched weekly
    returns against ``ref`` (the next proxy layer), no flag, and a weekly tracking error within
    ``te_budget``. ``s`` qualifies from the day after the ``months_in_a_row``-th consecutive
    passing month-end; nothing is back-dated.
    """
    wk = _weekly(s, ref)
    if wk.empty:
        return None, pd.Series(dtype=float)
    flags = active_flags(s, ref)
    flags = flags[~flags.index.isin(list(cleared or ()))]
    run = 0
    for me in pd.date_range(wk.index[0], s.index[-1], freq="ME"):
        w = wk[(wk.index > me - pd.Timedelta(weeks=52)) & (wk.index <= me)]
        bad = any(me - pd.Timedelta(weeks=52) < f <= me for f in flags.index)
        te = float((w.iloc[:, 0] - w.iloc[:, 1]).std() * np.sqrt(52)) if len(w) > 1 else np.inf
        run = run + 1 if (len(w) >= MIN_WEEKS and not bad and te <= te_budget) else 0
        if run >= months_in_a_row:
            later = s.index[s.index > me]
            return (pd.Timestamp(later[0]) if len(later) else None), flags
    return None, flags


STRESS_WINDOWS = {
    "2008-09..2009-03": ("2008-09-01", "2009-03-31"),
    "2011-07..2011-12": ("2011-07-01", "2011-12-31"),
    "2020-02..2020-04": ("2020-02-15", "2020-04-30"),
    "2022-01..2022-10": ("2022-01-01", "2022-10-31"),
}


def exposure_stats(proxy: pd.Series, target: pd.Series, drag: float = 0.0) -> dict[str, float]:
    """Weekly beta of the fund on the proxy over all common history, and the cumulative active
    return (adjusted proxy minus fund) in each stress window both fully cover."""
    out: dict[str, float] = {}
    wk = _weekly(proxy, target)
    if len(wk) >= 26 and wk.iloc[:, 0].var() > 0:
        out["beta"] = float(wk.iloc[:, 0].cov(wk.iloc[:, 1]) / wk.iloc[:, 0].var())
    both = pd.concat([proxy, target], axis=1, join="inner").dropna()
    for name, (lo, hi) in STRESS_WINDOWS.items():
        seg = both[(both.index >= lo) & (both.index <= hi)]
        if len(seg) < 2 or seg.index[0] > pd.Timestamp(lo) + pd.Timedelta(days=7):
            continue
        days = (seg.index[-1] - seg.index[0]).days
        p = seg.iloc[-1, 0] / seg.iloc[0, 0] * (1 - drag) ** (days / 365.25)
        out[f"stress {name}"] = float(p - seg.iloc[-1, 1] / seg.iloc[0, 1])
    return out


def suspect_moves(ret: pd.Series) -> pd.Series:
    """Returns that look like bad prints: at least ``SPIKE_FLOOR`` and ``SPIKE_MULTIPLE`` times
    the usual move, and undone (to within a quarter) by the next return. Flags to investigate,
    never deleted."""
    r = ret.dropna()
    usual = r.abs().rolling(SPIKE_WINDOW, min_periods=20).median().shift(1)
    nxt = r.shift(-1)
    big = (r.abs() > SPIKE_MULTIPLE * usual) & (r.abs() >= SPIKE_FLOOR)
    undone = (np.sign(nxt) == -np.sign(r)) & ((r + nxt).abs() < 0.25 * r.abs())
    return r[big & undone]


def drag_windows(
    proxy: pd.Series, target: pd.Series, years: int = 3
) -> list[tuple[pd.Timestamp, float]]:
    """The proxy's drag against the fund on consecutive, non-overlapping windows of ``years``
    from their first common day, plus the most recent ``years`` (start day, annual drag)."""
    both = pd.concat([proxy, target], axis=1, join="inner").dropna()
    if len(both) < 2:
        return []
    out = []
    lo = both.index[0]
    while lo + pd.DateOffset(years=years) <= both.index[-1]:
        seg = both[(both.index >= lo) & (both.index <= lo + pd.DateOffset(years=years))]
        out.append((pd.Timestamp(lo), estimate_tracking(seg.iloc[:, 0], seg.iloc[:, 1], years)))
        lo = lo + pd.DateOffset(years=years)
    last = both[both.index >= both.index[-1] - pd.DateOffset(years=years)]
    if out and last.index[0] > out[0][0]:
        out.append(
            (
                pd.Timestamp(last.index[0]),
                estimate_tracking(last.iloc[:, 0], last.iloc[:, 1], years),
            )
        )
    return out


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
    blocks: list[Block],
    data: UniverseData,
    as_of: pd.Timestamp,
    scorer: Scorer | None = None,
    tax: TaxConfig | None = None,
) -> pd.DataFrame:
    return (scorer or Scorer()).score(candidate_metrics(blocks, data, as_of, tax))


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
