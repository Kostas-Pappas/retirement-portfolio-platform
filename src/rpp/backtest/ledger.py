"""Minimal daily position, cash and tax-lot ledger (step 5.3).

Scope is the spreadsheet fixture of the Phase 4 specification §3.1: contributions, buys and
sells of EUR and USD listings with IBKR costs, EUR->USD conversions, dividend entitlement and
payment with source withholding per lot, splits, FIFO lot relief and end-of-day EUR valuation.

Conventions (see docs/step-5.3.md):

* Prices are **unadjusted** closes (``px_last``); corporate actions are explicit events.
* The ledger runs on every day any held listing trades. A listing whose market is shut that day
  (a US holiday on a Xetra day) is valued at its last close (at most ``MAX_STALE_DAYS`` old) and
  cannot be traded.
* EURUSD is quoted as USD per EUR. A USD amount in EUR is ``usd / eurusd``.
* Day ``d`` is processed with what is known at ``d + 1 day 00:00 UTC`` (the close of ``d`` is
  available then under the ingest rules). A record that becomes known later (a late dividend or
  split) is booked on the first day it is known, never earlier, so earlier days never change.
* Order within a day (architecture §4.1): splits -> dividends (entitlements, then payments) ->
  contributions -> orders (in the order given) -> valuation.
* Dividend entitlement on the ex-date = gross per unit x units of each lot at the close of the
  business day before the ex-date. Withholding is accrued with the entitlement, so the
  receivable is carried in NAV net of withholding; payment moves it to cash.
* Lot cost includes buy costs; sell costs reduce proceeds and are shared across the relieved
  lots by units. Lots are relieved FIFO (provisional, pending tax checklist item 16). Under
  TAX-BASE the realised gain is recorded with tax 0.
* USD lots carry EUR cost at the trade date's EURUSD; proceeds use the sale date's EURUSD.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

import pandas as pd

from rpp.costs.ibkr import CostSchedule
from rpp.data.pit.access import as_of

EURUSD_ID = "EURUSD Curncy"
CURRENCIES = ("EUR", "USD")
UNIT_EPS = 1e-9
MAX_STALE_DAYS = 6  # valuation may carry a close over a market holiday, never longer


@dataclass(frozen=True)
class Instrument:
    id: str
    currency: str  # "EUR" or "USD"
    market: str  # cost schedule: "EU" or "US"
    withholding_rate: float = 0.0  # source withholding on dividends
    label: str = ""


@dataclass(frozen=True)
class Contribution:
    date: date
    currency: str
    amount: float


@dataclass(frozen=True)
class FxOrder:
    """Convert ``eur_amount`` EUR to USD at the day's EURUSD; commission charged in EUR."""

    date: date
    eur_amount: float


@dataclass(frozen=True)
class Trade:
    date: date
    instrument: str
    units: float  # > 0 buy, < 0 sell
    price: float  # execution price in the instrument's currency


Order = Contribution | FxOrder | Trade


@dataclass
class Lot:
    lot_id: str
    instrument: str
    open_date: date
    units: float
    cost_ccy: float  # total cost incl. buy costs, in the instrument's currency
    cost_eur: float


@dataclass
class Receivable:
    instrument: str
    lot_id: str
    ex_date: date
    pay_date: date
    units: float
    gross: float
    withholding: float
    currency: str


class MarketData:
    """Point-in-time view over the canonical ``prices``, ``dividends`` and ``splits`` tables."""

    def __init__(
        self,
        prices: pd.DataFrame,
        dividends: pd.DataFrame | None = None,
        splits: pd.DataFrame | None = None,
    ) -> None:
        px = prices[prices["field"] == "px_last"].copy()
        px["value_date"] = pd.to_datetime(px["value_date"]).dt.date
        px["_avail"] = pd.to_datetime(px["available_at"], utc=True)
        px = px.sort_values(["value_date", "ingested_at"], kind="stable")
        # Some Xetra lines (e.g. SXR8 GY) carry early history quoted in USD and later in EUR
        # (BQuant check 3, 2026-12-21). A close counts for an instrument only in the instrument's
        # own (configured) currency, so no later data decides which closes are usable.
        ccy = px["currency"] if "currency" in px.columns else pd.Series(None, index=px.index)
        px["_ccy"] = ccy.where(ccy.notna() & ccy.ne(""))
        self._px = px
        self._by_id = {str(k): g.reset_index(drop=True) for k, g in px.groupby("id")}
        self._div = dividends if dividends is not None else pd.DataFrame()
        self._spl = splits if splits is not None else pd.DataFrame()

    def calendar(
        self,
        start: date,
        end: date,
        ids: Iterable[str],
        currencies: Mapping[str, str] | None = None,
    ) -> list[date]:
        """Business days in [start, end] on which any of ``ids`` has a close (in its currency
        from ``currencies``, when given)."""
        px = self._px[self._px["id"].isin(list(ids))]
        if currencies:
            want = px["id"].map(currencies)
            px = px[px["_ccy"].isna() | want.isna() | px["_ccy"].eq(want)]
        return sorted({x for x in px["value_date"] if start <= x <= end})

    def last_close(
        self, sid: str, d: date, known_at: datetime, currency: str | None = None
    ) -> tuple[date, float]:
        """The latest close on or before ``d`` known at ``known_at`` (latest vintage); with
        ``currency``, closes quoted in another currency are not used."""
        g = self._by_id.get(sid)
        if g is not None:
            ok = (g["value_date"] <= d) & (g["_avail"] <= pd.Timestamp(known_at))
            if currency is not None:
                ok &= g["_ccy"].isna() | g["_ccy"].eq(currency)
            if ok.any():
                last = g[ok].iloc[-1]  # sorted by value_date, then ingested_at
                return last["value_date"], float(last["value"])
        raise LookupError(f"no close for {sid} on or before {d} known at {known_at.isoformat()}")

    def close(
        self,
        sid: str,
        d: date,
        known_at: datetime,
        *,
        max_stale_days: int = 0,
        currency: str | None = None,
    ) -> float:
        """Close of ``d``; with ``max_stale_days`` > 0 the last close up to that many calendar
        days earlier (the market was shut, e.g. a US holiday on a Xetra day)."""
        when, value = self.last_close(sid, d, known_at, currency)
        if (d - when).days > max_stale_days:
            raise LookupError(f"no close for {sid} on {d} (last {when}) known at {known_at}")
        return value

    def dividends(self, known_at: datetime) -> pd.DataFrame:
        return as_of(self._div, "dividends", known_at) if not self._div.empty else self._div

    def splits(self, known_at: datetime) -> pd.DataFrame:
        return as_of(self._spl, "splits", known_at) if not self._spl.empty else self._spl


def knowledge_time(d: date) -> datetime:
    return datetime.combine(d + timedelta(days=1), time(0, 0), tzinfo=UTC)


@dataclass
class LedgerResult:
    daily: pd.DataFrame  # date, cash_EUR, cash_USD, units_<id>..., receivable_eur, nav_eur
    lots: pd.DataFrame  # date, lot_id, instrument, units, cost_ccy, cost_eur (end of day)
    journal: pd.DataFrame  # every booked event
    realised: pd.DataFrame  # date, lot_id, units, proceeds_eur, cost_eur, gain_eur, tax_eur
    withholding: pd.DataFrame  # pay_date, lot_id, gross, withholding, net, currency, *_eur

    def tables(self) -> dict[str, pd.DataFrame]:
        return {k: v for k, v in asdict(self).items() if isinstance(v, pd.DataFrame)}


@dataclass
class Ledger:
    instruments: Sequence[Instrument]
    costs: CostSchedule
    market: MarketData
    cash: dict[str, float] = field(default_factory=lambda: dict.fromkeys(CURRENCIES, 0.0))
    lots: list[Lot] = field(default_factory=list)
    receivables: list[Receivable] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._inst = {i.id: i for i in self.instruments}
        self._history: dict[date, dict[str, float]] = {}  # lot units at each close
        self._booked_div: set[tuple[str, date, str]] = set()
        self._booked_split: set[tuple[str, date]] = set()
        self._journal: list[dict[str, Any]] = []
        self._realised: list[dict[str, Any]] = []
        self._wht: list[dict[str, Any]] = []
        self._daily: list[dict[str, Any]] = []
        self._lot_rows: list[dict[str, Any]] = []
        self._lot_seq: dict[str, int] = {}

    # ---- helpers -------------------------------------------------------------------------
    def _fx(self, d: date, k: datetime, *, exact: bool = False) -> float:
        return self.market.close(EURUSD_ID, d, k, max_stale_days=0 if exact else MAX_STALE_DAYS)

    def _to_eur(self, amount: float, ccy: str, d: date, k: datetime) -> float:
        return amount if ccy == "EUR" else amount / self._fx(d, k)

    def _log(self, d: date, kind: str, **kw: Any) -> None:
        self._journal.append({"date": d, "kind": kind, **kw})

    def _units(self, sid: str) -> float:
        return sum(lot.units for lot in self.lots if lot.instrument == sid)

    # ---- events --------------------------------------------------------------------------
    def _splits(self, d: date, k: datetime) -> None:
        df = self.market.splits(k)
        if df.empty:
            return
        for r in df.itertuples(index=False):
            eff = pd.Timestamp(r.effective_date).date()
            key = (str(r.id), eff)
            if eff > d or key in self._booked_split or r.id not in self._inst:
                continue
            self._booked_split.add(key)
            ratio = float(r.ratio)
            for lot in self.lots:
                if lot.instrument == r.id:
                    lot.units *= ratio  # total cost unchanged; unit cost falls by the ratio
            self._log(d, "split", instrument=r.id, ratio=ratio, effective_date=eff)

    def _dividends(self, d: date, k: datetime) -> None:
        df = self.market.dividends(k)
        if not df.empty:
            for r in df.itertuples(index=False):
                ex = pd.Timestamp(r.ex_date).date()
                key = (str(r.id), ex, str(r.dividend_type))
                if ex > d or key in self._booked_div or r.id not in self._inst:
                    continue
                self._booked_div.add(key)
                inst = self._inst[str(r.id)]
                prior = [x for x in self._history if x < ex]
                held = self._history[max(prior)] if prior else {}
                pay = pd.Timestamp(r.pay_date).date() if pd.notna(r.pay_date) else ex
                for lot_id, units in held.items():
                    if not lot_id.startswith(f"{inst.id}#") or units <= UNIT_EPS:
                        continue
                    gross = units * float(r.amount)
                    rec = Receivable(
                        inst.id, lot_id, ex, pay, units, gross,
                        gross * inst.withholding_rate, str(r.currency or inst.currency),
                    )  # fmt: skip
                    self.receivables.append(rec)
                    self._log(
                        d, "dividend_entitlement", instrument=inst.id, lot_id=lot_id,
                        units=units, amount=gross, currency=rec.currency, ex_date=ex, pay_date=pay,
                    )  # fmt: skip
        for rec in [r for r in self.receivables if r.pay_date <= d]:
            net = rec.gross - rec.withholding
            self.cash[rec.currency] += net
            self.receivables.remove(rec)
            fx = 1.0 if rec.currency == "EUR" else self._fx(d, k)
            self._wht.append(
                {
                    "pay_date": d, "instrument": rec.instrument, "lot_id": rec.lot_id,
                    "ex_date": rec.ex_date, "units": rec.units, "currency": rec.currency,
                    "gross": rec.gross, "withholding": rec.withholding, "net": net,
                    "gross_eur": rec.gross / fx, "withholding_eur": rec.withholding / fx,
                    "net_eur": net / fx,
                }
            )  # fmt: skip
            self._log(
                d, "dividend_payment", instrument=rec.instrument, lot_id=rec.lot_id,
                amount=net, currency=rec.currency, withholding=rec.withholding,
            )  # fmt: skip

    def _contribution(self, o: Contribution) -> None:
        self.cash[o.currency] += o.amount
        self._log(o.date, "contribution", amount=o.amount, currency=o.currency)

    def _fx_order(self, o: FxOrder, k: datetime) -> None:
        rate = self._fx(o.date, k, exact=True)
        usd = o.eur_amount * rate
        fee = self.costs.fx.cost_eur(usd, rate)
        self.cash["EUR"] -= o.eur_amount + fee
        self.cash["USD"] += usd
        self._log(o.date, "fx", amount=o.eur_amount, currency="EUR", usd=usd, rate=rate, fees=fee)

    def _trade(self, o: Trade, k: datetime) -> None:
        inst = self._inst[o.instrument]
        try:
            self.market.close(inst.id, o.date, k, currency=inst.currency)  # must trade that day
        except LookupError:
            raise ValueError(f"{o.date}: {inst.id} has no close that day; cannot trade") from None
        sell = o.units < 0
        fee = self.costs.for_market(inst.market).cost(o.units, o.price, sell=sell)
        value = abs(o.units) * o.price
        fx = 1.0 if inst.currency == "EUR" else self._fx(o.date, k)
        if not sell:
            n = self._lot_seq.get(inst.id, 0) + 1
            self._lot_seq[inst.id] = n
            cost = value + fee
            lot = Lot(f"{inst.id}#{n}", inst.id, o.date, o.units, cost, cost / fx)
            self.lots.append(lot)
            self.cash[inst.currency] -= cost
            self._log(
                o.date, "buy", instrument=inst.id, lot_id=lot.lot_id, units=o.units,
                price=o.price, amount=-cost, currency=inst.currency, fees=fee,
            )  # fmt: skip
            return
        qty = -o.units
        if qty > self._units(inst.id) + UNIT_EPS:
            raise ValueError(f"{o.date}: selling {qty} {inst.id}, only {self._units(inst.id)} held")
        self.cash[inst.currency] += value - fee
        remaining = qty
        for lot in [x for x in self.lots if x.instrument == inst.id]:  # FIFO: oldest first
            if remaining <= UNIT_EPS:
                break
            take = min(lot.units, remaining)
            share = take / lot.units
            cost_eur, cost_ccy = lot.cost_eur * share, lot.cost_ccy * share
            proceeds_eur = (take * o.price - fee * take / qty) / fx
            self._realised.append(
                {
                    "date": o.date, "instrument": inst.id, "lot_id": lot.lot_id, "units": take,
                    "proceeds_eur": proceeds_eur, "cost_eur": cost_eur,
                    "gain_eur": proceeds_eur - cost_eur, "tax_eur": 0.0, "method": "FIFO",
                }
            )  # fmt: skip
            lot.units -= take
            lot.cost_eur -= cost_eur
            lot.cost_ccy -= cost_ccy
            remaining -= take
        self.lots = [x for x in self.lots if x.units > UNIT_EPS]
        self._log(
            o.date, "sell", instrument=inst.id, units=o.units, price=o.price,
            amount=value - fee, currency=inst.currency, fees=fee,
        )  # fmt: skip

    def _value(self, d: date, k: datetime) -> None:
        fx = self._fx(d, k)
        row: dict[str, Any] = {"date": d, "eurusd": fx}
        for c in CURRENCIES:
            row[f"cash_{c}"] = self.cash[c]
        pos = 0.0
        for inst in self.instruments:
            units = self._units(inst.id)
            row[f"units_{inst.id}"] = units
            if units > UNIT_EPS:
                close = self.market.close(
                    inst.id, d, k, max_stale_days=MAX_STALE_DAYS, currency=inst.currency
                )
                pos += units * close / (fx if inst.currency == "USD" else 1)
        rec = sum(
            (r.gross - r.withholding) / (fx if r.currency == "USD" else 1) for r in self.receivables
        )
        row["positions_eur"] = pos
        row["receivable_eur"] = rec
        row["nav_eur"] = self.cash["EUR"] + self.cash["USD"] / fx + pos + rec
        self._daily.append(row)
        self._history[d] = {lot.lot_id: lot.units for lot in self.lots}
        for lot in self.lots:
            self._lot_rows.append({"date": d, **asdict(lot)})

    # ---- driver --------------------------------------------------------------------------
    def run(self, orders: Sequence[Order], start: date, end: date) -> LedgerResult:
        ids = [i.id for i in self.instruments]
        by_day: dict[date, list[Order]] = {}
        for o in orders:
            by_day.setdefault(o.date, []).append(o)
        days = self.market.calendar(start, end, ids, {i.id: i.currency for i in self.instruments})
        missing = sorted(set(by_day) - set(days))
        if missing:
            raise ValueError(f"orders on days without prices: {missing}")
        for d in days:
            k = knowledge_time(d)
            self._splits(d, k)
            self._dividends(d, k)
            day = by_day.get(d, [])
            for c in [o for o in day if isinstance(o, Contribution)]:
                self._contribution(c)
            for o in day:
                if isinstance(o, FxOrder):
                    self._fx_order(o, k)
                elif isinstance(o, Trade):
                    self._trade(o, k)
            for ccy in CURRENCIES:
                if self.cash[ccy] < -0.005:
                    raise ValueError(f"{d}: negative {ccy} cash {self.cash[ccy]:.2f}")
            self._value(d, k)
        return LedgerResult(
            daily=pd.DataFrame(self._daily),
            lots=pd.DataFrame(self._lot_rows),
            journal=pd.DataFrame(self._journal),
            realised=pd.DataFrame(self._realised),
            withholding=pd.DataFrame(self._wht),
        )
