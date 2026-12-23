"""Daily position, cash and tax-lot ledger (step 5.3), with Greek tax per scenario (step 5.5).

Events: contributions, buys and sells of EUR and USD listings with IBKR costs, EUR->USD
conversions, dividend entitlement and payment with source withholding per lot, splits, lot relief,
yearly Greek tax and end-of-day EUR valuation.

Conventions (see docs/step-5.3.md and docs/step-5.5.md):

* Prices are **unadjusted** closes (``px_last``); corporate actions are explicit events.
* The ledger runs on every day any held listing trades. A listing whose market is shut that day
  (a US holiday on a Xetra day) is valued at its last close (at most ``MAX_STALE_DAYS`` old) and
  cannot be traded.
* EURUSD is quoted as USD per EUR. A USD amount in EUR is ``usd / eurusd``.
* Day ``d`` is processed with what is known at ``d + 1 day 00:00 UTC`` (the close of ``d`` is
  available then under the ingest rules). A record that becomes known later (a late dividend or
  split) is booked on the first day it is known, never earlier, so earlier days never change.
* Order within a day (architecture §4.1): splits -> dividends (entitlements, then payments) ->
  contributions -> cash raised by the policy (withdrawals, Greek tax) -> withdrawals -> Greek tax
  due -> orders (in the order given) -> the policy's orders -> valuation.
* A :class:`Policy` (step 5.6) decides trades day by day. It sees the values at the previous close
  and the cash of the day; its trades are filled at the day's close, moved by its spread.
* A contribution with a negative amount is a withdrawal.
* Dividend entitlement on the ex-date = gross per unit x units of each lot at the close of the
  business day before the ex-date. Withholding is accrued with the entitlement, so the
  receivable is carried in NAV net of withholding; payment moves it to cash.
* Lot cost includes buy costs; sell costs reduce proceeds and are shared across the relieved
  lots by units. Lots are relieved by the tax scenario's method; without a scenario, FIFO.
* With a :class:`~rpp.tax.engine.TaxBook`, ``nav_eur`` is after Greek tax: tax owed is a debt from
  the day it arises and is paid from EUR cash. ``nav_before_tax_eur`` adds back the tax owed and
  paid so far (not what that money would have earned). ``latent_tax_eur`` is the further tax if all
  positions were sold at the close; it is shown, not deducted. Source withholding is in both NAVs.
  Without a tax book no Greek tax is computed, and the two NAVs are equal.
* USD lots carry EUR cost at the trade date's EURUSD; proceeds use the sale date's EURUSD.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Protocol

import numpy as np
import pandas as pd

from rpp.costs.ibkr import CostSchedule
from rpp.data.pit.access import as_of
from rpp.tax.engine import TaxBook
from rpp.tax.lots import UNIT_EPS, Lot, LotMethod, relieve

EURUSD_ID = "EURUSD Curncy"
CURRENCIES = ("EUR", "USD")
MAX_STALE_DAYS = 6  # valuation may carry a close over a market holiday, never longer


@dataclass(frozen=True)
class Instrument:
    id: str
    currency: str  # "EUR" or "USD"
    market: str  # cost schedule: "EU" or "US"
    withholding_rate: float = 0.0  # source withholding on dividends
    label: str = ""
    # Country of the company, for shares only: stamp duty and transaction taxes apply.
    share_country: str = ""


@dataclass(frozen=True)
class Contribution:
    date: date
    currency: str
    amount: float  # < 0: a withdrawal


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


@dataclass(frozen=True)
class View:
    """What a policy may see on ``day`` before it trades."""

    day: date
    previous: date | None  # the ledger day before, whose closes the values use
    # EUR value per instrument at the previous close, for the units held now
    values: Mapping[str, float]
    units: Mapping[str, float]
    cash_eur: float
    closes: Mapping[str, float]  # the day's close, only for instruments that trade; the fill price


class Policy(Protocol):
    def raise_cash(self, view: View, need_eur: float) -> list[Trade]:
        """Sales that bring in at least ``need_eur`` EUR after costs."""

    def orders(self, view: View) -> list[Trade]:
        """The day's trades; sales come first."""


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
        # Per instrument and wanted currency: value dates, availability and closes as arrays,
        # sorted by value date, then ingest time.
        self._by_id = {str(k): g.reset_index(drop=True) for k, g in px.groupby("id")}
        self._arrays: dict[tuple[str, str | None], tuple[Any, Any, Any]] = {}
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
        dates, avail, values = self._series(sid, currency)
        k = pd.Timestamp(known_at).tz_convert("UTC").tz_localize(None).to_datetime64()
        i = int(np.searchsorted(dates, np.datetime64(d, "D"), side="right")) - 1
        while i >= 0:  # the newest row on or before d that was known by then
            if avail[i] <= k:
                return dates[i].item(), float(values[i])
            i -= 1
        raise LookupError(f"no close for {sid} on or before {d} known at {known_at.isoformat()}")

    def _series(self, sid: str, currency: str | None) -> tuple[Any, Any, Any]:
        key = (sid, currency)
        if key not in self._arrays:
            g = self._by_id.get(sid, self._px.iloc[:0])
            if currency is not None:
                g = g[g["_ccy"].isna() | g["_ccy"].eq(currency)]
            # Rows of unknown availability are never usable.
            g = g[g["_avail"].notna()]
            avail = pd.DatetimeIndex(g["_avail"]).tz_localize(None).to_numpy("datetime64[ns]")
            dates = np.array(g["value_date"].tolist(), dtype="datetime64[D]")
            self._arrays[key] = (dates, avail, g["value"].to_numpy(dtype=float))
        return self._arrays[key]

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
    # date, cash_EUR, cash_USD, units_<id>, value_<id> (EUR), receivable_eur, nav_eur, ...
    daily: pd.DataFrame
    lots: pd.DataFrame  # date, lot_id, instrument, units, cost_ccy, cost_eur (end of day)
    journal: pd.DataFrame  # every booked event
    realised: pd.DataFrame  # date, lot_id, units, proceeds_eur, cost_eur, gain_eur, tax_eur
    withholding: pd.DataFrame  # pay_date, lot_id, gross, withholding, net, currency, *_eur
    tax: pd.DataFrame  # one row per closed tax year with its assessment and payment date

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
    tax: TaxBook | None = None
    max_stale_days: int = MAX_STALE_DAYS  # oldest close, in calendar days, used for valuation
    daily_lots: bool = True  # False: the lot table holds the last day only (long backtests)

    def __post_init__(self) -> None:
        self._inst = {i.id: i for i in self.instruments}
        if self.tax is not None:
            missing = sorted(set(self._inst) - set(self.tax.profiles))
            if missing:
                raise ValueError(f"no tax profile for {missing}")
        self._tax_paid = 0.0
        self._tax_rows: list[dict[str, Any]] = []
        self._history: dict[date, dict[str, float]] = {}  # lot units at each close
        self._booked_div: set[tuple[str, date, str]] = set()
        self._booked_split: set[tuple[str, date]] = set()
        self._journal: list[dict[str, Any]] = []
        self._realised: list[dict[str, Any]] = []
        self._wht: list[dict[str, Any]] = []
        self._daily: list[dict[str, Any]] = []
        self._lot_rows: list[dict[str, Any]] = []
        self._lot_seq: dict[str, int] = {}
        self._values: dict[str, float] = {}  # EUR per instrument at the last close

    # ---- helpers -------------------------------------------------------------------------
    def _fx(self, d: date, k: datetime, *, exact: bool = False) -> float:
        return self.market.close(
            EURUSD_ID, d, k, max_stale_days=0 if exact else self.max_stale_days
        )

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
            greek = 0.0
            if self.tax is not None:
                greek = self.tax.record_distribution(
                    d, rec.instrument, rec.gross / fx, rec.withholding / fx
                )
            self._wht.append(
                {
                    "pay_date": d, "instrument": rec.instrument, "lot_id": rec.lot_id,
                    "ex_date": rec.ex_date, "units": rec.units, "currency": rec.currency,
                    "gross": rec.gross, "withholding": rec.withholding, "net": net,
                    "gross_eur": rec.gross / fx, "withholding_eur": rec.withholding / fx,
                    "net_eur": net / fx, "greek_tax_eur": greek,
                }
            )  # fmt: skip
            self._log(
                d, "dividend_payment", instrument=rec.instrument, lot_id=rec.lot_id,
                amount=net, currency=rec.currency, withholding=rec.withholding,
            )  # fmt: skip

    def _contribution(self, o: Contribution) -> None:
        self.cash[o.currency] += o.amount
        kind = "contribution" if o.amount >= 0 else "withdrawal"
        self._log(o.date, kind, amount=o.amount, currency=o.currency)

    def _fx_order(self, o: FxOrder, k: datetime) -> None:
        rate = self._fx(o.date, k, exact=True)
        usd = o.eur_amount * rate
        fee = self.costs.fx_cost_eur(usd, rate)
        self.cash["EUR"] -= o.eur_amount + fee
        self.cash["USD"] += usd
        self._log(o.date, "fx", amount=o.eur_amount, currency="EUR", usd=usd, rate=rate, fees=fee)

    def _trade(self, o: Trade, k: datetime) -> None:
        inst = self._inst[o.instrument]
        try:  # must trade that day
            close = self.market.close(inst.id, o.date, k, currency=inst.currency)
        except LookupError:
            raise ValueError(f"{o.date}: {inst.id} has no close that day; cannot trade") from None
        sell = o.units < 0
        fee = self.costs.order_cost(inst.market, o.units, o.price, sell=sell)
        value = abs(o.units) * o.price
        duty = self.costs.transaction_tax(inst.share_country, value, sell=sell)
        spread = o.units * (o.price - close)  # paid through the price, against the close
        fee += duty
        fx = 1.0 if inst.currency == "EUR" else self._fx(o.date, k)
        if not sell:
            n = self._lot_seq.get(inst.id, 0) + 1
            self._lot_seq[inst.id] = n
            cost = value + fee
            lot = Lot(f"{inst.id}#{n}", inst.id, o.date, o.units, cost, cost / fx)
            self.lots.append(lot)
            self.cash[inst.currency] -= cost
            self._values[inst.id] = self._values.get(inst.id, 0.0) + value / fx
            self._log(
                o.date, "buy", instrument=inst.id, lot_id=lot.lot_id, units=o.units,
                price=o.price, amount=-cost, currency=inst.currency, fees=fee,
                transaction_tax=duty, spread_cost=spread,
            )  # fmt: skip
            return
        qty = -o.units
        if qty > self._units(inst.id) + UNIT_EPS:
            raise ValueError(f"{o.date}: selling {qty} {inst.id}, only {self._units(inst.id)} held")
        self.cash[inst.currency] += value - fee
        self._values[inst.id] = self._values.get(inst.id, 0.0) * (1 - qty / self._units(inst.id))
        method = self.tax.scenario.lot_method if self.tax is not None else LotMethod.FIFO
        for part in relieve([x for x in self.lots if x.instrument == inst.id], qty, method):
            proceeds_eur = (part.units * o.price - fee * part.units / qty) / fx
            gain = proceeds_eur - part.cost_eur
            rate = self.tax.record_gain(o.date, inst.id, gain) if self.tax is not None else 0.0
            self._realised.append(
                {
                    "date": o.date, "instrument": inst.id, "lot_id": part.lot_id,
                    "units": part.units, "proceeds_eur": proceeds_eur, "cost_eur": part.cost_eur,
                    # tax before losses are set off, which happens per year (table ``tax``)
                    "gain_eur": gain, "tax_eur": rate * max(gain, 0.0), "tax_rate": rate,
                    "method": method.name,
                }
            )  # fmt: skip
        self.lots = [x for x in self.lots if x.units > UNIT_EPS]
        self._log(
            o.date, "sell", instrument=inst.id, units=o.units, price=o.price,
            amount=value - fee, currency=inst.currency, fees=fee,
            transaction_tax=duty, spread_cost=spread,
        )  # fmt: skip

    def _pay_tax(self, d: date) -> None:
        if self.tax is None:
            return
        for a in self.tax.pay_due(d):
            self.cash["EUR"] -= a.tax_eur
            self._tax_paid += a.tax_eur
            self._tax_rows.append({"year": a.year, "paid": d})
            self._log(d, "greek_tax", amount=-a.tax_eur, currency="EUR", tax_year=a.year)

    def _tax_table(self) -> pd.DataFrame:
        if self.tax is None:
            return pd.DataFrame()
        paid = {r["year"]: r["paid"] for r in self._tax_rows}
        done = [(a, False) for a in self.tax.closed]
        cur = self.tax.current()
        if cur is not None:
            done.append((cur, True))
        return pd.DataFrame(
            [{"scenario": self.tax.scenario.id.value, **asdict(a), "tax_eur": a.tax_eur,
              "paid": paid.get(a.year), "year_open": is_open} for a, is_open in done]
        )  # fmt: skip

    def _value(self, d: date, k: datetime) -> None:
        fx = self._fx(d, k)
        row: dict[str, Any] = {"date": d, "eurusd": fx}
        for c in CURRENCIES:
            row[f"cash_{c}"] = self.cash[c]
        pos = 0.0
        latent: dict[str, float] = {}
        self._values = dict.fromkeys(self._inst, 0.0)
        for inst in self.instruments:
            units = self._units(inst.id)
            row[f"units_{inst.id}"] = units
            if units > UNIT_EPS:
                close = self.market.close(
                    inst.id, d, k, max_stale_days=self.max_stale_days, currency=inst.currency
                )
                value = units * close / (fx if inst.currency == "USD" else 1)
                pos += value
                self._values[inst.id] = value
                cost = sum(x.cost_eur for x in self.lots if x.instrument == inst.id)
                latent[inst.id] = value - cost
        row |= {f"value_{sid}": v for sid, v in self._values.items()}
        rec = sum(
            (r.gross - r.withholding) / (fx if r.currency == "USD" else 1) for r in self.receivables
        )
        row["positions_eur"] = pos
        row["receivable_eur"] = rec
        owed = extra = 0.0
        if self.tax is not None:
            self.tax.advance(d)
            owed, extra = self.tax.liability(), self.tax.latent(latent)
        nav = self.cash["EUR"] + self.cash["USD"] / fx + pos + rec - owed
        row["tax_owed_eur"] = owed
        row["tax_paid_eur"] = self._tax_paid  # cumulative
        row["latent_tax_eur"] = extra
        row["nav_eur"] = nav
        row["nav_before_tax_eur"] = nav + owed + self._tax_paid
        self._daily.append(row)
        self._history[d] = {lot.lot_id: lot.units for lot in self.lots}
        if self.daily_lots:
            self._add_lot_rows(d)

    def _add_lot_rows(self, d: date) -> None:
        for lot in self.lots:
            self._lot_rows.append({"date": d, **asdict(lot)})

    def _view(self, d: date, k: datetime, previous: date | None) -> View:
        closes = {}
        for inst in self.instruments:
            try:
                closes[inst.id] = self.market.close(inst.id, d, k, currency=inst.currency)
            except LookupError:
                continue
        units = {sid: self._units(sid) for sid in self._inst}
        return View(d, previous, dict(self._values), units, self.cash["EUR"], closes)

    # ---- driver --------------------------------------------------------------------------
    def run(
        self, orders: Sequence[Order], start: date, end: date, policy: Policy | None = None
    ) -> LedgerResult:
        ids = [i.id for i in self.instruments]
        by_day: dict[date, list[Order]] = {}
        for o in orders:
            by_day.setdefault(o.date, []).append(o)
        days = self.market.calendar(start, end, ids, {i.id: i.currency for i in self.instruments})
        missing = sorted(set(by_day) - set(days))
        if missing:
            raise ValueError(f"orders on days without prices: {missing}")
        previous: date | None = None
        for d in days:
            k = knowledge_time(d)
            self._splits(d, k)
            self._dividends(d, k)
            day = by_day.get(d, [])
            flows = [o for o in day if isinstance(o, Contribution)]
            for c in [o for o in flows if o.amount >= 0]:
                self._contribution(c)
            out = [o for o in flows if o.amount < 0]
            if policy is not None:
                due = sum(a.tax_eur for a in self.tax.due(d)) if self.tax is not None else 0.0
                need = due - sum(o.amount for o in out if o.currency == "EUR") - self.cash["EUR"]
                if need > 0:
                    for t in policy.raise_cash(self._view(d, k, previous), need):
                        if t.units > 0:  # orders() then sizes on last-close values, never on fills
                            raise ValueError(f"{d}: raise_cash may only sell, got {t}")
                        self._trade(t, k)
            for c in out:
                self._contribution(c)
            self._pay_tax(d)
            for o in day:
                if isinstance(o, FxOrder):
                    self._fx_order(o, k)
                elif isinstance(o, Trade):
                    self._trade(o, k)
            if policy is not None:
                for t in policy.orders(self._view(d, k, previous)):
                    self._trade(t, k)
            for ccy in CURRENCIES:
                if self.cash[ccy] < -0.005:
                    raise ValueError(f"{d}: negative {ccy} cash {self.cash[ccy]:.2f}")
            self._value(d, k)
            previous = d
        if not self.daily_lots and previous is not None:
            self._add_lot_rows(previous)
        return LedgerResult(
            daily=pd.DataFrame(self._daily),
            lots=pd.DataFrame(self._lot_rows),
            journal=pd.DataFrame(self._journal),
            realised=pd.DataFrame(self._realised),
            withholding=pd.DataFrame(self._wht),
            tax=self._tax_table(),
        )
