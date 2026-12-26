"""Backtest of a target-weight portfolio on the block histories (step 5.6; architecture §4.1).

Every block is held through its chosen fund. Two price sources, same ledger, costs and tax:

* ``model`` (default): the fund is priced with the block's spliced EUR total-return history
  (:func:`rpp.universe.etf.build.block_history`), which reaches back before the fund existed. It is
  treated as a fund that reinvests its income, so no dividend is booked: there is nothing to count
  twice. For a fund that pays out, income tax is therefore not modelled here (none of the funds in
  P0, R1 and R2 pays out).
* ``listing``: the fund's real unadjusted closes, dividends and splits, from its first price on.
  It checks the model over the years the funds can really be traded.

A fund's NAV can pause for a few days (IS3N around the Lunar New Year). It is then valued at its
last NAV, at most ``MAX_GAP_DAYS`` calendar days old, the limit the block histories use, and not
traded.

The proxies' tracking adjustments were fitted on the first years of each fund, so the model level
before a fund starts uses later information: a constant yearly drag, never a direction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from itertools import pairwise

import pandas as pd

from rpp.backtest.ledger import (
    EURUSD_ID,
    Contribution,
    Ledger,
    LedgerResult,
    MarketData,
)
from rpp.backtest.policy import TargetWeights
from rpp.backtest.scenarios import instrument
from rpp.config.models import TaxScenarioId
from rpp.costs.ibkr import CostSchedule
from rpp.costs.spread import SpreadModel
from rpp.portfolio.definitions import Portfolio
from rpp.tax import TaxBook, TaxClass, TaxConfig, TaxProfile
from rpp.universe.etf.build import MAX_GAP_DAYS, BlockHistory
from rpp.universe.etf.registry import Block

SOURCES = ("model", "listing")
FUND_LAYERS = ("ucits", "ucits_close")  # the fund's own prices; anything else is a proxy


@dataclass(frozen=True)
class Fund:
    """The fund that stands for a block."""

    block: str
    listing: str
    group: str
    profile: TaxProfile


def funds(
    blocks: Sequence[Block], histories: Mapping[str, BlockHistory], tax: TaxConfig
) -> dict[str, Fund]:
    out = {}
    for b in blocks:
        h = histories.get(b.id)
        if h is None or h.listing is None:
            continue
        isin = next(c.isin for c in b.ucits if c.listing == h.listing)
        cls = TaxClass.GOLD_ETC if b.id == "RA_GOLD" else TaxClass.UCITS_ETF
        out[b.id] = Fund(b.id, h.listing, b.group, tax.profile(h.listing, cls, isin[:2]))
    return out


def model_market(histories: Mapping[str, BlockHistory], eurusd: pd.DataFrame) -> MarketData:
    """The block histories as prices of their funds: 100 on the first day, known at the day's end.
    ``eurusd`` holds the canonical price rows of ``EURUSD Curncy``."""
    parts = [eurusd]
    for h in histories.values():
        if h.listing is None:
            continue
        s = h.series["level"] * 100.0
        days = pd.DatetimeIndex(s.index)
        parts.append(
            pd.DataFrame(
                {"id": h.listing, "field": "px_last", "value_date": days, "value": s.to_numpy(),
                 "currency": "EUR", "available_at": days.tz_localize("UTC") + pd.Timedelta(days=1),
                 "ingested_at": pd.Timestamp("2000-01-01", tz="UTC")}
            )
        )  # fmt: skip
    return MarketData(pd.concat(parts, ignore_index=True))


def eurusd_rows(prices: pd.DataFrame) -> pd.DataFrame:
    px = prices[(prices["id"] == EURUSD_ID) & (prices["field"] == "px_last")].copy()
    days = pd.DatetimeIndex(pd.to_datetime(px["value_date"]))
    px["available_at"] = days.tz_localize("UTC") + pd.Timedelta(days=1)
    return px


@dataclass(frozen=True)
class CashFlow:
    """A regular contribution (> 0) or withdrawal (< 0) on the first ledger day of each month."""

    monthly_eur: float = 0.0


@dataclass
class BacktestResult:
    portfolio: Portfolio
    scenario: TaxScenarioId
    source: str
    ledger: LedgerResult
    funds: dict[str, Fund]  # block -> fund
    rebalances: list[date]
    capital_eur: float
    proxy_share: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    targets: pd.DataFrame = field(default_factory=pd.DataFrame)  # per block, by first day in force

    @property
    def daily(self) -> pd.DataFrame:
        d = self.ledger.daily
        return d.set_index(pd.DatetimeIndex(pd.to_datetime(d["date"]), name="day"))

    def nav(self, before_tax: bool = False) -> pd.Series:
        return self.daily["nav_before_tax_eur" if before_tax else "nav_eur"].astype(float)

    def flows(self) -> pd.Series:
        """Money put in (> 0) or taken out (< 0) per ledger day."""
        j = self.ledger.journal
        f = j[j["kind"].isin(["contribution", "withdrawal"])]
        s = f.groupby(pd.to_datetime(f["date"]))["amount"].sum()
        return s.reindex(self.daily.index).fillna(0.0).astype(float)


def common_start(
    portfolio: Portfolio, histories: Mapping[str, BlockHistory], start: pd.Timestamp
) -> pd.Timestamp:
    """First day on or after ``start`` on which every block of the portfolio has a price, with no
    gap longer than the ledger accepts afterwards."""
    first = start
    for b in portfolio.weights:
        s = histories[b].series
        real = s.index[~((s["layer"] == "index") & s.index.isin(histories[b].repeated))]
        gaps = real.to_series().diff().dt.days
        late = gaps[(gaps > MAX_GAP_DAYS) & (gaps.index > start)]
        first = max(first, late.index[-1] if len(late) else real[0])
    days = histories[next(iter(portfolio.weights))].series.index
    for b in portfolio.weights:
        days = days.intersection(histories[b].series.index)
    days = days[days >= first]
    if days.empty:
        raise ValueError(f"{portfolio.id}: its blocks share no price day from {first.date()}")
    return pd.Timestamp(days[0])


def proxy_shares(
    portfolio: Portfolio, histories: Mapping[str, BlockHistory], daily: pd.DataFrame,
    fund: Mapping[str, Fund],
) -> pd.Series:  # fmt: skip
    """Share of the invested value priced with a proxy (index or US ETF), per day."""
    total = proxied = pd.Series(0.0, index=daily.index)
    for b in portfolio.weights:
        value = daily[f"value_{fund[b].listing}"].astype(float)
        layer = histories[b].series["layer"].reindex(daily.index, method="ffill")
        total = total + value
        proxied = proxied + value.where(~layer.isin(FUND_LAYERS), 0.0)
    return proxied / total


def run_backtest(
    portfolio: Portfolio,
    histories: Mapping[str, BlockHistory],
    fund: Mapping[str, Fund],
    market: MarketData,
    costs: CostSchedule,
    spreads: SpreadModel,
    tax: TaxConfig,
    scenario: TaxScenarioId,
    start: date,
    end: date,
    capital_eur: float,
    cash_flow: CashFlow | None = None,
    source: str = "model",
    schedule: Mapping[date, Mapping[str, float]] | None = None,
) -> BacktestResult:
    """Invest ``capital_eur`` on the first common day from ``start`` and follow the portfolio's
    rebalancing rule to ``end``. ``schedule`` replaces the portfolio's weights by weights per block
    that become known on given days (see :class:`TargetWeights`)."""
    if source not in SOURCES:
        raise ValueError(f"price source must be one of {SOURCES}")
    used = {b: fund[b] for b in portfolio.weights}
    inst = {f.listing: instrument(f.profile, "EUR", "EU", f.block) for f in used.values()}
    targets = {used[b].listing: w for b, w in portfolio.weights.items()}
    if len(inst) != len(portfolio.weights):
        raise ValueError(f"{portfolio.id}: two blocks use the same fund")
    policy = TargetWeights(
        targets, portfolio.rebalance, inst, costs, spreads, portfolio.min_trade_eur,
        {d: {used[b].listing: w for b, w in t.items()} for d, t in (schedule or {}).items()},
    )  # fmt: skip
    days = _common_days(market, list(inst), start, end)
    if not days:
        raise ValueError(f"{portfolio.id}: no common price day between {start} and {end}")
    orders = [Contribution(days[0], "EUR", capital_eur)]
    if cash_flow is not None and cash_flow.monthly_eur:
        firsts = [d for p, d in pairwise(days) if p.month != d.month]
        orders += [Contribution(d, "EUR", cash_flow.monthly_eur) for d in firsts]
    book = TaxBook(tax.scenarios[scenario], {f.listing: f.profile for f in used.values()})
    ledger = Ledger(list(inst.values()), costs, market, tax=book, max_stale_days=MAX_GAP_DAYS,
                    daily_lots=False)  # fmt: skip
    res = ledger.run(orders, days[0], end, policy)
    out = BacktestResult(portfolio, scenario, source, res, used, policy.rebalances, capital_eur)
    out.targets = pd.DataFrame.from_dict(policy.applied, orient="index")
    out.targets.index = pd.DatetimeIndex(out.targets.index)
    out.targets = out.targets.rename(columns={f.listing: b for b, f in used.items()})
    if source == "model":
        out.proxy_share = proxy_shares(portfolio, histories, out.daily, used)
    return out


def _common_days(market: MarketData, ids: list[str], start: date, end: date) -> list[date]:
    days = [set(market.calendar(start, end, [i], {i: "EUR"})) for i in ids]
    return sorted(set.intersection(*days))
