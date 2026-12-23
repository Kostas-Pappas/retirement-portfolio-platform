"""The same orders under every Greek tax scenario, side by side (B-03, B-08).

The orders are fixed, so scenarios differ only by tax. Greek tax is paid from EUR cash: if the
orders leave too little cash on the payment date, the run stops with an error. Raising that cash by
selling is a rebalancing decision and belongs to the backtest engine (step 5.6).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date

import pandas as pd

from rpp.backtest.ledger import Instrument, Ledger, LedgerResult, MarketData, Order
from rpp.config.models import TaxScenarioId
from rpp.costs.ibkr import CostSchedule
from rpp.tax import STOCKS, TaxBook, TaxConfig, TaxProfile


def instrument(profile: TaxProfile, currency: str, market: str, label: str = "") -> Instrument:
    """A ledger instrument whose withholding and share trading taxes follow its tax profile."""
    country = profile.country if profile.tax_class in STOCKS else ""
    return Instrument(profile.id, currency, market, profile.withholding_rate, label, country)


def run_tax_scenarios(
    instruments: Sequence[Instrument],
    profiles: Mapping[str, TaxProfile],
    config: TaxConfig,
    costs: CostSchedule,
    market: MarketData,
    orders: Sequence[Order],
    start: date,
    end: date,
    scenarios: Iterable[TaxScenarioId] = tuple(TaxScenarioId),
) -> dict[TaxScenarioId, LedgerResult]:
    out = {}
    for sid in scenarios:
        book = TaxBook(config.scenarios[sid], profiles)
        out[sid] = Ledger(instruments, costs, market, tax=book).run(orders, start, end)
    return out


def tax_summary(
    results: Mapping[TaxScenarioId, LedgerResult],
    config: TaxConfig,
    profiles: Mapping[str, TaxProfile],
) -> pd.DataFrame:
    """One row per scenario: value before and after Greek tax on the last day, and the rules still
    to be confirmed by the tax adviser that the row depends on."""
    rows = []
    for sid, r in results.items():
        last = r.daily.iloc[-1]
        flags = config.flags(sid, profiles.values())
        open_items = sorted(set(flags.loc[flags["confirm"], "item"]))
        rows.append(
            {
                "scenario": sid.value,
                "label": config.scenarios[sid].label,
                "date": last["date"],
                "nav_before_tax_eur": last["nav_before_tax_eur"],
                "greek_tax_paid_eur": last["tax_paid_eur"],
                "greek_tax_owed_eur": last["tax_owed_eur"],
                "nav_after_tax_eur": last["nav_eur"],
                "nav_after_sale_of_all_eur": last["nav_eur"] - last["latent_tax_eur"],
                "withheld_at_source_eur": float(r.withholding["withholding_eur"].sum())
                if len(r.withholding)
                else 0.0,
                "to_confirm": "; ".join(open_items),
            }
        )
    return pd.DataFrame(rows)
