"""Where return and risk come from (step 5.6; decision E-10).

Return: each day's change in NAV splits exactly into price gains per block, bid-ask spread, fees,
Greek tax and the rest (income and currency, zero for accumulating EUR funds). Daily parts are
linked over time with Carino's method, so they add up to the total time-weighted return.

Risk: Euler contributions. For volatility, ``w_i (S w)_i / sqrt(w'S w)``; for expected shortfall, a
block's mean loss over the portfolio's worst periods. Both add up to the total.

A fund held in two sleeves is one position, split by target weight (P0's MSCI World fund).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from rpp.backtest.engine import BacktestResult
from rpp.portfolio.definitions import Portfolio

# Share of each group's funds that is equity (look-through). Listed property companies are shares.
EQUITY_SHARE = {"equity": 1.0, "fixed_income": 0.0, "real_assets": 0.0}
EQUITY_BLOCKS = {"RA_GLOBAL_REITS": 1.0}


def equity_share(block: str, group: str) -> float:
    return EQUITY_BLOCKS.get(block, EQUITY_SHARE[group])


def daily_pnl(res: BacktestResult) -> pd.DataFrame:
    """EUR gain per day: one column per block, then ``spread``, ``fees``, ``tax``, ``other``."""
    d = res.daily
    j = res.ledger.journal
    trades = j[j["kind"].isin(["buy", "sell"])].copy()
    trades["day"] = pd.to_datetime(trades["date"])
    # The trade at the day's close, spread apart: units x close = units x price - spread.
    trades["at_close"] = trades["units"] * trades["price"] - trades["spread_cost"]
    out = pd.DataFrame(index=d.index)
    for block, f in res.funds.items():
        value = d[f"value_{f.listing}"].astype(float)
        mine = trades[trades["instrument"] == f.listing].groupby("day")["at_close"].sum()
        out[block] = value.diff().fillna(value) - mine.reindex(d.index).fillna(0.0)
    by_day = trades.groupby("day")
    out["spread"] = -by_day["spread_cost"].sum().reindex(d.index).fillna(0.0)
    out["fees"] = -by_day["fees"].sum().reindex(d.index).fillna(0.0)
    charged = (d["tax_owed_eur"] + d["tax_paid_eur"]).astype(float)
    out["tax"] = -charged.diff().fillna(charged)
    nav = res.nav()
    total = nav.diff().fillna(nav) - res.flows()
    out["other"] = total - out.sum(axis=1)
    return out


def return_attribution(res: BacktestResult) -> pd.Series:
    """Contribution of each part to the total time-weighted return; they add up to it."""
    pnl = daily_pnl(res)
    nav, flows = res.nav(), res.flows()
    base = nav.shift()
    base.iloc[0] = flows.iloc[0]
    part = pnl.div(base, axis=0)
    r = part.sum(axis=1)
    total = float((1.0 + r).prod() - 1.0)

    def k(x: pd.Series | float) -> pd.Series | float:
        return np.where(np.abs(x) < 1e-12, 1.0, np.log1p(x) / np.where(x == 0, 1.0, x))

    return part.mul(k(r), axis=0).sum() / float(k(total))


def by_sleeve(portfolio: Portfolio, per_block: pd.Series) -> pd.Series:
    """Block figures summed per sleeve, a shared fund by its target split."""
    out: dict[str, float] = {}
    for (sleeve, block), share in portfolio.sleeve_shares().items():
        out[sleeve] = out.get(sleeve, 0.0) + share * float(per_block[block])
    return pd.Series(out)


def volatility_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Euler parts of the portfolio's volatility, in the units of ``cov``'s square root."""
    m = cov.loc[weights.index, weights.index].to_numpy(dtype=float) @ weights.to_numpy(dtype=float)
    vol = float(np.sqrt(weights.to_numpy(dtype=float) @ m))
    return pd.Series(weights.to_numpy(dtype=float) * m / vol, index=weights.index)


def shortfall_contributions(weights: pd.Series, returns: pd.DataFrame, level: float) -> pd.Series:
    """Euler parts of the historical expected shortfall (a positive loss) at ``level``."""
    r = returns[list(weights.index)] * weights
    total = r.sum(axis=1)
    return -r[total <= total.quantile(1.0 - level)].mean()


def equity_budget(
    portfolio: Portfolio, groups: Mapping[str, str], cov: pd.DataFrame, sleeve: str = "stock"
) -> dict[str, float]:
    """The three E-10 figures, inside the equity book, plus the sleeve's share of total risk:
    equity weight in the portfolio; the sleeve's share of equity capital; and its share of equity
    volatility by covariance."""
    share = {b: equity_share(b, groups[b]) for b in portfolio.weights}
    book = pd.Series({b: w * share[b] for b, w in portfolio.weights.items()})
    mine = pd.Series(
        {b: portfolio.sleeves.get(sleeve, {}).get(b, 0.0) * share[b] for b in book.index}
    )
    equity = float(book.sum())
    c = cov.loc[book.index, book.index].to_numpy(dtype=float)
    out = {"equity_weight": equity, "sleeve_share_of_equity_capital": float("nan"),
           "sleeve_share_of_equity_risk": float("nan")}  # fmt: skip
    if equity > 0:
        e = book.to_numpy() / equity
        s = mine.to_numpy() / equity
        out["sleeve_share_of_equity_capital"] = float(s.sum())
        out["sleeve_share_of_equity_risk"] = float(s @ c @ e / (e @ c @ e))
    w = pd.Series(portfolio.weights)
    total = by_sleeve(portfolio, volatility_contributions(w, cov))
    out["sleeve_share_of_portfolio_risk"] = float(total.get(sleeve, 0.0) / total.sum())
    return out
