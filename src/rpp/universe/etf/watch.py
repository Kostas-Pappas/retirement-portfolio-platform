"""Table of the watch list and the research series (PK decision D5-16).

These securities are not scored and no portfolio can hold them. The table shows when a watched fund
has the history the score needs, and how loans and CLOs behave next to the blocks in use.

* Watched funds: NAV total return in EUR.
* USD series: total return in USD plus the EUR minus US overnight rate, the same synthetic hedge as
  the hedged Treasury block (decision D5-10), so that currency moves do not hide the asset.
* Yearly figures come from complete calendar months; correlations use the months shared with the
  block. Under a year of months nothing is computed, and under ``SOLID_MONTHS`` the report calls
  the correlations indicative.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from rpp.universe.etf.build import TD_YEARS, TR_FIELD, UniverseData
from rpp.universe.etf.registry import Extra

COMPARE_WITH = ("EQ_GLOBAL", "FI_EUR_GOVT")
MIN_MONTHS = 12
SOLID_MONTHS = 36


def total_return_eur(x: Extra, data: UniverseData) -> tuple[pd.Series, str]:
    """Growth of the security for an EUR investor, and how it was obtained."""
    if x.kind == "watch":
        s, _ = data.fund_nav_tr_eur(x.id)
        if len(s):
            return s, "NAV"
        s = data.fund_tr_eur(x.id)[0]
        return s, "closes" if len(s) else "no data"
    s = data.series(x.id, "px_last" if x.role == "index" else TR_FIELD)
    ccy = data.currency(x.id, "px_last")
    if s.empty:
        return s, "no data"
    if ccy == "EUR":
        return s, "EUR"
    if ccy != "USD":
        return pd.Series(dtype=float), f"currency {ccy} not convertible"
    carry = data.usd_hedge_carry()
    if carry.empty:
        return pd.Series(dtype=float), "no US rate for the hedge"
    c = carry.reindex(carry.index.union(s.index)).ffill().reindex(s.index)
    return (s * c).dropna(), "USD, hedged to EUR (synthetic)"


def monthly_returns(level: pd.Series, as_of: pd.Timestamp) -> pd.Series:
    """Returns of complete calendar months; a month without a price leaves a gap."""
    if level.empty:
        return pd.Series(dtype=float)
    last = level.groupby(level.index.to_period("M")).last()
    last = last.reindex(pd.period_range(last.index[0], last.index[-1], freq="M"))
    r = (last / last.shift(1) - 1.0).dropna()
    whole = as_of.to_period("M") if as_of.is_month_end else as_of.to_period("M") - 1
    return r[r.index <= whole]


def watch_table(
    extras: list[Extra],
    data: UniverseData,
    blocks: Mapping[str, pd.Series],
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """One row per watched or research security; ``blocks`` maps block id to its level."""
    ref = {k: monthly_returns(blocks[k], as_of) for k in COMPARE_WITH if k in blocks}
    rows = []
    for x in extras:
        s, basis = total_return_eur(x, data)
        s = s[s.index <= as_of]
        years = (as_of - s.index[0]).days / 365.25 if len(s) else 0.0
        r = monthly_returns(s, as_of)
        enough = len(r) >= MIN_MONTHS
        ter = data.ref(x.id, "fund_expense_ratio")
        aum = data.series(x.id, "fund_total_assets")
        aum = aum[aum.index <= as_of]
        aum_eur = data.in_eur(aum.tail(1), data.currency(x.id, "fund_total_assets"))
        row: dict[str, object] = {
            "kind": x.kind,
            "group": x.group,
            "id": x.id,
            "label": x.label,
            "start": s.index[0].date() if len(s) else None,
            "years": round(years, 1),
            "ter": float(ter) / 100 if ter else np.nan,
            "aum_eur": float(aum_eur.iloc[-1]) if aum_eur is not None and len(aum_eur) else np.nan,
            "cagr": float((1 + r).prod() ** (12 / len(r)) - 1) if enough else np.nan,
            "vol_annual": float(r.std() * np.sqrt(12)) if enough else np.nan,
            "months": len(r),
            "worst_month": float(r.min()) if enough else np.nan,
        }
        for k, b in ref.items():
            both = pd.concat([r, b], axis=1, join="inner").dropna()
            row[f"corr_{k}"] = (
                float(both.iloc[:, 0].corr(both.iloc[:, 1])) if len(both) >= MIN_MONTHS else np.nan
            )
        if x.kind == "research":
            row["status"] = "research only"
        elif years >= TD_YEARS:
            row["status"] = "enough history: review for a block"
        else:
            row["status"] = f"under {TD_YEARS:g} years"
        row["basis"] = basis
        rows.append(row)
    return pd.DataFrame(rows)
