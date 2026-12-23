"""Embedded dividend-withholding drag of an equity fund, as a yearly fraction (M2-03 score input).

``drag = sum over countries of weight x dividend yield x rate withheld from the fund``.

* Weights: the fund's latest holdings snapshot, by the country of each share's listing.
* Rates: the ``withholding`` table of the tax config, column of the fund's domicile (Ireland,
  Luxembourg). Reclaims are not assumed.
* Yields: measured on the US-listed ETFs in the bundle over the last three years (dividends
  reinvested against price), one per region; a region without data uses the median of the others.

ASSUMPTIONS: listing country = country of the company (Chinese companies listed in Hong Kong count
as Hong Kong, US-listed foreign companies as US); synthetic funds suffer none (the swap pays the
index return the fund is measured on); bond, money-market and gold funds suffer none.

The tracking difference already contains this drag, so a fund's withholding counts twice in the
score: once there and once here. That is how M2-03 defines the score.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from rpp.tax.model import FUND_COLUMN, TaxConfig

if TYPE_CHECKING:
    from rpp.universe.etf.build import UniverseData
    from rpp.universe.etf.registry import Block

YIELD_YEARS = 3
# The estimate is not finer than this. Without rounding, differences of a thousandth of a percent
# between funds of the same index would take the whole weight of this input (min-max scoring).
ROUND_TO = 0.0005
# Bloomberg exchange code (composite) -> country
EXCHANGE_COUNTRY = {
    "AB": "SA", "AU": "AU", "AV": "AT", "BB": "BE", "BZ": "BR", "CB": "CO", "CH": "CN",
    "CI": "CL", "CN": "CA", "CP": "CZ", "DC": "DK", "EY": "EG", "FH": "FI", "FP": "FR",
    "GA": "GR", "GR": "DE", "HB": "HU", "HK": "HK", "ID": "IE", "IJ": "ID", "IM": "IT",
    "IN": "IN", "IT": "IL", "JP": "JP", "KK": "KW", "KS": "KR", "LN": "GB", "LX": "LU",
    "MK": "MY", "MM": "MX", "NA": "NL", "NO": "NO", "NZ": "NZ", "PL": "PT", "PM": "PH",
    "PW": "PL", "QD": "QA", "SJ": "ZA", "SM": "ES", "SP": "SG", "SS": "SE", "SW": "CH",
    "TB": "TH", "TI": "TR", "TT": "TW", "UH": "AE", "US": "US",
}  # fmt: skip
EUROPE = frozenset(
    {"AT", "BE", "CH", "DE", "DK", "ES", "FI", "FR", "GB", "IE", "IT", "LU", "NL", "NO", "PT", "SE"}
)
PACIFIC = frozenset(["AU", "HK", "NZ", "SG"])
REGION_ETF = {
    "US": "IVV US Equity", "EUROPE": "IEUR US Equity", "PACIFIC": "EPP US Equity",
    "EMERGING": "EEM US Equity",
}  # fmt: skip


def _region(country: str) -> str:
    if country == "US":
        return "US"
    if country in EUROPE:
        return "EUROPE"
    if country in PACIFIC:
        return "PACIFIC"
    return "OTHER" if country in ("JP", "CA", "IL") else "EMERGING"


def dividend_yields(data: UniverseData, as_of: pd.Timestamp) -> dict[str, float]:
    """Region -> yearly dividend yield over the last ``YIELD_YEARS``; ``OTHER`` is the median."""
    out = {}
    start = as_of - pd.DateOffset(years=YIELD_YEARS)
    for region, sid in REGION_ETF.items():
        both = pd.concat(
            [data.series(sid, "px_last"), data.series(sid, "tot_return_index_gross_dvds")],
            axis=1, join="inner", keys=["px", "tr"],
        ).dropna()  # fmt: skip
        both = both[(both.index >= start) & (both.index <= as_of)]
        years = (both.index[-1] - both.index[0]).days / 365.25 if len(both) > 1 else 0.0
        if years >= 1:
            g = both.iloc[-1] / both.iloc[0]
            out[region] = float((g["tr"] / g["px"]) ** (1 / years) - 1)
    if out:
        out["OTHER"] = float(np.median(list(out.values())))
    return out


def withholding_drag(
    block: Block,
    sid: str,
    data: UniverseData,
    as_of: pd.Timestamp,
    tax: TaxConfig,
    yields: dict[str, float],
) -> tuple[float, str]:
    """(drag, note). NaN when a physical equity fund has no usable holdings or yields."""
    if block.group == "fixed_income" or block.id == "RA_GOLD":
        return 0.0, ""
    if data.ref(sid, "replication_strategy") == "Derivative":
        return 0.0, "withholding: synthetic fund, none assumed"
    holder = FUND_COLUMN.get(data.ref(sid, "cntry_of_domicile") or "")
    if holder is None:
        return float("nan"), "withholding: fund domicile not Ireland or Luxembourg"
    h = data.holdings
    if h.empty or not yields:
        return float("nan"), "withholding: no holdings or dividend yields"
    when = pd.to_datetime(h["as_of_date"])
    mine = h[(h["fund"] == sid) & (when <= as_of) & h["security"].str.endswith(" Equity")]
    mine = mine[mine["weight"].fillna(0) > 0]
    if mine.empty:
        return float("nan"), "withholding: no equity holdings"
    mine = mine[pd.to_datetime(mine["as_of_date"]) == pd.to_datetime(mine["as_of_date"]).max()]
    code = mine["security"].str.split().str[-2]
    w = mine["weight"].groupby(code.map(EXCHANGE_COUNTRY).fillna("??")).sum()
    w = w / w.sum()
    drag = 0.0
    for country, share in w.items():
        rate, _ = tax.withholding_rate(str(country), holder)
        drag += share * rate * yields.get(_region(str(country)), yields["OTHER"])
    unknown = float(w[[c for c in w.index if c not in tax.withholding]].sum())
    note = f"withholding: {unknown:.0%} of weight at the default rate" if unknown > 0.02 else ""
    return round(float(drag) / ROUND_TO) * ROUND_TO, note
