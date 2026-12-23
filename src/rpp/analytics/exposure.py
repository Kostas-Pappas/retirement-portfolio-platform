"""What a portfolio holds behind its funds: companies, countries and currencies (step 5.6).

* Weights: each fund's latest holdings snapshot up to the date, times the fund's target weight.
* Country = country of the share's listing, as in :mod:`rpp.universe.etf.withholding`; for bonds the
  block's own region is enough, so they are not broken down.
* Currency of a share = the currency of its listing country. Bond blocks are EUR or hedged to EUR,
  except an unhedged one, which is USD. Gold has no currency of its own: shown as "Gold".
* Sectors are not in the downloaded data, so they are not shown.
* A share class counts on its own (Alphabet A and C are two lines), so company weights are slightly
  understated.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from rpp.portfolio.definitions import Portfolio
from rpp.universe.etf.registry import Block
from rpp.universe.etf.withholding import EXCHANGE_COUNTRY

EURO = frozenset({"AT", "BE", "DE", "ES", "FI", "FR", "GR", "IE", "IT", "LU", "NL", "PT"})
CURRENCY = {
    "US": "USD", "JP": "JPY", "GB": "GBP", "CH": "CHF", "CA": "CAD", "AU": "AUD", "SE": "SEK",
    "DK": "DKK", "NO": "NOK", "HK": "HKD", "SG": "SGD", "CN": "CNY", "TW": "TWD", "KR": "KRW",
    "IN": "INR", "BR": "BRL", "ZA": "ZAR", "SA": "SAR", "MX": "MXN", "IL": "ILS", "NZ": "NZD",
}  # fmt: skip
UNKNOWN = "other"


def currency_of(country: str) -> str:
    return "EUR" if country in EURO else CURRENCY.get(country, UNKNOWN)


def look_through(
    portfolio: Portfolio,
    blocks: Mapping[str, Block],
    listings: Mapping[str, str],
    holdings: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """One row per share (summed over funds) and one per non-share block: ``name``, ``country``,
    ``currency``, ``weight`` in the portfolio and ``equity`` (True for shares). Shares without a
    usable snapshot stay one line for their block, with country ``other``."""
    rows = []
    for b, w in portfolio.weights.items():
        block = blocks[b]
        if block.group == "equity" or b == "RA_GLOBAL_REITS":
            h = _snapshot(holdings, listings[b], as_of)
            if h.empty:
                rows.append((b, UNKNOWN, UNKNOWN, w, True))
                continue
            share = h["weight"] / h["weight"].sum() * w
            code = h["security"].str.split().str[-2]
            country = code.map(EXCHANGE_COUNTRY).fillna(UNKNOWN)
            rows += [
                (s, c, currency_of(c), x, True)
                for s, c, x in zip(h["security"], country, share, strict=True)
            ]
        elif b == "RA_GOLD":
            rows.append((b, "", "Gold", w, False))
        else:
            rows.append((b, "", "USD" if "UNHEDGED" in b else "EUR", w, False))
    df = pd.DataFrame(rows, columns=["name", "country", "currency", "weight", "equity"])
    keys = ["name", "country", "currency", "equity"]
    out = df.groupby(keys, as_index=False)["weight"].sum()
    return out.sort_values("weight", ascending=False, ignore_index=True)


def _snapshot(holdings: pd.DataFrame, fund: str, as_of: pd.Timestamp) -> pd.DataFrame:
    if holdings.empty:
        return holdings
    when = pd.to_datetime(holdings["as_of_date"])
    mine = holdings[
        (holdings["fund"] == fund)
        & (when <= as_of)
        & holdings["security"].str.endswith(" Equity")
        & (holdings["weight"].fillna(0) > 0)
    ]
    return mine[pd.to_datetime(mine["as_of_date"]) == pd.to_datetime(mine["as_of_date"]).max()]


def concentration(exposure: pd.DataFrame) -> dict[str, float]:
    """Within the shares: the largest name and ten largest (as part of the whole portfolio), the
    Herfindahl index and the number of equal positions with the same index."""
    e = exposure[exposure["equity"]]
    if e.empty:
        return {"largest": 0.0, "top10": 0.0, "hhi_equity": float("nan"),
                "effective_names": float("nan")}  # fmt: skip
    w = e["weight"] / e["weight"].sum()
    hhi = float((w**2).sum())
    return {"largest": float(e["weight"].max()), "top10": float(e["weight"].nlargest(10).sum()),
            "hhi_equity": hhi, "effective_names": 1 / hhi}  # fmt: skip
