"""A fake ``bql.Service`` for tests: answers the downloader's string queries with synthetic data.

Response layout follows what real BQuant returned for PK's first bundle (2026-12-16): an ``ID``
index, ``DATE`` and ``CURRENCY`` metadata columns, and a value column named after the full item
text (e.g. ``px_last(dates=range(...),fill=NA,ca_adj=RAW)``). Corporate-action queries return
one all-empty placeholder row per security without events.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

SPEC_YAML = """\
name: test
start: 2023-01-02
end: 2023-12-29
price_ca_adj: RAW
securities:
  - {id: "EUNL GY Equity", role: etf_listing, expected_isin: IE00B4L5Y983, expected_currency: EUR}
  - {id: "IWDA LN Equity", role: etf_listing, expected_isin: IE00B4L5Y983, expected_currency: USD}
  - {id: "NDDUWI Index", role: index, expected_currency: USD}
  - {id: "EURUSD Curncy", role: fx}
  - {id: "ESTRON Index", role: rate}
  - {id: "CPTFEMU Index", role: macro}
"""

DIV_COLS = [
    "EX_DATE", "DATE", "PAY_DATE", "FREQUENCY", "DECLARED_DATE", "TYPE", "CURRENCY",
    "NET_GROSS", "ACT_EST_DEC", "STATUS", "RECORD_DATE",
]  # fmt: skip
SPLIT_COLS = ["DATE", "EFFECTIVE_DATE", "ANNOUNCED_DATE"]


def dividend_rows(sid: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Real-layout dividends() rows; each dict sets EX_DATE, DECLARED_DATE, amount, ..."""
    full = [{**dict.fromkeys(DIV_COLS), "dividends": None, **r} for r in rows]
    return pd.DataFrame(full, index=pd.Index([sid] * len(rows), name="ID"))


def split_rows(sid: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    full = [{**dict.fromkeys(SPLIT_COLS), "stock_splits": None, **r} for r in rows]
    return pd.DataFrame(full, index=pd.Index([sid] * len(rows), name="ID"))


def holdings_rows(fund: str, d: str) -> pd.DataFrame:
    """Real-layout holdings (PK's probe 2026-12-21): WEIGHTS in percent summing to 100, a cash
    line, a short futures line with a negative weight, and one security listed twice."""
    secs = ["AAPL US Equity", "MSFT US Equity", "NESN SW Equity", "MSFT US Equity",
            "EUR Curncy", "ESZ6 Index"]  # fmt: skip
    w = [40.0, 30.0, 20.0, 5.0, 6.0, -1.0]
    n = len(secs)
    return pd.DataFrame(
        {
            "SOURCE": ["ETF"] * n,
            "POSITION_TYPE": ["L", "L", "L", "L", "L", "S"],
            "REPORT_DATE": [pd.Timestamp(d) - pd.Timedelta(days=3)] * n,
            "POSITION": [100.0, 50.0, 80.0, 10.0, 1e6, -2.0],
            "POSITION_CHANGE": [0.0] * n,
            "WEIGHTS": w,
            "CURRENCY": ["EUR"] * n,
            "REPORTED_MKT_VAL": [x * 1e4 for x in w],
            "DATE": [pd.Timestamp(d)] * n,
            "ORIG_IDS": [fund] * n,
            "id()": secs,
        },
        index=pd.Index(secs, name="ID"),
    )


CCY = {
    "EUNL GY Equity": "EUR",
    "IWDA NA Equity": "EUR",
    "IWDA LN Equity": "USD",
    "NDDUWI Index": "USD",
    "EURUSD Curncy": "USD",
    "ESTRON Index": "EUR",
    "CPTFEMU Index": "EUR",
}


@dataclass
class Item:
    name: str
    frame: pd.DataFrame

    def df(self) -> pd.DataFrame:
        return self.frame


@dataclass
class FakeBql:
    """Synthetic market. ``tweak`` lets a test edit any response before it is returned."""

    seed: int = 0
    tweak: Callable[[str, pd.DataFrame], pd.DataFrame] | None = None
    fail: set[str] = field(default_factory=set)
    isin: str = "IE00B4L5Y983"
    queries: list[str] = field(default_factory=list)
    no_holdings: set[str] = field(default_factory=set)  # snapshot dates with no response

    def execute(self, query: str) -> list[Item]:
        self.queries.append(query)
        h = re.match(r"get\(id\(\)\) for\(holdings\('([^']+)',dates=([\d-]+)\)\)$", query)
        if h:
            if "holdings" in self.fail:
                raise RuntimeError("simulated BQL error for holdings")
            if h.group(2) in self.no_holdings:  # Bloomberg answers with no response item
                return []
            df = holdings_rows(h.group(1), h.group(2))
            if self.tweak is not None:
                df = self.tweak("holdings", df)
            return [Item("id()", df)]
        m = re.match(r"get\((\w+)\((.*)\)\) for\(\[(.*)\]\)$", query)
        assert m, query
        item, args, ids_s = m.groups()
        ids = re.findall(r"'([^']+)'", ids_s)
        if item in self.fail:
            raise RuntimeError(f"simulated BQL error for {item}")
        name = f"{item}({args})"
        df = self._frame(item, args, ids).rename(columns={item: name})
        if self.tweak is not None:
            df = self.tweak(item, df.rename(columns={name: item})).rename(columns={item: name})
        return [Item(name, df)]

    def _frame(self, item: str, args: str, ids: list[str]) -> pd.DataFrame:
        static: dict[str, Callable[[str], Any]] = {
            "name": lambda i: f"Name of {i}",
            "crncy": lambda i: CCY.get(i),
            "security_typ": lambda i: "ETP" if "Equity" in i else "Index",
            "id_isin": lambda i: self.isin,
            "exch_code": lambda i: i.split()[1],
            "fund_expense_ratio": lambda i: 0.2,
            "fund_euro_direct_ucits": lambda i: "Y",
            "fund_incept_dt": lambda i: pd.Timestamp("2009-09-25"),
            "replication_strategy": lambda i: "Optimized",
            "fund_domicile_typ": lambda i: "Ireland",
            "cntry_of_domicile": lambda i: "IE",
            "fund_benchmark_prim": lambda i: "NDDUWI",
        }
        if item in static:
            return pd.DataFrame(
                {item: [static[item](i) for i in ids]}, index=pd.Index(ids, name="ID")
            )
        if item in ("dividends", "stock_splits"):
            cols = DIV_COLS if item == "dividends" else SPLIT_COLS
            return pd.DataFrame(
                {c: [None] * len(ids) for c in [*cols, item]}, index=pd.Index(ids, name="ID")
            )
        lo, hi = re.search(r"range\(([\d-]+),([\d-]+)\)", args).groups()  # type: ignore[union-attr]
        rows = []
        for k, i in enumerate(ids):
            if i not in CCY:  # unknown ticker: Bloomberg returns nothing for it
                continue
            monthly = i == "CPTFEMU Index" or item == "fund_total_assets"
            dates = pd.date_range(lo, hi, freq="ME" if monthly else "B")
            rows.append(self._series(item, i, k, dates))
        return pd.concat(rows)

    def _series(self, item: str, sid: str, k: int, dates: pd.DatetimeIndex) -> pd.DataFrame:
        # One fixed path per security from 2000, sliced to the request: a split (chunked)
        # download sees the same market as a single query.
        monthly = dates.freqstr == "ME"
        full = pd.date_range("2000-01-03", dates.max(), freq="ME" if monthly else "B")
        rng = np.random.default_rng(self.seed + sum(map(ord, sid)))
        n = len(full)
        if sid == "ESTRON Index":
            base = 3.0 + 0.2 * np.sin(np.arange(n) / 50.0)
        elif sid == "CPTFEMU Index":
            base = 120 * np.cumprod(1 + rng.normal(0.002, 0.001, n))
        else:
            start = {"EURUSD Curncy": 1.08, "NDDUWI Index": 9000.0}.get(sid, 80.0)
            base = start * np.exp(np.cumsum(rng.normal(0, 0.008, n)))
        if item == "px_bid":
            values = base * 0.9995
        elif item == "px_ask":
            values = base * 1.0005
        elif item == "px_volume":
            values = rng.integers(1_000, 100_000, n).astype(float)
        elif item == "tot_return_index_gross_dvds":
            # Like Bloomberg: the TR index restarts at the price on the request's first day.
            tr = base * np.exp(0.00005 * np.arange(n))
            first = full.get_indexer([dates[0]])[0]
            values = tr / tr[first] * base[first]
        elif item == "fund_net_asset_val":
            values = base * np.exp(0.00005 * np.arange(n))  # accumulating: NAV grows like TR
        elif item == "fund_total_assets":
            values = np.full(n, 70_000.0)
        elif item == "eco_release_dt":
            return pd.DataFrame(
                {"DATE": dates, item: (dates + pd.Timedelta(days=17)).strftime("%Y-%m-%d")},
                index=pd.Index([sid] * len(dates), name="ID"),
            )
        else:
            values = base
        sl = full.get_indexer(dates)
        return pd.DataFrame(
            {"DATE": dates, "CURRENCY": CCY[sid], item: np.asarray(values)[sl]},
            index=pd.Index([sid] * len(dates), name="ID"),
        )
