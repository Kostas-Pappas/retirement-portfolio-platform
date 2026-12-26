"""A fake ``bql.Service`` for the stock download (layouts as in check 7, 2026-12-23)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

SPEC = """\
name: t
kind: stocks
start: '2004-09-01'
members_from: '2004-12-31'
end: '2006-03-31'
min_market_cap_eur: 1000000000
indices:
- {id: BIG Index, region: europe, required: true}
- {id: ASE Index, region: athens, required: true, keep_all: true}
- {id: NONE Index, region: pacific, required: false}
max_years_per_query: 1
max_ids_per_query: 3
max_ids_per_list_query: 4
accounts_probe: [BIG0 GY Equity]
"""
BIG = [f"BIG{i} GY Equity" for i in range(5)]
GONE = "BIG4 GY Equity"  # delisted 2005-08-10
SMALL, ATHENS = "SMALL LN Equity", "TINY GA Equity"
HOLIDAY = "2005-09-30"  # no list on this day


class _Item:
    def __init__(self, name: str, df: pd.DataFrame) -> None:
        self.name, self._df = name, df.set_index("ID")

    def df(self) -> pd.DataFrame:
        return self._df


class FakeStocks:
    """Answers the stock queries; ``poison`` ids fail every batch, ``stop_after`` breaks the line"""

    def __init__(self, poison: str | None = None, stop_after: int | None = None) -> None:
        self.poison, self.stop_after, self.asked = poison, stop_after, list[str]()

    def execute(self, query: str) -> list[_Item]:
        self.asked.append(query)
        if self.stop_after is not None and len(self.asked) > self.stop_after:
            raise KeyboardInterrupt
        m = re.match(r"get\((.*)\) for\((.*)\)$", query)
        assert m is not None
        item, uni = m.groups()
        if uni.startswith("members"):
            return self._members(uni)
        ids = re.findall(r"'([^']+)'", uni)
        if self.poison in ids and item.startswith("px_last"):
            raise RuntimeError("simulated bad id")
        rng = re.search(r"range\(([\d-]+),([\d-]+)\)", item)
        rows: dict[str, Any]
        if item.startswith("delistings"):
            rows = {"ID": ids, "EFFECTIVE_DATE": [d if i == GONE else pd.NaT for i in ids
                    for d in [pd.Timestamp("2005-08-11")]], item: "GY"}  # fmt: skip
            return [_Item(item, pd.DataFrame(rows))]
        if rng is None:
            value: Any = {"crncy()": "EUR", "fundamental_ticker()": ids}.get(item, "x")
            return [_Item(item, pd.DataFrame({"ID": ids, item: value}))]
        a, b = rng.groups()
        monthly = item.startswith("cur_mkt_cap")
        days = pd.date_range(a, b, freq="ME" if monthly else "B")
        parts = []
        for i in ids:
            d = days if i != GONE or monthly else days[days <= "2005-08-10"]
            v = np.arange(len(d)) + 100.0
            if monthly:
                v = np.full(len(d), 5e8 if i in (SMALL, ATHENS) else 5e9)
            parts.append(pd.DataFrame({"ID": i, "DATE": d, item: v}))
        return [_Item(item, pd.concat(parts, ignore_index=True))]

    @staticmethod
    def _members(uni: str) -> list[_Item]:
        m = re.search(r"'(\w+) Index',dates=([\d-]+)", uni)
        assert m is not None
        if m[1] == "NONE":
            raise IndexError("list index out of range")
        ids = [ATHENS] if m[1] == "ASE" else [*BIG, SMALL]
        if m[1] == "BIG" and m[2] >= "2005-09-01":
            ids.remove(GONE)
        if m[2] == HOLIDAY:
            ids = []
        return [_Item("id()", pd.DataFrame({"ID": ids, "DATE": pd.Timestamp(m[2]), "id()": ids}))]
