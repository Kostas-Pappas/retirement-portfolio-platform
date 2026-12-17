"""Step 5.3 acceptance fixture: instruments, orders, corporate actions and a test bundle.

The test bundle goes through the real downloader with a fixture BQL service that answers in
the real BQL response layouts, so the acceptance test exercises download -> bundle -> ingest
-> point-in-time store -> ledger, exactly as real Bloomberg data does.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from rpp.backtest.ledger import Contribution, FxOrder, Instrument, Order, Trade
from rpp.costs.ibkr import CostSchedule
from rpp.data.bquant.downloader import DownloadSpec, run_download

DIV_COLS = [
    "EX_DATE", "DATE", "PAY_DATE", "FREQUENCY", "DECLARED_DATE", "TYPE", "CURRENCY",
    "NET_GROSS", "ACT_EST_DEC", "STATUS", "RECORD_DATE",
]  # fmt: skip
SPLIT_COLS = ["DATE", "EFFECTIVE_DATE", "ANNOUNCED_DATE"]


def fixture_dir() -> Path:
    return Path(str(resources.files("rpp.acceptance") / "gate53"))


@dataclass
class Fixture:
    raw: dict[str, Any]
    market: pd.DataFrame  # date, id, px_last
    root: Path

    @classmethod
    def load(cls, root: Path | None = None) -> Fixture:
        root = root or fixture_dir()
        raw = yaml.safe_load((root / "fixture.yaml").read_text(encoding="utf-8"))
        market = pd.read_csv(root / "market.csv", parse_dates=["date"])
        return cls(raw=raw, market=market, root=root)

    @property
    def start(self) -> date:
        return _d(self.raw["start"])

    @property
    def end(self) -> date:
        return _d(self.raw["end"])

    @property
    def fx_id(self) -> str:
        return str(self.raw["fx"])

    def costs(self) -> CostSchedule:
        return CostSchedule.from_yaml(self.root / self.raw["cost_schedule"])

    def instruments(self) -> list[Instrument]:
        return [
            Instrument(
                id=i["id"],
                currency=i["currency"],
                market=i["market"],
                withholding_rate=float(i.get("withholding_rate", 0.0)),
                label=i.get("label", ""),
            )
            for i in self.raw["instruments"]
        ]

    def portfolios(self) -> list[str]:
        return list(self.raw["portfolios"])

    def orders(self, portfolio: str) -> list[Order]:
        out: list[Order] = []
        for o in self.raw["portfolios"][portfolio]["orders"]:
            d = _d(o["date"])
            if "contribution" in o:
                c = o["contribution"]
                out.append(Contribution(d, c["currency"], float(c["amount"])))
            elif "fx" in o:
                out.append(FxOrder(d, float(o["fx"]["eur_amount"])))
            elif "trade" in o:
                t = o["trade"]
                out.append(Trade(d, t["id"], float(t["units"]), float(t["price"])))
            else:
                raise ValueError(f"unknown order {o}")
        return out

    def held_instruments(self, portfolio: str) -> list[Instrument]:
        ids = {o.instrument for o in self.orders(portfolio) if isinstance(o, Trade)}
        return [i for i in self.instruments() if i.id in ids]

    def spec_yaml(self) -> str:
        secs = [
            {
                "id": i["id"],
                "role": i["role"],
                "expected_isin": i["isin"],
                "expected_currency": i["currency"],
                "expected_name_contains": "fixture",
            }
            for i in self.raw["instruments"]
        ]
        secs.append({"id": self.fx_id, "role": "fx"})
        return yaml.safe_dump(
            {
                "name": "gate53-fixture",
                "start": self.start.isoformat(),
                "end": self.end.isoformat(),
                "price_ca_adj": "RAW",
                "securities": secs,
            },
            sort_keys=False,
        )

    def build_bundle(self, out_dir: Path, *, late: bool = False) -> Path:
        """Download the fixture through the real downloader; ``late`` adds the late dividend."""
        spec = DownloadSpec.from_yaml_text(self.spec_yaml())
        bq = FixtureBql(self, late=late)
        return run_download(bq, spec, out_dir, log=lambda _m: None)


def _security_typ(inst: dict[str, Any] | None) -> str:
    if inst is None:
        return "CROSS"
    return "Common Stock" if inst.get("role") == "stock" else "ETP"


def _d(v: Any) -> date:
    return v if isinstance(v, date) else date.fromisoformat(str(v))


@dataclass
class _Item:
    name: str
    frame: pd.DataFrame

    def df(self) -> pd.DataFrame:
        return self.frame


@dataclass
class FixtureBql:
    """Answers the downloader's BQL string queries from the fixture, in the real layouts."""

    fx: Fixture
    late: bool = False
    queries: list[str] = field(default_factory=list)

    def execute(self, query: str) -> list[_Item]:
        self.queries.append(query)
        m = re.match(r"get\((\w+)\((.*)\)\) for\(\[(.*)\]\)$", query)
        if not m:
            raise ValueError(f"unexpected query {query}")
        item, args, ids_s = m.groups()
        ids = re.findall(r"'([^']+)'", ids_s)
        name = f"{item}({args})"
        return [_Item(name, self._frame(item, ids).rename(columns={item: name}))]

    def _frame(self, item: str, ids: list[str]) -> pd.DataFrame:
        inst = {i["id"]: i for i in self.fx.raw["instruments"]}
        idx = pd.Index(ids, name="ID")
        static: dict[str, Any] = {
            "name": lambda i: f"{inst[i]['label']}" if i in inst else "EUR-USD X-RATE",
            "crncy": lambda i: inst[i]["currency"] if i in inst else "USD",
            "security_typ": lambda i: _security_typ(inst.get(i)),
            "id_isin": lambda i: inst[i]["isin"],
            "exch_code": lambda i: i.split()[1],
            "fund_expense_ratio": lambda i: 0.2,
            "fund_euro_direct_ucits": lambda i: "Y",
            "fund_incept_dt": lambda i: pd.Timestamp("2009-09-25"),
            "replication_strategy": lambda i: "Physical",
            "fund_domicile_typ": lambda i: "Ireland",
            "cntry_of_domicile": lambda i: "IE",
        }
        if item in static:
            return pd.DataFrame({item: [static[item](i) for i in ids]}, index=idx)
        if item == "dividends":
            rows = list(self.fx.raw.get("dividends") or [])
            if self.late:
                rows += list(self.fx.raw.get("late_dividends") or [])
            return self._events(ids, rows, DIV_COLS, item, self._div_row)
        if item == "stock_splits":
            return self._events(
                ids, self.fx.raw.get("splits") or [], SPLIT_COLS, item, self._split_row
            )
        mk = self.fx.market[self.fx.market["id"].isin(ids)]
        if item == "fund_total_assets":
            mk = mk[mk["date"].dt.is_month_end | (mk["date"] == mk["date"].max())]
        values = {
            "px_last": mk["px_last"],
            "px_bid": (mk["px_last"] * 0.9995).round(4),
            "px_ask": (mk["px_last"] * 1.0005).round(4),
            "px_volume": pd.Series(10_000.0, index=mk.index),
            "tot_return_index_gross_dvds": mk["px_last"],
            "fund_total_assets": pd.Series(5_000.0, index=mk.index),
        }[item]
        ccy = mk["id"].map(lambda i: inst[i]["currency"] if i in inst else "USD")
        out = pd.DataFrame({"DATE": mk["date"].to_numpy(), item: values.to_numpy()})
        if item != "px_volume" and item != "tot_return_index_gross_dvds":
            out.insert(1, "CURRENCY", ccy.to_numpy())
        out.index = pd.Index(mk["id"].to_numpy(), name="ID")
        return out

    @staticmethod
    def _div_row(r: dict[str, Any]) -> dict[str, Any]:
        T = pd.Timestamp
        return {
            "EX_DATE": T(r["ex_date"]), "DATE": T(r["declared_date"]), "PAY_DATE": T(r["pay_date"]),
            "FREQUENCY": "Quarter", "DECLARED_DATE": T(r["declared_date"]), "TYPE": r["type"],
            "CURRENCY": r["currency"], "NET_GROSS": "Gross", "ACT_EST_DEC": "Actual",
            "STATUS": "F", "RECORD_DATE": T(r["ex_date"]), "dividends": float(r["amount"]),
        }  # fmt: skip

    @staticmethod
    def _split_row(r: dict[str, Any]) -> dict[str, Any]:
        T = pd.Timestamp
        return {
            "DATE": T(r["announced_date"]), "EFFECTIVE_DATE": T(r["effective_date"]),
            "ANNOUNCED_DATE": T(r["announced_date"]), "stock_splits": float(r["ratio"]),
        }  # fmt: skip

    @staticmethod
    def _events(
        ids: list[str], rows: list[dict[str, Any]], cols: list[str], item: str, conv: Any
    ) -> pd.DataFrame:
        recs, index = [], []
        for i in ids:
            mine = [conv(r) for r in rows if r["id"] == i]
            if not mine:  # BQL returns one all-null placeholder row for "no events"
                mine = [dict.fromkeys([*cols, item])]
            recs += mine
            index += [i] * len(mine)
        return pd.DataFrame(recs, columns=[*cols, item], index=pd.Index(index, name="ID"))
