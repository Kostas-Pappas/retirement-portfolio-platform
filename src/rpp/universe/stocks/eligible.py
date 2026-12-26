"""Point-in-time stock universe (step 5.4b, decisions D-03 and D-06).

For every list date: the companies that were index members on that day, with what was known then
about their size and trading, and the reason why any of them could not be held. Companies that
were delisted later are included. Country and sector are today's values (Bloomberg gives no
history for delisted companies), which matters only for the country exclusions and for grouping.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from rpp.config.models import Workspace
from rpp.data.ingest.stocks import STOCKS_KIND
from rpp.storage.workspace import open_reader

OK = "ok"


@dataclass(frozen=True)
class SameCompany:
    """Lines of one business under different company names, from the day ``start`` on."""

    ids: tuple[str, ...]
    start: pd.Timestamp | None = None


@dataclass(frozen=True)
class StockRules:
    min_market_cap_eur: float
    position_eur: float
    adv_multiple: float
    adv_months: int
    exclude_countries: dict[str, tuple[str, ...]] = field(default_factory=dict)
    paid_after_collapse: tuple[str, ...] = ()
    total_loss: tuple[str, ...] = ()
    same_company: tuple[SameCompany, ...] = ()

    @property
    def min_traded_value_eur(self) -> float:
        return self.position_eur * self.adv_multiple


def load_stock_rules(path: Path) -> StockRules:
    d: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    exclude = {k: tuple(v) for k, v in (d.pop("exclude_countries", None) or {}).items()}
    paid = tuple(d.pop("paid_after_collapse", None) or ())
    lost = tuple(d.pop("total_loss", None) or ())
    same = tuple(
        SameCompany(tuple(x["ids"]), pd.Timestamp(x["from"]) if x.get("from") else None)
        for x in d.pop("same_company", None) or ()
    )
    rules = StockRules(**d, exclude_countries=exclude, paid_after_collapse=paid,
                       total_loss=lost, same_company=same)  # fmt: skip
    if both := set(paid) & set(lost):
        raise ValueError(f"{path}: paid out and a total loss at the same time: {sorted(both)}")
    listed = [i for s in same for i in s.ids]
    if len(set(listed)) != len(listed) or any(len(s.ids) < 2 for s in same):
        raise ValueError(f"{path}: same_company needs two or more ids each, and an id only once")
    if min(rules.min_market_cap_eur, rules.position_eur, rules.adv_multiple) < 0:
        raise ValueError(f"{path}: floors cannot be negative")
    if rules.adv_months < 1:
        raise ValueError(f"{path}: adv_months must be at least 1")
    return rules


def load_stock_tables(ws: Workspace) -> dict[str, pd.DataFrame]:
    """The tables of the stock bundle downloaded last, whatever the order of loading."""
    with open_reader(ws) as reader:
        runs = [r.run_id for r in reader.completed_runs(STOCKS_KIND)]
        if not runs:
            raise LookupError("no stock bundle in this workspace: run rpp ingest first")

        def downloaded(run_id: str) -> tuple[pd.Timestamp, str]:
            data = reader.open_completed(run_id, verify=False) / "data" / "reference.parquet"
            return pd.read_parquet(data, columns=["available_at"])["available_at"].max(), run_id

        folder = reader.open_completed(max(runs, key=downloaded))
    return {p.stem: pd.read_parquet(p) for p in sorted((folder / "data").glob("*.parquet"))}


def last_full_month(days: pd.Series) -> pd.Series:
    """The last month whose weekdays are all over at the close of each day."""
    return (pd.to_datetime(days) + pd.offsets.BDay(1)).dt.to_period("M") - 1


def average_traded_value(monthly: pd.DataFrame, dates: pd.Series, months: int) -> pd.DataFrame:
    """Average traded value per day over the last full ``months`` before each date.

    Columns list_date, id, traded_value_eur."""
    m = monthly.dropna(subset=["traded_value_eur"])
    out = []
    for d in sorted(pd.to_datetime(dates.unique())):
        full = last_full_month(pd.Series([d])).iloc[0]
        lo = (full - (months - 1)).start_time
        x = m[(m["month"] >= lo) & (m["month"] <= full.end_time)]
        total = (x["traded_value_eur"] * x["trading_days"]).groupby(x["id"]).sum()
        days = x["trading_days"].groupby(x["id"]).sum()
        v = (total / days).rename("traded_value_eur").rename_axis("id").reset_index()
        out.append(v.assign(list_date=d))
    if not out:
        return pd.DataFrame({"list_date": [], "id": [], "traded_value_eur": []})
    return pd.concat(out, ignore_index=True)


def eligible(tables: dict[str, pd.DataFrame], rules: StockRules) -> pd.DataFrame:
    """One row per list date and company, with ``status`` ``ok`` or the reason it is left out."""
    monthly, ref = tables["monthly"], tables["reference"]
    # A company in two indices is one candidate.
    m = tables["members"].sort_values(["list_date", "id", "index"])
    m = m.drop_duplicates(["list_date", "id"])[["list_date", "index", "region", "id"]]
    # The market value of the last month that had ended, or ended on the list date itself.
    m["month"] = last_full_month(m["list_date"]).dt.end_time.dt.normalize().astype("datetime64[ns]")
    m = m.merge(monthly[["id", "month", "market_cap_eur"]], on=["id", "month"], how="left")
    adv = average_traded_value(monthly, m["list_date"], rules.adv_months)
    adv["list_date"] = adv["list_date"].astype("datetime64[ns]")
    m = m.merge(adv, on=["list_date", "id"], how="left").drop(columns="month")
    keep = [c for c in ("name", "crncy", "cntry_of_risk", "sector", "fundamental_ticker")
            if c in ref.columns]  # fmt: skip
    m = m.merge(ref[["id", *keep]], on="id", how="left")

    status = pd.Series(OK, index=m.index)

    def leave_out(mask: pd.Series, why: str) -> None:
        status.loc[mask & status.eq(OK)] = why

    for index, countries in rules.exclude_countries.items():
        leave_out(m["index"].eq(index) & m["cntry_of_risk"].isin(countries), "country")
    leave_out(m["market_cap_eur"].isna(), "no market value")
    leave_out(m["market_cap_eur"] < rules.min_market_cap_eur, "too small")
    leave_out(m["traded_value_eur"].isna(), "no traded value")
    leave_out(m["traded_value_eur"] < rules.min_traded_value_eur, "too little traded")
    leave_out(~m["id"].isin(set(tables["weekly"]["id"])), "no prices")
    m["status"] = status
    m["status"] = m["status"].mask(_second_listing(m, rules.same_company), "second share class")
    return m.sort_values(["list_date", "id"]).reset_index(drop=True)


def _second_listing(m: pd.DataFrame, same: Iterable[SameCompany] = ()) -> pd.Series:
    """Share classes and second listings of a company already in the list, less traded."""
    company = m["id"].copy()
    if "fundamental_ticker" in m.columns:
        company = m["fundamental_ticker"].fillna(company)
    for s in same:
        one = m["id"].isin(s.ids)
        if s.start is not None:
            one &= m["list_date"] >= s.start
        company = company.mask(one, s.ids[0])
    ok = m[m["status"].eq(OK)].assign(company=company)
    ok = ok.sort_values(["traded_value_eur", "id"], ascending=[False, True], kind="stable")
    second = ok.duplicated(["list_date", "company"])
    return second.reindex(m.index, fill_value=False)


def summary(e: pd.DataFrame) -> pd.DataFrame:
    """Companies per list date and region that could be held, and how many were left out."""
    ok = e[e["status"].eq(OK)]
    out = ok.pivot_table(index="list_date", columns="region", values="id", aggfunc="count")
    out = out.reindex(sorted(e["list_date"].unique())).fillna(0).astype(int)
    out["could be held"] = out.sum(axis=1)
    out["members"] = e.groupby("list_date").size()
    return out
