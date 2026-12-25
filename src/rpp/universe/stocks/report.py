"""Step 5.4b report: is the stock universe complete enough to test on?

The strongest check is to rebuild known indices from the downloaded companies: all members of an
index, weighted by size and renewed every quarter, must move like the published index. The
published ones are net of dividend tax and use only freely traded shares, so a small positive
return gap is expected and the weekly tracking error is what counts. The limits were set after
the first look at the data (bundle bq-20261224T094953Z-9a1a2359), as a guard for later bundles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rpp.config.models import Workspace
from rpp.data.pit import load_table
from rpp.universe.stocks.eligible import OK, StockRules, eligible, load_stock_tables, summary
from rpp.universe.stocks.returns import cap_weighted, weekly_returns_eur

WEEKS = 365.25 / 7
# name, member index (None = every company that could be held), published index, its currency,
# largest tracking error and largest return gap a year
REBUILDS: tuple[tuple[str, str | None, str, str, float, float], ...] = (
    ("S&P 500", "SPX Index", "SPTR500N Index", "USD", 0.01, 0.015),
    ("STOXX Europe 600 against MSCI Europe", "SXXP Index", "MSDEE15N Index", "EUR", 0.02, 0.015),
    ("Topix against MSCI Japan", "TPX Index", "NDDUJN Index", "USD", 0.04, 0.015),
    ("All companies that could be held, against MSCI World", None, "NDDUWI Index", "USD", 0.02,
     0.015),
)  # fmt: skip


@dataclass(frozen=True)
class StockReport:
    text: str
    passed: bool
    eligible: pd.DataFrame
    corrections: pd.DataFrame
    rebuilds: pd.DataFrame


def _published(px: pd.DataFrame, ticker: str, currency: str) -> pd.Series:
    def series(sid: str) -> pd.Series:
        s = px[(px["id"] == sid) & (px["field"] == "px_last")]
        s = s.sort_values("ingested_at", kind="stable").drop_duplicates("value_date", keep="last")
        return s.set_index(pd.to_datetime(s["value_date"]))["value"].sort_index()

    s = series(ticker)
    if currency == "USD":
        s = s / series("EURUSD Curncy").reindex(s.index, method="ffill")
    return s.resample("W-FRI").last().ffill().pct_change()


def compare(mine: pd.Series, other: pd.Series) -> dict[str, float]:
    j = pd.concat([mine, other], axis=1, join="inner").dropna().to_numpy(float)
    years = len(j) / WEEKS
    a, b = (np.prod(1 + j, axis=0) ** (1 / years) - 1).tolist()
    te = float(np.std(j[:, 0] - j[:, 1], ddof=1) * np.sqrt(WEEKS))
    return {"rebuilt": a, "published": b, "gap": a - b, "tracking_error": te,
            "correlation": float(np.corrcoef(j.T)[0, 1]), "years": years}  # fmt: skip


def build_stock_report(ws: Workspace, rules: StockRules) -> StockReport:
    tables = load_stock_tables(ws)
    prices = load_table(ws, "prices")
    if prices.empty:
        raise LookupError("no ETF bundle in this workspace: its indices are needed to compare")
    e = eligible(tables, rules)
    could = e[e["status"].eq(OK)]
    r = weekly_returns_eur(tables, rules.paid_after_collapse)

    rows = []
    for name, index, ticker, ccy, max_te, max_gap in REBUILDS:
        x = could if index is None else e[e["index"].eq(index) & ~e["status"].str.startswith("sec")]
        c = compare(cap_weighted(x, r.ret), _published(prices, ticker, ccy))
        ok = c["tracking_error"] <= max_te and abs(c["gap"]) <= max_gap
        rows.append({"check": name, **c, "limit": max_te, "ok": ok})
    rebuilds = pd.DataFrame(rows)
    today = set(could.loc[could["list_date"].eq(could["list_date"].max()), "id"])
    world = _published(prices, "NDDUWI Index", "USD")
    fair = compare(cap_weighted(could, r.ret, equal=True), world)
    kind = compare(cap_weighted(could[could["id"].isin(today)], r.ret, equal=True), world)

    s = summary(e)
    left = pd.crosstab(e["status"], e["region"])
    lines = [
        "# Stock universe (step 5.4b)", "",
        f"Bundle {tables['members']['bundle_id'].iloc[0]}: {e['id'].nunique():,} companies on "
        f"{len(s)} quarterly lists, {s.index.min().date()} to {s.index.max().date()}. "
        f"{could['id'].nunique():,} of them could be held at some time.", "",
        "## Rebuilt indices against the published ones (EUR, a year)", "",
        "| Check | Rebuilt | Published | Gap | Tracking error | Limit | Correlation | Result |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        *(f"| {x.check} | {x.rebuilt:.2%} | {x.published:.2%} | {x.gap:+.2%} | "
          f"{x.tracking_error:.2%} | {x.limit:.0%} | {x.correlation:.4f} | "
          f"{'PASS' if x.ok else 'FAIL'} |" for x in rebuilds.itertuples()), "",
        "## Why companies that disappeared must be included", "",
        "Equal amounts in every company that could be held, renewed every quarter:", "",
        f"- with the lists of the time: {fair['rebuilt']:.2%} a year",
        f"- with only the companies on the latest list: {kind['rebuilt']:.2%} a year", "",
        f"Picking from today's companies would flatter a backtest by about "
        f"{kind['rebuilt'] - fair['rebuilt']:.1%} a year.", "",
        "## Companies that could be held, at each year end", "",
        "| Date | " + " | ".join(s.columns) + " |", "|---|" + "---:|" * len(s.columns),
        *(f"| {d.date()} | " + " | ".join(f"{v:,}" for v in row) + " |"
          for d, row in zip(s.index, s.to_numpy(), strict=True) if d.month == 12), "",
        "## Entries on the lists, by reason", "",
        "| Status | " + " | ".join(left.columns) + " |", "|---|" + "---:|" * len(left.columns),
        *(f"| {k} | " + " | ".join(f"{v:,}" for v in row) + " |"
          for k, row in zip(left.index, left.to_numpy(), strict=True)), "",
        "## Corrections to weekly returns", "",
        "| Rule | Company | Week | Bloomberg | Used |", "|---|---|---|---:|---:|",
    ]  # fmt: skip
    names = tables["reference"].set_index("id")["name"]
    log = r.log[r.log["id"].isin(set(could["id"]))].assign(name=lambda d: d["id"].map(names))
    lines += [
        f"| {x.rule} | {x.name_} ({x.id}) | {x.date.date()} | {x.before:+.0%} | {x.used:+.0%} |"
        for x in log.rename(columns={"name": "name_"}).itertuples()
    ]
    return StockReport("\n".join(lines) + "\n", bool(rebuilds["ok"].all()), e, r.log, rebuilds)


def write_stock_report(rep: StockReport, out: Path) -> Path:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    rep.eligible.to_csv(out / "companies.csv", index=False)
    rep.corrections.to_csv(out / "corrections.csv", index=False)
    rep.rebuilds.to_csv(out / "rebuilds.csv", index=False)
    path = out / "stock_report.md"
    path.write_text(rep.text, encoding="utf-8")
    return path
