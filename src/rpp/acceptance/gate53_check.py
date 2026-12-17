"""Event-by-event reconciliation of the ledger against the independent spreadsheet (§3.1).

Tolerances (Phase 4 specification §3.1), checked on every event date:
cash per currency ±0.01, units exact to 1e-8, per-lot EUR cost ±0.01, realised gain per lot
±0.01, withholding per payment ±0.01, EUR NAV ±0.01. Costs per event are also checked (±0.01).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from openpyxl import load_workbook

from rpp.acceptance.fixture53 import Fixture
from rpp.backtest.ledger import Contribution, FxOrder, LedgerResult, Trade

MONEY_TOL = 0.01
UNIT_TOL = 1e-8
# spreadsheet lot columns -> ledger lot ids
LOTS = {
    "W1": "FXW GY Equity#1",
    "W2": "FXW GY Equity#2",
    "W3": "FXW GY Equity#3",
    "B1": "FXB GY Equity#1",
    "S1": "FXS US Equity#1",
}
INSTRUMENT_LOTS = {
    "FXW GY Equity": ["W1", "W2", "W3"],
    "FXB GY Equity": ["B1"],
    "FXS US Equity": ["S1"],
}


@dataclass
class Check:
    portfolio: str
    date: date
    item: str
    expected: float
    actual: float
    tolerance: float

    @property
    def diff(self) -> float:
        return self.actual - self.expected

    @property
    def ok(self) -> bool:
        return abs(self.diff) <= self.tolerance

    def as_row(self) -> dict[str, Any]:
        return {**self.__dict__, "diff": self.diff, "ok": self.ok}


def read_sheet(path: Path, portfolio: str) -> pd.DataFrame:
    wb = load_workbook(path, data_only=True, read_only=True)
    try:
        rows = list(wb[portfolio].values)
    finally:
        wb.close()
    df = pd.DataFrame(rows[1:], columns=rows[0])
    if df["nav_eur"].isna().any():
        raise ValueError(f"{path.name}:{portfolio} has no cached values: recalculate it")
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def _sheet_orders(sheet: pd.DataFrame) -> list[tuple[date, str, float, float]]:
    out = []
    for r in sheet.itertuples(index=False):
        ev = str(r.event)
        if ev.startswith(("contribution", "fx")):
            out.append((r.date, ev.split()[0], float(r.units), 0.0))
        elif ev.startswith(("buy", "sell")):
            out.append((r.date, "trade", float(r.units), float(r.price)))
    return out


def _fixture_orders(fx: Fixture, portfolio: str) -> list[tuple[date, str, float, float]]:
    out: list[tuple[date, str, float, float]] = []
    for o in fx.orders(portfolio):
        if isinstance(o, Contribution):
            out.append((o.date, "contribution", o.amount, 0.0))
        elif isinstance(o, FxOrder):
            out.append((o.date, "fx", o.eur_amount, 0.0))
        elif isinstance(o, Trade):
            out.append((o.date, "trade", o.units, o.price))
    return out


def reconcile(fx: Fixture, portfolio: str, res: LedgerResult, sheet_path: Path) -> list[Check]:
    sheet = read_sheet(sheet_path, portfolio)
    if _sheet_orders(sheet) != _fixture_orders(fx, portfolio):
        raise ValueError(f"{portfolio}: spreadsheet orders differ from fixture.yaml")
    checks: list[Check] = []
    daily = res.daily.set_index("date")
    lots = res.lots
    eod = sheet.groupby("date").tail(1).set_index("date")
    held = {i.id for i in fx.held_instruments(portfolio)}

    def add(d: date, item: str, exp: float, act: float, tol: float = MONEY_TOL) -> None:
        checks.append(Check(portfolio, d, item, float(exp), float(act), tol))

    for d, row in eod.iterrows():
        led = daily.loc[d]
        add(d, "cash EUR", row["cash_EUR"], led["cash_EUR"])
        add(d, "cash USD", row["cash_USD"], led["cash_USD"])
        add(d, "NAV EUR", row["nav_eur"], led["nav_eur"])
        for inst, cols in INSTRUMENT_LOTS.items():
            if inst not in held:
                continue
            exp_units = sum(float(row[f"{c}_units"]) for c in cols)
            add(d, f"units {inst}", exp_units, led[f"units_{inst}"], UNIT_TOL)
        day_lots = lots[lots["date"] == d].set_index("lot_id") if not lots.empty else lots
        for col, lot_id in LOTS.items():
            if lot_id.split("#")[0] not in held:
                continue
            units = float(row[f"{col}_units"])
            act_units = float(day_lots.loc[lot_id, "units"]) if lot_id in day_lots.index else 0.0
            act_cost = float(day_lots.loc[lot_id, "cost_eur"]) if lot_id in day_lots.index else 0.0
            add(d, f"lot {lot_id} units", units, act_units, UNIT_TOL)
            add(d, f"lot {lot_id} cost EUR", row[f"{col}_cost_eur"] if units else 0.0, act_cost)

    # Per-event items: costs, realised gain per lot, withholding per payment.
    journal = res.journal
    trades = journal[journal["kind"].isin(["buy", "sell", "fx"])].reset_index(drop=True)
    sheet_fee_rows = sheet[sheet["event"].str.match(r"^(buy|sell|fx)")].reset_index(drop=True)
    if len(trades) != len(sheet_fee_rows):
        raise ValueError(f"{portfolio}: {len(trades)} ledger trades vs {len(sheet_fee_rows)} rows")
    for (_, t), (_, s) in zip(trades.iterrows(), sheet_fee_rows.iterrows(), strict=True):
        add(s["date"], f"costs: {s['event']}", s["fee"], t["fees"])
    for _, s in sheet[sheet["event"].str.startswith("sell")].iterrows():
        real = res.realised[(res.realised["date"] == s["date"])]
        for col in ("W1", "W2"):
            got = real[real["lot_id"] == LOTS[col]]["gain_eur"].sum()
            add(s["date"], f"realised gain {LOTS[col]}", s[f"{col}_gain_eur"], got)
        add(s["date"], "realised tax EUR (TAX-BASE)", 0.0, real["tax_eur"].sum())
    for _, s in sheet[sheet["event"].str.startswith("dividend payment")].iterrows():
        w = res.withholding[res.withholding["pay_date"] == s["date"]]
        w = w[w["lot_id"] == LOTS["S1"]]
        add(s["date"], f"withholding USD {LOTS['S1']}", s["wht_paid_usd"], w["withholding"].sum())
        add(
            s["date"],
            f"withholding EUR {LOTS['S1']}",
            s["wht_paid_eur"],
            w["withholding_eur"].sum(),
        )
    return checks


def checks_frame(checks: list[Check]) -> pd.DataFrame:
    return pd.DataFrame([c.as_row() for c in checks])


def checks_markdown(checks: list[Check]) -> str:
    df = checks_frame(checks)
    bad = df[~df["ok"]]
    lines = [
        f"Checks: {len(df)} · failed: {len(bad)}",
        "",
        "| Portfolio | Date | Item | Spreadsheet | Ledger | Diff | Tolerance | OK |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for r in df.itertuples(index=False):
        lines.append(
            f"| {r.portfolio} | {r.date} | {r.item} | {r.expected:,.8f} | {r.actual:,.8f} | "
            f"{r.diff:.2e} | {r.tolerance:g} | {'yes' if r.ok else '**NO**'} |"
        )
    return "\n".join(lines) + "\n"
