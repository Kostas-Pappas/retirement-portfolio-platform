"""Build the independent spreadsheet model for the step 5.3 gate (ledger_fixture.xlsx).

This is deliberately NOT generated from the ledger code: every event row is written out by
hand below as Excel formulas over an Inputs sheet (IBKR fee parameters) and a Prices sheet
(fixture closes on event dates). Open the file in Excel to audit or recalculate it.

The file is recalculated with LibreOffice so the committed copy carries cached values, which
the reconciliation test reads (rpp.acceptance.gate53_check).

Run: uv run python tools/build_gate53_spreadsheet.py   (needs LibreOffice's `soffice`)
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import yaml
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.workbook.defined_name import DefinedName

ROOT = Path(__file__).resolve().parents[1] / "src/rpp/acceptance/gate53"
OUT = ROOT / "ledger_fixture.xlsx"
W, B, S = "FXW GY Equity", "FXB GY Equity", "FXS US Equity"


def inputs_sheet(wb: Workbook) -> None:
    fees = yaml.safe_load((ROOT / "ibkr.yaml").read_text())
    ws = wb.active
    ws.title = "Inputs"
    rows = [
        ("EU_RATE", fees["stock_eu"]["rate"], "Xetra tiered: share of trade value"),
        ("EU_MIN", fees["stock_eu"]["min_per_order"], "Xetra tiered minimum, EUR"),
        ("EU_MAX", fees["stock_eu"]["max_per_order"], "Xetra tiered maximum, EUR"),
        ("US_PER_SHARE", fees["stock_us"]["per_share"], "US tiered, USD per share"),
        ("US_MIN", fees["stock_us"]["min_per_order"], "US tiered minimum, USD"),
        ("US_MAXPCT", fees["stock_us"]["max_pct_of_value"], "US tiered cap, share of value"),
        ("US_CLEAR", fees["stock_us"]["clearing_per_share"], "NSCC/DTC per share"),
        ("US_CAT", fees["stock_us"]["cat_per_share"], "FINRA CAT per share"),
        ("US_EXCH", fees["stock_us"]["exchange_fee_per_share"], "exchange fee per share"),
        ("FX_RATE", fees["fx"]["rate"], "FX commission, share of USD value"),
        ("FX_MIN", fees["fx"]["min_usd"], "FX minimum, USD (charged in EUR)"),
        ("WHT", 0.15, "US source withholding on FXS dividends"),
        ("DIV_PER_SHARE", 0.80, "FXS gross dividend per (pre-split) share, ex 2025-02-07"),
        ("SPLIT", 2.0, "FXS split ratio, effective 2025-02-18"),
    ]
    ws.append(["name", "value", "meaning"])
    for i, (name, value, meaning) in enumerate(rows, start=2):
        ws.append([name, value, meaning])
        wb.defined_names[name] = DefinedName(name, attr_text=f"Inputs!$B${i}")
    ws["A1"].font = ws["B1"].font = ws["C1"].font = Font(bold=True)


def prices_sheet(wb: Workbook) -> None:
    """Every fixture day. Column F carries FXS's last close over US holidays (blank in D)."""
    mk = pd.read_csv(ROOT / "market.csv").pivot(index="date", columns="id", values="px_last")
    ws = wb.create_sheet("Prices")
    ws.append(["date", W, B, f"{S} (raw)", "EURUSD Curncy", f"{S} (last close)"])
    for n, (d, day) in enumerate(mk.iterrows(), start=2):
        s_raw = None if pd.isna(day[S]) else float(day[S])
        carried = f'=IF(D{n}="",F{n - 1},D{n})'
        ws.append([d, float(day[W]), float(day[B]), s_raw, float(day["EURUSD Curncy"]), carried])


# Columns of a portfolio sheet. Prices are looked up from the Prices sheet by date.
COLS = [
    "date", "event", "units", "price", "eurusd", "close_W", "close_B", "close_S", "fee",
    "cash_EUR", "cash_USD", "W1_units", "W1_cost_eur", "W2_units", "W2_cost_eur",
    "W3_units", "W3_cost_eur", "B1_units", "B1_cost_eur", "S1_units", "S1_cost_eur",
    "rec_gross_usd", "rec_wht_usd", "W1_gain_eur", "W2_gain_eur", "wht_paid_usd",
    "wht_paid_eur", "nav_eur",
]  # fmt: skip
C = {
    name: (chr(ord("A") + i) if i < 26 else "A" + chr(ord("A") + i - 26))
    for i, name in enumerate(COLS)
}
STATE = [
    "cash_EUR", "cash_USD", "W1_units", "W1_cost_eur", "W2_units", "W2_cost_eur", "W3_units",
    "W3_cost_eur", "B1_units", "B1_cost_eur", "S1_units", "S1_cost_eur", "rec_gross_usd",
    "rec_wht_usd",
]  # fmt: skip


def portfolio_sheet(wb: Workbook, title: str, events: list[tuple[str, str, float, float]]) -> None:
    ws = wb.create_sheet(title)
    ws.append(COLS)
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for n, (d, ev, units, price) in enumerate(events, start=2):
        p = n - 1  # previous row

        def c(name: str, row: int = n) -> str:
            return f"{C[name]}{row}"

        def prev(name: str, p: int = p) -> str:
            return "0" if p == 1 else c(name, p)

        f: dict[str, object] = {"date": d, "event": ev, "units": units, "price": price}
        look = "INDEX(Prices!{col}:{col},MATCH({d},Prices!A:A,0))"
        f["eurusd"] = "=" + look.format(col="E", d=c("date"))
        f["close_W"] = "=" + look.format(col="B", d=c("date"))
        f["close_B"] = "=" + look.format(col="C", d=c("date"))
        f["close_S"] = "=" + look.format(col="F", d=c("date"))  # last close (US holidays)
        f["fee"] = 0
        for s in STATE:
            f[s] = f"={prev(s)}"
        f["W1_gain_eur"] = 0
        f["W2_gain_eur"] = 0
        f["wht_paid_usd"] = 0
        f["wht_paid_eur"] = 0
        u, pr, fx = c("units"), c("price"), c("eurusd")
        val = f"{u}*{pr}"
        eu_fee = f"MIN(MAX(ABS({val})*EU_RATE,EU_MIN),EU_MAX)"
        if ev == "contribution EUR":
            f["cash_EUR"] = f"={prev('cash_EUR')}+{u}"
        elif ev in ("buy W lot1", "buy W lot2", "buy W lot3", "buy B lot1"):
            lot = {"buy W lot1": "W1", "buy W lot2": "W2", "buy W lot3": "W3", "buy B lot1": "B1"}[
                ev
            ]
            f["fee"] = f"={eu_fee}"
            f["cash_EUR"] = f"={prev('cash_EUR')}-{val}-{c('fee')}"
            f[f"{lot}_units"] = f"={u}"
            f[f"{lot}_cost_eur"] = f"={val}+{c('fee')}"
        elif ev == "fx EUR->USD":
            # units = EUR amount converted; commission 0.2bp of the USD value, min USD 2, in EUR
            f["fee"] = f"=MAX({u}*{fx}*FX_RATE,FX_MIN)/{fx}"
            f["cash_EUR"] = f"={prev('cash_EUR')}-{u}-{c('fee')}"
            f["cash_USD"] = f"={prev('cash_USD')}+{u}*{fx}"
        elif ev == "buy S lot1":
            f["fee"] = (
                f"=MIN(MAX({u}*US_PER_SHARE,US_MIN),{val}*US_MAXPCT)+{u}*(US_CLEAR+US_CAT+US_EXCH)"
            )
            f["cash_USD"] = f"={prev('cash_USD')}-{val}-{c('fee')}"
            f["S1_units"] = f"={u}"
            f["S1_cost_eur"] = f"=({val}+{c('fee')})/{fx}"
        elif ev == "dividend ex-date S":
            # entitlement on units held at the prior close (no trades in S since 2025-01-06)
            f["rec_gross_usd"] = f"={prev('S1_units')}*DIV_PER_SHARE"
            f["rec_wht_usd"] = f"={c('rec_gross_usd')}*WHT"
        elif ev == "split S":
            f["S1_units"] = f"={prev('S1_units')}*SPLIT"  # cost unchanged
        elif ev == "dividend payment S":
            f["cash_USD"] = f"={prev('cash_USD')}+{prev('rec_gross_usd')}-{prev('rec_wht_usd')}"
            f["wht_paid_usd"] = f"={prev('rec_wht_usd')}"
            f["wht_paid_eur"] = f"={c('wht_paid_usd')}/{fx}"
            f["rec_gross_usd"] = 0
            f["rec_wht_usd"] = 0
        elif ev == "sell W FIFO":
            # FIFO: take from lot 1 first, the rest from lot 2; the sale's cost is shared by units
            q = f"ABS({u})"
            take1 = f"MIN({prev('W1_units')},{q})"
            take2 = f"MIN({prev('W2_units')},{q}-{take1})"
            f["fee"] = f"={eu_fee}"
            f["cash_EUR"] = f"={prev('cash_EUR')}+ABS({val})-{c('fee')}"
            for lot, take in (("W1", take1), ("W2", take2)):
                pu, pc = prev(f"{lot}_units"), prev(f"{lot}_cost_eur")
                f[f"{lot}_units"] = f"={pu}-{take}"
                f[f"{lot}_cost_eur"] = f"=IF({pu}=0,0,{pc}*({pu}-{take})/{pu})"
                f[f"{lot}_gain_eur"] = (
                    f"={take}*{pr}-{c('fee')}*{take}/{q}-IF({pu}=0,0,{pc}*{take}/{pu})"
                )
        elif ev != "valuation":
            raise ValueError(ev)
        f["nav_eur"] = (
            f"={c('cash_EUR')}+{c('cash_USD')}/{fx}"
            f"+({c('W1_units')}+{c('W2_units')}+{c('W3_units')})*{c('close_W')}"
            f"+{c('B1_units')}*{c('close_B')}"
            f"+{c('S1_units')}*{c('close_S')}/{fx}"
            f"+({c('rec_gross_usd')}-{c('rec_wht_usd')})/{fx}"
        )
        ws.append([f[k] for k in COLS])


P8020 = [
    ("2025-01-02", "contribution EUR", 100000.0, 0.0),
    ("2025-01-03", "buy W lot1", 390.0, 100.35),
    ("2025-01-03", "fx EUR->USD", 20000.0, 0.0),
    ("2025-01-06", "buy W lot2", 400.0, 100.68),
    ("2025-01-06", "buy S lot1", 100.0, 201.71),
    ("2025-01-20", "valuation", 0.0, 0.0),  # US holiday: FXS at its 2025-01-17 close
    ("2025-02-07", "dividend ex-date S", 0.0, 0.0),
    ("2025-02-14", "contribution EUR", 1000.0, 0.0),
    ("2025-02-14", "buy W lot3", 9.0, 101.43),
    ("2025-02-17", "valuation", 0.0, 0.0),  # US holiday: FXS at its 2025-02-14 close
    ("2025-02-18", "split S", 0.0, 0.0),
    ("2025-02-21", "dividend payment S", 0.0, 0.0),
    ("2025-03-31", "sell W FIFO", -500.0, 102.85),
    ("2025-04-04", "valuation", 0.0, 0.0),
]
P0 = [
    ("2025-01-02", "contribution EUR", 100000.0, 0.0),
    ("2025-01-03", "buy W lot1", 390.0, 100.35),
    ("2025-01-03", "buy B lot1", 390.0, 50.40),
    ("2025-01-06", "buy W lot2", 400.0, 100.68),
    ("2025-02-14", "contribution EUR", 1000.0, 0.0),
    ("2025-02-14", "buy W lot3", 9.0, 101.43),
    ("2025-03-31", "sell W FIFO", -500.0, 102.85),
    ("2025-04-04", "valuation", 0.0, 0.0),
]


def main() -> None:
    wb = Workbook()
    inputs_sheet(wb)
    prices_sheet(wb)
    portfolio_sheet(wb, "P8020", P8020)
    portfolio_sheet(wb, "P0", P0)
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        raise SystemExit("LibreOffice (soffice) is needed to recalculate the workbook")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw" / OUT.name
        raw.parent.mkdir()
        wb.save(raw)
        out = Path(tmp) / "calc"
        subprocess.run(
            [
                soffice,
                "--headless",
                "--calc",
                "--convert-to",
                "xlsx",
                "--outdir",
                str(out),
                str(raw),
            ],
            check=True,
            capture_output=True,
        )
        shutil.copyfile(out / OUT.name, OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
