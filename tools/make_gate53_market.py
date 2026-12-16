"""Write the step 5.3 fixture market (unadjusted closes and EURUSD) to market.csv.

Deterministic and hand-checkable: closes are rounded to the cent, EURUSD to 4 decimals.
FXS US Equity splits 2:1 effective 2025-02-18, so its raw close halves from that day. FXS has
no close on US market holidays (2025-01-20, 2025-02-17), which are Xetra trading days.
Run: uv run python tools/make_gate53_market.py
"""

import math
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "src/rpp/acceptance/gate53/market.csv"
days = pd.bdate_range("2025-01-02", "2025-04-04")
US_HOLIDAYS = {pd.Timestamp("2025-01-20"), pd.Timestamp("2025-02-17")}
rows = []
for i, d in enumerate(days):
    w = 100 + 0.05 * i + 1.5 * math.sin(i / 5)
    b = 50 + 0.01 * i + 0.4 * math.cos(i / 4)
    s = 200 + 0.2 * i + 4 * math.sin(i / 6)
    if d >= pd.Timestamp("2025-02-18"):
        s /= 2
    fx = 1.035 + 0.006 * math.sin(i / 9)
    for sid, v, nd in (
        ("FXW GY Equity", w, 2), ("FXB GY Equity", b, 2), ("FXS US Equity", s, 2),
        ("EURUSD Curncy", fx, 4),
    ):  # fmt: skip
        if sid == "FXS US Equity" and d in US_HOLIDAYS:
            continue
        rows.append({"date": d.date().isoformat(), "id": sid, "px_last": round(v, nd)})
pd.DataFrame(rows).to_csv(OUT, index=False, lineterminator="\n")
print(f"wrote {len(rows)} rows to {OUT}")
