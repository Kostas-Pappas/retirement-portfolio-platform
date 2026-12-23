"""Download spec for the ETF universe (step 5.4a), generated from the block registry.

One BQuant download fetches every layer of every block: the index and US ETF proxies, each UCITS
candidate's EUR (or USD) trading line with its expected ISIN, FX, the EUR cash splice (D5-02),
HICP (D5-01) and fund holdings snapshots for the overlap analysis. The generated YAML is checked
in (``config/bquant/etf-universe.yaml``) so the exact spec of every bundle is reviewable.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import yaml

from rpp.universe.etf.registry import Block, Extra

# Not in any block, but needed by every universe bundle (same entries as test-universe.yaml).
COMMON_SECURITIES: tuple[dict[str, Any], ...] = (
    {"id": "EURUSD Curncy", "role": "fx"},
    {
        "id": "EONIA Index",
        "role": "rate",
        "purpose": "cash_base",
        "expected_name_contains": "Effective Overnight Index",
        "label": "EONIA, unadjusted",
    },
    {"id": "ESTRON Index", "role": "rate", "purpose": "cash_base", "label": "Euro short-term rate"},
    {
        "id": "CPALEMU Index",
        "role": "macro",
        "purpose": "real_return_deflator",
        "expected_name_contains": "HICP",
        "label": "Euro-area HICP all items",
    },
    {
        "id": "CPTFEMU Index",
        "role": "macro",
        "purpose": "linker_indexation",
        "label": "Euro-area HICP ex tobacco, unrevised",
    },
)
# US overnight rate: with the EUR cash rate it gives the carry of EUR-hedged USD blocks (D5-10).
USD_RATE_ID = "FEDL01 Index"
HEDGE_SECURITIES: tuple[dict[str, Any], ...] = (
    {
        "id": USD_RATE_ID,
        "role": "rate",
        "required": False,
        "expected_name_contains": "EFFR",
        "label": "US federal funds effective rate",
    },
    # Not used in any history: the US Treasury index unhedged and EUR-hedged, to check the
    # synthetic carry against Bloomberg's own.
    {"id": "LUATTRUU Index", "role": "index", "required": False, "layer": "hedge_check"},
    {"id": "LUATTREH Index", "role": "index", "required": False, "layer": "hedge_check"},
)
CASH_RATE = {
    "day_count": "ACT/360",
    "base": [
        {"id": "EONIA Index", "to": "2019-09-30"},
        {"id": "ESTRON Index", "from": "2019-10-01"},
    ],
}


def year_ends(start: date, end: date) -> list[str]:
    return [date(y, 12, 31).isoformat() for y in range(start.year, end.year + 1)
            if start <= date(y, 12, 31) <= end]  # fmt: skip


def universe_spec(
    blocks: list[Block],
    *,
    name: str,
    start: date,
    holdings_dates: list[str],
    end: date | None = None,
    extras: list[Extra] | None = None,
) -> dict[str, Any]:
    """The download spec as a mapping (``DownloadSpec.from_yaml_text`` validates it)."""
    secs: list[dict[str, Any]] = []
    seen: dict[str, str] = {}

    def add(entry: dict[str, Any], block: str) -> None:
        sid = entry["id"]
        if sid in seen:  # one index proxies two blocks, or a common series is also a proxy
            prev = next(s for s in secs if s["id"] == sid)
            if "block" not in prev and "block" in entry:  # keep the common role (e.g. rate)
                prev["block"], prev["layer"] = entry["block"], entry["layer"]
            return
        seen[sid] = block
        secs.append(entry)

    funds: list[str] = []
    for entry in COMMON_SECURITIES:
        add(dict(entry), "common")
    if any(b.hedged_to for b in blocks):
        for entry in HEDGE_SECURITIES:
            add(dict(entry), "common")
    for b in blocks:
        if b.index:
            add({"id": b.index.id, "role": "index", "block": b.id, "layer": "index"}, b.id)
        if b.early_index:
            add({"id": b.early_index.id, "role": "index", "block": b.id, "layer": "early_index"},
                b.id)  # fmt: skip
        if b.us_etf:
            add({"id": b.us_etf.id, "role": "etf_listing", "block": b.id, "layer": "us_etf",
                 "required": False}, b.id)  # fmt: skip
        for c in b.ucits:
            if not c.listing:
                raise ValueError(f"block {b.id}: candidate {c.isin} has no listing")
            add({"id": c.listing, "role": "etf_listing", "block": b.id, "layer": "ucits",
                 "expected_isin": c.isin}, b.id)  # fmt: skip
            funds.append(c.listing)
            if c.benchmark:
                add({"id": c.benchmark, "role": "index", "block": b.id, "layer": "fund_benchmark",
                     "required": False}, b.id)  # fmt: skip
    for x in extras or []:  # never required: a gap there only warns
        add({"id": x.id, "role": x.role, "group": x.group, "layer": x.kind, "required": False,
             **({"expected_isin": x.isin} if x.isin else {})}, x.kind)  # fmt: skip
    spec: dict[str, Any] = {
        "name": name,
        "start": start.isoformat(),
        "end": end.isoformat() if end else None,
        "price_ca_adj": "RAW",
        "max_years_per_query": 10,
        "max_ids_per_query": 10,
        "securities": secs,
        "cash_rate": CASH_RATE,
    }
    if holdings_dates:
        spec["holdings"] = {"funds": funds, "dates": holdings_dates}
    return spec


def universe_spec_text(spec: dict[str, Any], header: str) -> str:
    body = yaml.safe_dump(spec, sort_keys=False, allow_unicode=True, width=120)
    return "".join(f"# {line}\n" if line else "#\n" for line in header.splitlines()) + body
