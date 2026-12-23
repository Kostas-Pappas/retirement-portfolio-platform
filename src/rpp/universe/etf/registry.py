"""Block registry: index -> US ETF -> UCITS layers per asset-class block (Phase 2 §2.1)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

GROUPS = ("equity", "fixed_income", "real_assets")


@dataclass(frozen=True)
class Layer:
    id: str
    label: str = ""
    currency: str | None = None  # quote currency when Bloomberg's crncy() is not one (XAU)


@dataclass(frozen=True)
class Candidate:
    isin: str
    listing: str | None
    label: str = ""
    # The fund's own benchmark when it is not the block index (DBXN tracks iBoxx QW1A, the block
    # index is Bloomberg's): the history is rebuilt from it (decision D5-05).
    benchmark: str | None = None
    # Suspect-move flags investigated and found genuine (ISO dates): they no longer block the
    # fund's NAV or closes from qualifying (decision D5-05: flags are investigated, not deleted).
    cleared: tuple[str, ...] = ()


@dataclass(frozen=True)
class Block:
    id: str
    group: str
    label: str
    index: Layer | None
    us_etf: Layer | None
    ucits: tuple[Candidate, ...]
    optional: bool = False
    hedged_to: str | None = None
    # Gate budget for the index layer's tracking error, instead of the one for its proxy type
    # (a PK decision, noted in the block file). Fund prices still qualify on the usual budget.
    index_te_budget: float | None = None
    # The index is priced hours away from the fund (spot gold), so it gets the budget of an
    # asynchronous proxy, in the gate and when the fund's NAV is validated against it (D5-13).
    async_index: bool = False
    # Index whose returns are used before ``index`` starts (IDCOT7TR: 2004-12).
    early_index: Layer | None = None
    # A fund PK chose for the block (decision log); otherwise the top-scored candidate is used.
    implementation: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Extra:
    """A security that is downloaded and reported but never scored or held (decision D5-16)."""

    id: str
    kind: str  # watch: buyable, history too short | research: data on the asset class only
    group: str
    role: str  # etf_listing | index
    label: str = ""
    isin: str | None = None


def _layer(d: dict[str, Any] | None) -> Layer | None:
    if not d:
        return None
    ccy = d.get("currency")
    return Layer(id=str(d["id"]), label=str(d.get("label", "")), currency=str(ccy) if ccy else None)


def load_blocks(path: Path) -> list[Block]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    blocks: list[Block] = []
    seen: set[str] = set()
    isins: dict[str, str] = {}
    for b in raw.get("blocks") or []:
        bid = str(b["id"])
        if bid in seen:
            raise ValueError(f"duplicate block id {bid}")
        seen.add(bid)
        if b.get("group") not in GROUPS:
            raise ValueError(f"block {bid}: group must be one of {GROUPS}")
        cands = []
        for c in b.get("ucits") or []:
            isin = str(c["isin"])
            if len(isin) != 12 or not isin[:2].isalpha():
                raise ValueError(f"block {bid}: malformed ISIN {isin!r}")
            if isin in isins:
                raise ValueError(f"ISIN {isin} in both {isins[isin]} and {bid}")
            isins[isin] = bid
            bmk = str(c["benchmark"]) if c.get("benchmark") else None
            cleared = tuple(str(d) for d in c.get("cleared") or ())
            for d in cleared:
                try:
                    date.fromisoformat(d)
                except ValueError:
                    raise ValueError(f"block {bid}: cleared flag {d!r} is not a date") from None
            cands.append(Candidate(isin, c.get("listing"), str(c.get("label", "")), bmk, cleared))
        if not cands:
            raise ValueError(f"block {bid} has no UCITS candidates")
        if b.get("index") is None and b.get("us_etf") is None:
            raise ValueError(f"block {bid} needs an index or a US ETF for history")
        known = {"id", "group", "label", "index", "us_etf", "ucits", "optional", "hedged_to",
                 "early_index", "implementation", "index_te_budget",
                 "async_index"}  # fmt: skip
        impl = b.get("implementation")
        if impl is not None and impl not in {c.listing for c in cands}:
            raise ValueError(f"block {bid}: implementation {impl!r} is not one of its candidates")
        budget = float(b["index_te_budget"]) if b.get("index_te_budget") is not None else None
        if budget is not None and not 0 < budget < 0.5:
            raise ValueError(f"block {bid}: index_te_budget {budget} is not a yearly fraction")
        blocks.append(
            Block(
                id=bid,
                group=str(b["group"]),
                label=str(b.get("label", "")),
                index=_layer(b.get("index")),
                us_etf=_layer(b.get("us_etf")),
                ucits=tuple(cands),
                optional=bool(b.get("optional", False)),
                hedged_to=b.get("hedged_to"),
                early_index=_layer(b.get("early_index")),
                index_te_budget=budget,
                async_index=bool(b.get("async_index", False)),
                implementation=str(impl) if impl else None,
                extra={k: v for k, v in b.items() if k not in known},
            )
        )
    return blocks


def load_extras(path: Path) -> list[Extra]:
    """The ``watch`` and ``research`` lists of the block file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    out: list[Extra] = []
    for kind in ("watch", "research"):
        for e in raw.get(kind) or []:
            role = str(e.get("role", "etf_listing"))
            if role not in ("etf_listing", "index"):
                raise ValueError(f"{kind} {e['id']}: role must be etf_listing or index")
            if kind == "watch" and not e.get("isin"):
                raise ValueError(f"watch {e['id']}: a fund to watch needs its ISIN")
            if any(o.id == str(e["id"]) for o in out):
                raise ValueError(f"{e['id']} is listed twice")
            out.append(
                Extra(
                    id=str(e["id"]),
                    kind=kind,
                    group=str(e["group"]),
                    role=role,
                    label=str(e.get("label", "")),
                    isin=str(e["isin"]) if e.get("isin") else None,
                )
            )
    return out
