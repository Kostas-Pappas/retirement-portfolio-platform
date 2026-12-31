"""Portfolio definitions: target weights per sleeve and block, and the rebalancing rule."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml


class Check(StrEnum):
    """How often the weights are looked at."""

    NONE = "none"
    ANNUAL = "annual"
    SEMIANNUAL = "semiannual"
    QUARTERLY = "quarterly"
    MONTHLY = "monthly"
    DAILY = "daily"
    SCHEDULE = "schedule"  # trade when new target weights become known, and only then


MONTHS = {Check.ANNUAL: 12, Check.SEMIANNUAL: 6, Check.QUARTERLY: 3, Check.MONTHLY: 1}


@dataclass(frozen=True)
class RebalanceRule:
    """Look at the weights every ``check`` period, on its first trading day. Without a threshold,
    trade back to target each time; with one, only if some weight is off by more than
    ``threshold_abs`` (points of the portfolio) or ``threshold_rel`` (share of its target).
    ``offset_months`` moves the periods: quarterly with 1 looks in February, May, August and
    November."""

    check: Check = Check.QUARTERLY
    threshold_abs: float | None = None
    threshold_rel: float | None = None
    offset_months: int = 0

    def __post_init__(self) -> None:
        for t in (self.threshold_abs, self.threshold_rel):
            if t is not None and not 0 < t < 1:
                raise ValueError(f"rebalancing threshold {t} is not between 0 and 1")
        if self.check is Check.DAILY and self.threshold_abs is None and self.threshold_rel is None:
            raise ValueError("a daily check needs a threshold")
        if self.check is Check.SCHEDULE and (self.threshold_abs or self.threshold_rel):
            raise ValueError("a schedule check takes no threshold")
        if not 0 <= self.offset_months < MONTHS.get(self.check, 1):
            raise ValueError(f"offset of {self.offset_months} months for a {self.check} check")


@dataclass(frozen=True)
class Portfolio:
    id: str
    label: str
    sleeves: Mapping[str, Mapping[str, float]]  # sleeve -> block -> share of the total portfolio
    provisional: bool = False
    rebalance: RebalanceRule = field(default_factory=RebalanceRule)
    min_trade_eur: float = 0.0

    def __post_init__(self) -> None:
        w = [x for s in self.sleeves.values() for x in s.values()]
        if any(x <= 0 for x in w) or abs(sum(w) - 1.0) > 1e-9:
            raise ValueError(f"{self.id}: weights must be positive and sum to 1, got {sum(w)}")

    @property
    def weights(self) -> dict[str, float]:
        """Target per block, over all sleeves."""
        out: dict[str, float] = {}
        for s in self.sleeves.values():
            for b, x in s.items():
                out[b] = out.get(b, 0.0) + x
        return out

    def sleeve_shares(self) -> dict[tuple[str, str], float]:
        """(sleeve, block) -> the sleeve's part of the block's position. A fund held in two
        sleeves is one position (one set of tax lots), split by target weight for reporting."""
        total = self.weights
        return {(s, b): x / total[b] for s, bs in self.sleeves.items() for b, x in bs.items()}


def load_portfolios(path: Path) -> list[Portfolio]:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = []
    for p in raw["portfolios"]:
        r = {**(raw.get("rebalance") or {}), **(p.get("rebalance") or {})}
        rule = RebalanceRule(
            Check(r.get("check", "quarterly")), r.get("threshold_abs"), r.get("threshold_rel"),
            int(r.get("offset_months", 0)),
        )  # fmt: skip
        sleeves = {
            str(s): {str(b): float(x) for b, x in bs.items()} for s, bs in p["sleeves"].items()
        }
        out.append(
            Portfolio(
                str(p["id"]), str(p["label"]), sleeves, bool(p.get("provisional", False)), rule,
                float(p.get("min_trade_eur", raw.get("min_trade_eur", 0.0))),
            )
        )  # fmt: skip
    ids = [p.id for p in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate portfolio ids in {ids}")
    return out
