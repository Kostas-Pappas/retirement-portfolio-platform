"""Bid-ask spread cost of a trade (E-04): Bloomberg spreads, half paid on each side.

ASSUMPTION: today's median spread is used for the whole history. Spreads were wider in the past and
in crises, so early and crisis trading costs are understated; ``multiplier`` is the sensitivity.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class SpreadModel:
    by_id: Mapping[str, float] = field(default_factory=dict)  # full quoted spread, basis points
    default_bps: float = 10.0  # ASSUMPTION, for an instrument without quotes
    multiplier: float = 1.0

    def __post_init__(self) -> None:
        bad = {k: v for k, v in self.by_id.items() if not v >= 0}
        if bad or self.default_bps < 0 or self.multiplier < 0:
            raise ValueError(f"spreads must be zero or more: {bad or 'default or multiplier'}")

    def bps(self, sid: str) -> float:
        return self.by_id.get(sid, self.default_bps) * self.multiplier

    def execution_price(self, sid: str, close: float, *, sell: bool) -> float:
        """The close moved by half the spread against the trader."""
        half = self.bps(sid) / 2e4
        return close * (1 - half if sell else 1 + half)

    @classmethod
    def from_scores(cls, scores: pd.DataFrame, **kw: float) -> SpreadModel:
        """From the ETF score table (columns ``listing`` and ``spread_bps``); missing ones are left
        to the default."""
        s = scores.dropna(subset=["spread_bps"]).drop_duplicates("listing")
        return cls(dict(zip(s["listing"], s["spread_bps"].astype(float), strict=True)), **kw)
