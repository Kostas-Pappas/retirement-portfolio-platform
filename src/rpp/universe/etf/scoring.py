"""UCITS instrument hard filters and the M2-03 score (Phase 2 §2.2).

Each metric is scaled to [0, 1] within a block (1 = best), then combined with editable
weights. A candidate that fails a hard filter is reported with its reasons and not scored.
Thresholds are the provisional C-07 values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# metric -> True if higher is better
METRICS: dict[str, bool] = {
    "tracking_difference_3y": True,  # fund minus index, annualised; less negative is better
    "spread_bps": False,
    "aum_eur": True,
    "withholding_drag": False,  # annual drag from domicile/replication, as a fraction
    "ter": False,
    "accumulating": True,  # 1 or 0
}
DEFAULT_WEIGHTS: dict[str, float] = {
    "tracking_difference_3y": 0.35,
    "spread_bps": 0.20,
    "aum_eur": 0.15,
    "withholding_drag": 0.15,
    "ter": 0.10,
    "accumulating": 0.05,
}


@dataclass(frozen=True)
class HardFilters:
    require_ucits: bool = True
    require_kid: bool = True
    min_aum_eur: float = 500e6
    min_history_years: float = 3.0
    max_ter_core: float = 0.0030
    max_ter_satellite: float = 0.0050

    def reasons(self, row: pd.Series, *, satellite: bool, waive_ucits: bool = False) -> list[str]:
        out = []
        if self.require_ucits and not waive_ucits and not bool(row.get("ucits", False)):
            out.append("not UCITS")
        if self.require_kid and not bool(row.get("kid", False)):
            out.append("no retail KID")
        aum = row.get("aum_eur", np.nan)
        if aum is None or np.isnan(aum):
            out.append("AUM unknown")
        elif not aum >= self.min_aum_eur:
            out.append(f"AUM {aum / 1e6:,.0f}m < {self.min_aum_eur / 1e6:,.0f}m")
        if not row.get("history_years", 0) >= self.min_history_years:
            out.append(f"history {row.get('history_years', 0):.1f}y < {self.min_history_years:g}y")
        cap = self.max_ter_satellite if satellite else self.max_ter_core
        ter = row.get("ter", np.nan)
        if ter is None or np.isnan(ter):
            out.append("TER unknown")
        elif not ter <= cap:
            out.append(f"TER {ter:.2%} > {cap:.2%}")
        return out


@dataclass
class Scorer:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    filters: HardFilters = field(default_factory=HardFilters)

    def __post_init__(self) -> None:
        unknown = set(self.weights) - set(METRICS)
        if unknown:
            raise ValueError(f"unknown score metrics {sorted(unknown)}")
        if any(w < 0 for w in self.weights.values()) or not sum(self.weights.values()) > 0:
            raise ValueError("score weights must be non-negative and not all zero")

    def score(self, cands: pd.DataFrame) -> pd.DataFrame:
        """``cands``: one row per candidate with ``block``, ``isin`` and the metric and filter
        columns (``satellite`` and ``waive_ucits`` optional). Returns the frame with
        ``eligible``, ``fail_reasons``, one ``s_<metric>`` per metric, ``score`` and ``rank``
        (1 = best within the block; NaN when not eligible)."""
        df = cands.copy()
        df["fail_reasons"] = [
            "; ".join(
                self.filters.reasons(
                    r,
                    satellite=bool(r.get("satellite", False)),
                    waive_ucits=bool(r.get("waive_ucits", False)),
                )
            )
            for _, r in df.iterrows()
        ]
        df["eligible"] = df["fail_reasons"] == ""
        total = sum(self.weights.values())
        df["score"] = np.nan
        for m in METRICS:
            df[f"s_{m}"] = np.nan
        for _, idx in df[df["eligible"]].groupby("block").groups.items():
            g = df.loc[idx]
            score = pd.Series(0.0, index=idx)
            for m, w in self.weights.items():
                s = _scale(g[m].astype(float), higher_is_better=METRICS[m])
                df.loc[idx, f"s_{m}"] = s
                score += w / total * s
            df.loc[idx, "score"] = score
        df["rank"] = df.groupby("block")["score"].rank(ascending=False, method="min")
        return df


def _scale(x: pd.Series, *, higher_is_better: bool) -> pd.Series:
    """Min-max within the block. Equal values (or a single candidate) all score 1; a missing
    value scores 0 (worst), so missing data never helps a candidate."""
    lo, hi = x.min(), x.max()
    if not np.isfinite(lo) or hi == lo:
        out = pd.Series(1.0, index=x.index)
    else:
        out = (x - lo) / (hi - lo)
        if not higher_is_better:
            out = 1.0 - out
    return out.where(x.notna(), 0.0)


def tracking_difference(fund_tr: pd.Series, index_tr: pd.Series, years: float = 3.0) -> float:
    """Annualised tracking difference (fund minus index) over the last ``years`` of common
    history, from total-return levels in the same currency. NaN if the history is shorter."""
    both = pd.concat([fund_tr, index_tr], axis=1, join="inner").dropna()
    if both.empty:
        return float("nan")
    end = both.index.max()
    start = end - pd.DateOffset(days=round(365.25 * years))
    win = both[both.index >= start]
    if win.index.min() > start + pd.Timedelta(days=7):
        return float("nan")
    f, i = win.iloc[:, 0], win.iloc[:, 1]
    span = (win.index.max() - win.index.min()).days / 365.25
    rf = (f.iloc[-1] / f.iloc[0]) ** (1 / span) - 1
    ri = (i.iloc[-1] / i.iloc[0]) ** (1 / span) - 1
    return float(rf - ri)
