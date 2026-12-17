"""Index -> US ETF -> UCITS splicing with adjustments and a per-day layer label (Phase 2 §2.1,
architecture §4.1).

Inputs are daily total-return levels per layer, already in one currency. Each day's return is
taken from the best layer that has a return that day (both that day's and the previous
level), in the order UCITS, US ETF, index. A proxy layer's returns are adjusted by an annual
drag (TER difference, tracking difference, withholding difference) applied geometrically per
calendar day, so the spliced series has no level jump at a join: it is a chain of returns.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

ORDER = ("ucits", "us_etf", "index")


@dataclass(frozen=True)
class Adjustment:
    """Annual return drag applied to a proxy layer to make it look like the UCITS fund.

    Positive values reduce the proxy's return: e.g. ``ter_diff`` = UCITS TER - proxy TER,
    ``tracking`` = the UCITS fund's tracking shortfall not explained by TER, ``withholding``
    = extra withholding the UCITS fund suffers relative to the proxy (negative if less).
    """

    ter_diff: float = 0.0
    tracking: float = 0.0
    withholding: float = 0.0

    @property
    def annual(self) -> float:
        return self.ter_diff + self.tracking + self.withholding


def splice(
    levels: Mapping[str, pd.Series],
    adjustments: Mapping[str, Adjustment] | None = None,
) -> pd.DataFrame:
    """Returns a frame indexed by date with ``ret`` (simple return), ``layer`` and ``level``
    (rebased to 1.0 on the first day). The first day has no return."""
    unknown = set(levels) - set(ORDER)
    if unknown:
        raise ValueError(f"unknown layers {sorted(unknown)}; use {ORDER}")
    if "ucits" in (adjustments or {}):
        raise ValueError("the UCITS layer is the target: it takes no adjustment")
    adjustments = adjustments or {}
    dates = sorted(set().union(*[s.dropna().index for s in levels.values()]))
    idx = pd.DatetimeIndex(dates)
    rets: dict[str, pd.Series] = {}
    for name, s in levels.items():
        s = s.dropna().sort_index()
        if (s <= 0).any():
            raise ValueError(f"{name}: levels must be positive")
        r = s.pct_change().iloc[1:]
        adj = adjustments.get(name)
        if adj is not None and adj.annual:
            days = s.index.to_series().diff().dt.days.iloc[1:].to_numpy()
            factor = (1.0 - adj.annual) ** (days / 365.25)
            r = (1.0 + r) * factor - 1.0
        rets[name] = r.reindex(idx)
    out = pd.DataFrame(index=idx)
    out["ret"] = np.nan
    out["layer"] = None
    for name in [n for n in ORDER if n in rets]:
        take = out["ret"].isna() & rets[name].notna()
        out.loc[take, "ret"] = rets[name][take]
        out.loc[take, "layer"] = name
    first = idx[0]
    gaps = out.index[(out["ret"].isna()) & (out.index != first)]
    if len(gaps):
        raise ValueError(f"no layer has a return on {len(gaps)} days, first {gaps[0].date()}")
    out.loc[first, "layer"] = next(n for n in ORDER if n in levels and first in levels[n].index)
    out["level"] = (1.0 + out["ret"].fillna(0.0)).cumprod()
    out.index.name = "date"
    return out


def joins(spliced: pd.DataFrame) -> pd.DataFrame:
    """Days where the layer changes, with the layers on either side."""
    lay = spliced["layer"]
    ch = lay.ne(lay.shift()) & lay.shift().notna()
    return pd.DataFrame({"from": lay.shift()[ch], "to": lay[ch]})


def estimate_tracking(proxy: pd.Series, target: pd.Series, years: float = 3.0) -> float:
    """Annual drag that makes ``proxy`` match ``target`` over the first ``years`` of their
    common history (the period right after the target starts, closest to the proxy era)."""
    both = pd.concat([proxy, target], axis=1, join="inner").dropna()
    if len(both) < 2:
        return float("nan")
    start = both.index.min()
    win = both[both.index <= start + pd.DateOffset(days=round(365.25 * years))]
    span = (win.index.max() - win.index.min()).days / 365.25
    if span < 0.5:
        return float("nan")
    gp = (win.iloc[-1, 0] / win.iloc[0, 0]) ** (1 / span)
    gt = (win.iloc[-1, 1] / win.iloc[0, 1]) ** (1 / span)
    return float(1.0 - gt / gp)
