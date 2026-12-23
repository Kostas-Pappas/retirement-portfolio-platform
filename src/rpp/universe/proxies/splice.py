"""Index -> US ETF -> UCITS splicing with adjustments and a per-day layer label (Phase 2 §2.1,
architecture §4.1).

Inputs are daily total-return levels per layer, already in one currency. The best layer
available is used (UCITS, then US ETF, then index), each for one period on its own trading
calendar, handing over on a day both layers have a level. A proxy layer's returns are adjusted
by an annual drag (TER difference, tracking difference, withholding difference) applied
geometrically per calendar day, so the spliced series has no level jump at a join: it is a
chain of returns.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ucits = the fund's NAV total return; ucits_close = its exchange closes, used only where it has
# no usable NAV and the closes qualify (decision D5-05).
ORDER = ("ucits", "ucits_close", "us_etf", "index")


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
    (rebased to 1.0 on the first day). The first day has no return.

    Each layer is used for one period, on its own calendar. A higher layer takes over on the
    first day on which both it and the layer in use have a level (the handover day): the lower
    layer's returns run up to that day, the higher layer's from the next of its own days. So no
    day is counted twice when exchanges keep different holidays, and a return across a layer's
    own closed days is that layer's own multi-day return. A higher layer that never shares a day
    with the one in use cannot take over without a gap: that is an error.
    """
    unknown = set(levels) - set(ORDER)
    if unknown:
        raise ValueError(f"unknown layers {sorted(unknown)}; use {ORDER}")
    if "ucits" in (adjustments or {}):
        raise ValueError("the UCITS layer is the target: it takes no adjustment")
    adjustments = adjustments or {}
    series: dict[str, pd.Series] = {}
    for name in [n for n in reversed(ORDER) if n in levels]:  # index first, UCITS last
        s = levels[name].dropna().sort_index()
        if (s <= 0).any():
            raise ValueError(f"{name}: levels must be positive")
        if len(s):
            series[name] = s
    if not series:
        raise ValueError("no levels")
    names = list(series)
    # Handover days. Layers are added from lowest to highest priority; a higher layer takes over
    # from whichever segment is in use when it starts (later segments are superseded).
    segments: list[tuple[str, pd.Timestamp | None]] = [(names[0], None)]  # (layer, from day)
    for name in names[1:]:
        start = series[name].index[0]
        if start <= series[segments[0][0]].index[0]:
            segments = [(name, None)]  # older than everything kept so far: it wins outright
            continue
        k = max(i for i, (_, frm) in enumerate(segments) if frm is None or frm <= start)
        cur = segments[k][0]
        common = series[cur].index.intersection(series[name].index)
        common = common[common >= start]
        if common.empty:
            raise ValueError(
                f"no layer has a return between {series[cur].index[-1].date()} ({cur} ends) "
                f"and {start.date()} ({name} starts)"
            )
        segments = [*segments[: k + 1], (name, common[0])]
    parts = []
    for k, (name, frm) in enumerate(segments):
        s = series[name]
        until = segments[k + 1][1] if k + 1 < len(segments) else None
        if frm is not None:
            s = s[s.index >= frm]
        if until is not None:
            s = s[s.index <= until]
        r = s.pct_change().iloc[1:]
        adj = adjustments.get(name)
        if adj is not None and adj.annual:
            days = s.index.to_series().diff().dt.days.iloc[1:].to_numpy()
            r = (1.0 + r) * (1.0 - adj.annual) ** (days / 365.25) - 1.0
        if k == 0:
            parts.append(pd.DataFrame({"ret": [np.nan], "layer": [name]}, index=s.index[:1]))
        parts.append(pd.DataFrame({"ret": r, "layer": name}))
    out = pd.concat(parts)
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
