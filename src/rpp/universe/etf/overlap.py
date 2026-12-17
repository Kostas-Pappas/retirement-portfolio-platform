"""Look-through holdings overlap between funds (Phase 2 §2.2).

``holdings``: columns ``fund``, ``security``, ``weight`` (one holdings date). Weights are
re-normalised to sum to 1 per fund over the rows given (cash and derivatives lines, if any,
should be dropped or mapped before). Two measures per pair:

* by weight: sum over common securities of min(w_a, w_b), in [0, 1], symmetric;
* by names: common securities / securities of the smaller fund, in [0, 1], symmetric.

A pair above ``threshold`` by weight is flagged for justification (not blocked).
"""

from __future__ import annotations

import itertools

import pandas as pd

FLAG_THRESHOLD = 0.70


def normalise(holdings: pd.DataFrame) -> pd.DataFrame:
    h = holdings[["fund", "security", "weight"]].copy()
    h = h[h["weight"].notna() & (h["weight"] > 0)]
    h = h.groupby(["fund", "security"], as_index=False)["weight"].sum()
    h["weight"] = h["weight"] / h.groupby("fund")["weight"].transform("sum")
    return h


def overlap_matrix(holdings: pd.DataFrame, by: str = "weight") -> pd.DataFrame:
    if by not in ("weight", "names"):
        raise ValueError("by must be 'weight' or 'names'")
    h = normalise(holdings)
    w = h.pivot(index="security", columns="fund", values="weight").fillna(0.0)
    funds = list(w.columns)
    out = pd.DataFrame(1.0, index=funds, columns=funds)
    for a, b in itertools.combinations(funds, 2):
        if by == "weight":
            v = float(w[[a, b]].min(axis=1).sum())
        else:
            na, nb = (w[a] > 0).sum(), (w[b] > 0).sum()
            v = float(((w[a] > 0) & (w[b] > 0)).sum() / min(na, nb)) if min(na, nb) else 0.0
        out.loc[a, b] = out.loc[b, a] = v
    out.index.name = out.columns.name = "fund"
    return out


def flagged_pairs(matrix: pd.DataFrame, threshold: float = FLAG_THRESHOLD) -> pd.DataFrame:
    rows = [
        {"fund_a": a, "fund_b": b, "overlap": float(matrix.loc[a, b])}
        for a, b in itertools.combinations(matrix.index, 2)
        if matrix.loc[a, b] > threshold
    ]
    return pd.DataFrame(rows, columns=["fund_a", "fund_b", "overlap"])


def exposures(holdings: pd.DataFrame, attrs: pd.DataFrame, by: str) -> pd.DataFrame:
    """Look-through exposure of each fund by a security attribute (``country``, ``currency``,
    ``sector``). ``attrs``: columns ``security`` and ``by``. Unknown attribute -> 'UNKNOWN'."""
    h = normalise(holdings).merge(attrs[["security", by]], on="security", how="left")
    h[by] = h[by].fillna("UNKNOWN")
    return h.pivot_table(index="fund", columns=by, values="weight", aggfunc="sum", fill_value=0.0)
