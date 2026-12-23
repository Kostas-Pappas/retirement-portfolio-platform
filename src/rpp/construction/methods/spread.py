"""Methods that spread risk inside each book: risk parity, maximum diversification, hierarchical
risk parity (step 5.7c). They need volatilities and correlations only, no return forecast.

Risk parity and HRP are not defined with limits: weights that break one are moved to the closest
ones (least squares) that keep the limits and the book's total, and this is logged.
"""

from __future__ import annotations

from collections.abc import Mapping

import cvxpy as cp
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from rpp.construction.methods.optimise import (
    TOL,
    Book,
    Floats,
    Limits,
    Solution,
    blocks_of,
    relaxations,
)

MOVED = "moved to limits"


def risk_parity(cov: Floats, tol: float = 1e-13) -> Floats:
    """Weights whose parts of the variance are equal (cyclical coordinate descent on the convex form
    of Spinu 2013: w'Cw/2 - sum(log w)/n)."""
    n = len(cov)
    c = cov / (np.trace(cov) / n)
    w = 1 / np.sqrt(np.diag(c)) / n
    for _ in range(10_000):
        old = w.copy()
        for i in range(n):
            rest = float(c[i] @ w - c[i, i] * w[i])
            w[i] = (-rest + np.sqrt(rest**2 + 4 * c[i, i] / n)) / (2 * c[i, i])
        if np.abs(w - old).max() < tol * np.abs(w).max():
            return np.asarray(w / w.sum(), dtype=np.float64)
    raise ArithmeticError("risk parity did not converge")


def hrp(cov: Floats, method: str = "single") -> Floats:
    """Lopez de Prado 2016: order the funds by clustering, then halve the ordered list again and
    again, splitting by the inverse variance of the halves."""
    if len(cov) == 1:
        return np.ones(1)
    sd = np.sqrt(np.diag(cov))
    gap = np.sqrt(np.clip((1 - cov / np.outer(sd, sd)) / 2, 0.0, None))
    np.fill_diagonal(gap, 0.0)
    order = leaves_list(linkage(squareform(gap, checks=False), method))

    def variance(at: Floats) -> float:
        c = cov[np.ix_(at, at)]
        w = 1 / np.diag(c)
        w = w / w.sum()
        return float(w @ c @ w)

    out = np.ones(len(cov))
    parts = [order]
    while parts:
        p = parts.pop()
        if len(p) > 1:
            a, b = p[: len(p) // 2], p[len(p) // 2 :]
            va, vb = variance(a), variance(b)
            out[a] *= vb / (va + vb)
            out[b] *= va / (va + vb)
            parts += [a, b]
    return out


def _max_diversification(cov: Floats, low: float, high: float) -> tuple[Floats | None, str]:
    """Highest (weights x volatilities) / volatility, as a convex problem: the average volatility is
    set to 1 and the total is left free."""
    c = cov / np.trace(cov) * len(cov)
    y = cp.Variable(len(cov), nonneg=True)
    total = cp.sum(y)
    problem = cp.Problem(
        cp.Minimize(cp.sum_squares(np.linalg.cholesky(c).T @ y)),
        [np.sqrt(np.diag(c)) @ y == 1, y >= low * total, y <= high * total],
    )
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.SolverError as e:
        return None, f"error: {e}"
    if problem.status != cp.OPTIMAL or y.value is None:
        return None, str(problem.status)
    return np.asarray(y.value / y.value.sum(), dtype=np.float64), str(problem.status)


def to_limits(w: Floats, low: float, high: float) -> Floats:
    """The closest weights with the same total between ``low`` and ``high``."""
    total = float(w.sum())
    if not len(w) * low - 1e-12 <= total <= len(w) * high + 1e-12:
        raise ValueError("no weights with this total meet the limits")
    a, b = float(np.min(w)) - high, float(np.max(w)) - low
    for _ in range(200):  # the total falls as the shift grows
        mid = (a + b) / 2
        a, b = (mid, b) if np.clip(w - mid, low, high).sum() > total else (a, mid)
    return np.asarray(np.clip(w - (a + b) / 2, low, high), dtype=np.float64)


def spread(
    rule: str, books: Mapping[str, Book], limits: Limits, cov: Floats, method: str = "single"
) -> Solution:
    """``rule``: ``risk_parity``, ``max_diversification`` or ``hrp`` (``method`` = its linkage)."""
    names = blocks_of(books)
    out: dict[str, float] = {}
    notes: set[str] = set()
    statuses: set[str] = set()
    residual = 0.0
    for k in books.values():
        at = [names.index(b) for b in k.blocks]
        c = cov[np.ix_(at, at)]
        for low, high, relaxed in relaxations(limits):
            lo, hi = low / k.share, min(high / k.share, 1.0)
            if len(at) * lo > 1 + 1e-12 or len(at) * hi < 1 - 1e-12:
                continue
            if rule == "max_diversification":
                w, status = _max_diversification(c, lo, hi)
                if w is None:
                    statuses.add(status)
                    continue
            elif rule in ("risk_parity", "hrp"):
                w, status = (risk_parity(c) if rule == "risk_parity" else hrp(c, method)), "exact"
            else:
                raise ValueError(f"unknown rule {rule}")
            miss = max(float(lo - np.min(w)), float(np.max(w) - hi), 0.0)
            if miss > TOL:
                w = to_limits(w, lo, hi)
                notes.add(MOVED)
            else:
                residual = max(residual, miss)
                w = np.clip(w, lo, hi)
                w = w / w.sum()
            statuses.add(status)
            if relaxed:
                notes.add(relaxed)
            break
        else:
            w = np.full(len(at), 1 / len(at))
            notes.add("equal weights")
        out |= {b: float(x * k.share) for b, x in zip(k.blocks, w, strict=True)}
    v = np.array([out[b] for b in names])
    return Solution(out, ", ".join(sorted(statuses)), "CLARABEL" if "max" in rule else "",
                    ", ".join(sorted(notes)), float(v @ cov @ v), residual)  # fmt: skip
