"""Weights with the lowest variance or the lowest expected shortfall inside fixed books (step 5.7b).

A book (shares, bonds) has a fixed share of the portfolio, so a method cannot win by taking another
risk level (M2-01). Without a solution the limits are relaxed in a fixed order, and the last resort
is equal weights inside each book. The solver's answer is checked before it is used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cvxpy as cp
import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]
TOL = 1e-6


@dataclass(frozen=True)
class Book:
    share: float
    blocks: tuple[str, ...]


@dataclass(frozen=True)
class Limits:
    low: float
    high: float


@dataclass(frozen=True)
class Solution:
    weights: dict[str, float]
    status: str  # the solver's, or "equal weights"
    solver: str
    relaxed: str  # "" | "no minimum" | "no limits" | "equal weights"
    objective: float
    residual: float  # largest breach of a constraint before the answer is cleaned


def blocks_of(books: Mapping[str, Book]) -> list[str]:
    return [b for k in books.values() for b in k.blocks]


def equal_weights(books: Mapping[str, Book]) -> dict[str, float]:
    return {b: k.share / len(k.blocks) for k in books.values() for b in k.blocks}


def shortfall(losses: Floats, level: float) -> float:
    """Mean of the worst ``1 - level`` part of the losses; a boundary week counts in part."""
    x = np.sort(losses)[::-1]
    k = (1 - level) * len(x)
    whole = int(np.floor(k + 1e-9))
    rest = max(k - whole, 0.0)
    tail = x[:whole].sum() + (rest * x[whole] if rest > 1e-9 else 0.0)
    return float(tail / k)


def _solve(
    n: int, books: Sequence[tuple[NDArray[np.int64], float]], low: float, high: float,
    cov: Floats | None, scen: Floats | None, level: float,
) -> tuple[Floats | None, str, str]:  # fmt: skip
    w = cp.Variable(n)
    limits: list[Any] = [w >= low, w <= high]
    limits += [cp.sum(w[at]) == share for at, share in books]
    if cov is not None:
        root = np.linalg.cholesky(cov).T
        # Scaled to about one, so that the solver's tolerances mean the same at any volatility.
        goal = cp.sum_squares(root @ w / np.sqrt(np.trace(cov) / n))
    else:
        assert scen is not None
        scale = float(scen.std())
        cut, over = cp.Variable(), cp.Variable(len(scen), nonneg=True)
        limits.append(over >= -(scen / scale) @ w - cut)
        goal = cut + cp.sum(over) / ((1 - level) * len(scen))
    problem = cp.Problem(cp.Minimize(goal), limits)
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.SolverError as e:
        return None, f"error: {e}", "CLARABEL"
    ok = problem.status == cp.OPTIMAL and w.value is not None
    return (np.asarray(w.value, dtype=np.float64) if ok else None), str(problem.status), "CLARABEL"


def optimise(
    rule: str, books: Mapping[str, Book], limits: Limits, *, cov: Floats | None = None,
    scen: Floats | None = None, level: float = 0.95,
) -> Solution:  # fmt: skip
    """``rule``: ``equal``, ``variance`` (needs ``cov``) or ``es`` (needs ``scen``). Rows and
    columns follow :func:`blocks_of`."""
    names = blocks_of(books)
    if len(set(names)) != len(names) or abs(sum(k.share for k in books.values()) - 1) > 1e-9:
        raise ValueError("books must hold different blocks and add up to 1")
    if rule == "equal":
        return Solution(equal_weights(books), "equal weights", "", "", float("nan"), 0.0)
    if rule not in ("variance", "es"):
        raise ValueError(f"unknown rule {rule}")
    c, s = (cov, None) if rule == "variance" else (None, scen)
    if c is None and s is None:
        raise ValueError(f"{rule} needs its risk input")
    at = [(np.array([names.index(b) for b in k.blocks]), k.share) for k in books.values()]
    status = solver = ""
    for low, high, relaxed in (
        (limits.low, limits.high, ""), (0.0, limits.high, "no minimum"), (0.0, 1.0, "no limits"),
    ):  # fmt: skip
        w, status, solver = _solve(len(names), at, low, high, c, s, level)
        if w is None:
            continue
        residual = max(
            [float(low - np.min(w)), float(np.max(w) - high), 0.0]
            + [abs(float(w[i].sum()) - share) for i, share in at]
        )
        if residual > TOL:
            status = f"{status}, constraint missed by {residual:.1e}"
            continue
        w = np.clip(w, low, high)
        for i, share in at:  # books add up exactly
            w[i] *= share / w[i].sum()
        if c is not None:
            goal = float(w @ c @ w)
        else:
            assert s is not None
            goal = shortfall(-s @ w, level)
        kept = {b: float(x) for b, x in zip(names, w, strict=True)}
        return Solution(kept, status, solver, relaxed, goal, residual)
    return Solution(equal_weights(books), status, solver, "equal weights", float("nan"), 0.0)
