"""Paired block bootstrap of two monthly return series, and the M2-07 reading of the result.

Months are drawn in blocks of random length (stationary bootstrap, Politis and Romano 1994), the
same months for the candidate and the control, so that what they share cancels out.

The year-20 figures are those of a lognormal path with the drawn sample's growth and volatility:
``capital * exp(n * mean + z * sd * sqrt(n))`` with ``n`` months. ASSUMPTION: months are independent
in that formula. It is a preview on past data; the binding test uses the simulated paths of 5.10.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from statistics import NormalDist

import numpy as np
import pandas as pd
from numpy.typing import NDArray

Floats = NDArray[np.float64]
Z05 = NormalDist().inv_cdf(0.05)


class Verdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float


@dataclass(frozen=True)
class Paired:
    """Candidate minus control."""

    growth: Interval  # real growth per year (log)
    volatility: Interval  # per year
    median_eur: Interval  # real wealth after the horizon
    p5_eur: Interval

    def verdict(self, hurdle_eur: float) -> Verdict:
        if self.median_eur.point < hurdle_eur or self.p5_eur.high < 0:
            return Verdict.FAIL
        if self.median_eur.low > 0 and self.p5_eur.low >= 0:
            return Verdict.PASS
        return Verdict.INCONCLUSIVE


def block_indices(n: int, draws: int, block: float, seed: int) -> NDArray[np.int64]:
    """``draws`` rows of ``n`` positions: runs of consecutive positions, ``block`` long on average,
    that wrap around the end."""
    if n < 2 or block < 1:
        raise ValueError(f"cannot draw blocks of {block} from {n} months")
    rng = np.random.Generator(np.random.PCG64(seed))
    fresh = rng.random((draws, n)) < 1.0 / block
    fresh[:, 0] = True
    start = rng.integers(0, n, (draws, n))
    at = np.arange(n)
    since = np.maximum.accumulate(np.where(fresh, at, 0), axis=1)  # where the current run began
    out: NDArray[np.int64] = (np.take_along_axis(start, since, axis=1) + at - since) % n
    return out


def _interval(point: float, draws: Floats, level: float) -> Interval:
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return Interval(point, float(lo), float(hi))


def compare(
    candidate: pd.Series, control: pd.Series, *, capital: float, years: int, draws: int,
    block: float, level: float, seed: int,
) -> Paired:  # fmt: skip
    """Compare two series of monthly real returns over the same months."""
    if not candidate.index.equals(control.index):
        raise ValueError("candidate and control must cover the same months")
    x = np.log1p(np.column_stack([candidate.to_numpy(float), control.to_numpy(float)]))
    n = years * 12

    def stats(s: Floats) -> Floats:  # (..., months, 2) -> (..., 4)
        mean, sd = s.mean(axis=-2), s.std(axis=-2, ddof=1)
        med = capital * np.exp(n * mean)
        p5 = med * np.exp(Z05 * sd * np.sqrt(n))
        parts = (12 * mean, sd * np.sqrt(12), med, p5)
        return np.stack([v[..., 0] - v[..., 1] for v in parts], axis=-1)

    point = stats(x)
    sample = stats(x[block_indices(len(x), draws, block, seed)])
    got = [_interval(float(point[i]), sample[:, i], level) for i in range(4)]
    return Paired(*got)
