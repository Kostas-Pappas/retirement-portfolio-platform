"""How much of a best result may be luck: diagnostics, not gates (M2-08, step 5.7b).

* Deflated Sharpe Ratio (Bailey and Lopez de Prado 2014): the probability that the true Sharpe ratio
  is above what the best of ``n`` worthless trials would show, given skewness and fat tails. Trials
  that resemble each other count as separate ones here, which makes the figure too strict.
* Probability of Backtest Overfitting (Bailey et al. 2017): the history is cut into blocks; over
  every way to use half of them for choosing, how often does the chosen strategy land in the lower
  half on the rest?
"""

from __future__ import annotations

from itertools import combinations
from statistics import NormalDist

import numpy as np
import pandas as pd

_N = NormalDist()
EULER = 0.5772156649015329


def expected_best(sharpes: pd.Series) -> float:
    """Expected highest Sharpe ratio among as many trials without any true return."""
    n = len(sharpes)
    if n < 2:
        return 0.0
    z = (1 - EULER) * _N.inv_cdf(1 - 1 / n) + EULER * _N.inv_cdf(1 - 1 / (n * np.e))
    return float(sharpes.std() * z)


def deflated_sharpe(excess: pd.DataFrame) -> pd.Series:
    """One column of returns above cash per trial; the ratios are per period, not per year."""
    sr = excess.mean() / excess.std()
    x = (excess - excess.mean()) / excess.std(ddof=0)
    skew, kurt = (x**3).mean(), (x**4).mean()
    spread = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2)
    z = (sr - expected_best(sr)) * np.sqrt(len(excess) - 1) / spread
    return z.map(lambda v: _N.cdf(float(v)))


def overfit_probability(excess: pd.DataFrame, parts: int = 12) -> float:
    if parts % 2 or excess.shape[1] < 2:
        raise ValueError("needs an even number of parts and at least two trials")
    blocks = np.array_split(excess.to_numpy(float), parts)
    size = np.array([len(b) for b in blocks], dtype=float)
    total = np.array([b.sum(axis=0) for b in blocks])
    square = np.array([(b**2).sum(axis=0) for b in blocks])

    def sharpe(at: list[int]) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
        n = size[at].sum()
        mean = total[at].sum(axis=0) / n
        return np.asarray(mean / np.sqrt(square[at].sum(axis=0) / n - mean**2), dtype=np.float64)

    low = 0
    halves = list(combinations(range(parts), parts // 2))
    for chosen in halves:
        best = int(np.argmax(sharpe(list(chosen))))
        rest = sharpe([i for i in range(parts) if i not in chosen])
        rank = float((rest < rest[best]).sum() + 1) / (len(rest) + 1)  # 0..1, best is near 1
        low += rank <= 0.5
    return low / len(halves)
