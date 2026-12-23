"""Risk estimates from weekly returns: static, conditional, and matching scenarios (step 5.7b).

* ``static``: Ledoit-Wolf, the baseline of M2-05.
* ``conditional``: recent weeks count more (half-lives for volatility and for correlation), the
  matrix is reduced to a few common factors plus each fund's own risk, and it is averaged with the
  static one.
* Scenarios: the same weeks, rescaled so that their mean is zero and their covariance is exactly the
  risk estimate in use. A variance and a shortfall portfolio then see the same inputs.

Covariances are per week.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.covariance import LedoitWolf

Floats = NDArray[np.float64]


@dataclass(frozen=True)
class Settings:
    months: int = 60
    min_months: int = 36
    half_life_vol: float = 26.0  # weeks
    half_life_corr: float = 52.0
    factors: int = 3
    static_share: float = 0.5
    es_level: float = 0.95
    linkage: str = "single"  # HRP
    semivar_hurdle: float = 0.0  # per year


def volatility(x: Floats, half_life: float) -> float:
    """Of one weekly return series, per year; recent weeks weigh more."""
    d = _demeaned(x)[:, None]
    return float(np.sqrt(_weighted_cov(d, half_life)[0, 0] * 52))


def _demeaned(x: Floats) -> Floats:
    return np.asarray(x - x.mean(axis=0), dtype=np.float64)


def static_cov(x: Floats) -> Floats:
    return np.asarray(LedoitWolf().fit(x).covariance_, dtype=np.float64)


def _weighted_cov(x: Floats, half_life: float) -> Floats:
    """Mean-zero covariance; the last row weighs most."""
    w = 0.5 ** (np.arange(len(x))[::-1] / half_life)
    return np.asarray((x * (w / w.sum())[:, None]).T @ x, dtype=np.float64)


def _factor_form(cov: Floats, factors: int) -> Floats:
    """The largest principal components plus a diagonal; the variances stay as they are."""
    sd = np.sqrt(np.diag(cov))
    values, vectors = np.linalg.eigh(cov / np.outer(sd, sd))
    top = vectors[:, -factors:] * np.sqrt(np.maximum(values[-factors:], 0.0))
    corr = top @ top.T
    np.fill_diagonal(corr, 1.0)
    return np.asarray(corr * np.outer(sd, sd), dtype=np.float64)


def conditional_cov(x: Floats, s: Settings) -> Floats:
    d = _demeaned(x)
    vol = np.sqrt(np.diag(_weighted_cov(d, s.half_life_vol)))
    c = _weighted_cov(d, s.half_life_corr)
    corr = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
    recent = _factor_form(corr * np.outer(vol, vol), min(s.factors, x.shape[1] - 1))
    return s.static_share * static_cov(x) + (1 - s.static_share) * recent


def _root(cov: Floats, power: float) -> Floats:
    values, vectors = np.linalg.eigh(cov)
    if values[0] <= 0:
        raise ValueError("the covariance is not positive definite")
    return np.asarray((vectors * values**power) @ vectors.T, dtype=np.float64)


def scenarios(x: Floats, cov: Floats) -> Floats:
    d = _demeaned(x)
    own = d.T @ d / len(d)
    return np.asarray(d @ _root(own, -0.5) @ _root(cov, 0.5), dtype=np.float64)


def window(weekly: pd.DataFrame, day: pd.Timestamp, s: Settings) -> pd.DataFrame:
    """The weeks that ended before ``day``, at most ``months`` back; refuses too short a history."""
    past = weekly[weekly.index < day]
    got = past[past.index >= day - pd.DateOffset(months=s.months)].dropna()
    if len(got) < s.min_months * 52 / 12 - 2:
        raise ValueError(f"{day.date()}: only {len(got)} weeks of returns")
    return got


def estimate(x: Floats, risk: str, s: Settings) -> Floats:
    if risk == "static":
        return static_cov(x)
    if risk == "conditional":
        return conditional_cov(x, s)
    raise ValueError(f"unknown risk estimate {risk}")
