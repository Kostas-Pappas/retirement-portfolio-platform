"""EUR cash rate: explicit splice of rate series and ACT/360 compounding (decision D5-02).

Bloomberg-only (PK, 2026-12-16): unadjusted EONIA through 2019-09-30, EUR STR from 2019-10-01.
There is no pre-EUR STR series and no fallback: each segment is cut strictly to its own dates, so
EONIA after 2019-09-30 (then EUR STR + 8.5bp) can never fill a missing EUR STR day. A missing
fixing shows up in :func:`missing_fixings`; it is never filled from another series.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def splice(prices: pd.DataFrame, cash_cfg: dict[str, Any]) -> pd.DataFrame:
    """Daily fixings (% p.a.) from the configured segments: value_date, rate, source_id."""
    if cash_cfg.get("day_count") != "ACT/360":
        raise ValueError("only ACT/360 is supported")
    parts = []
    px = prices[prices["field"] == "px_last"]
    for seg in cash_cfg.get("base") or []:
        s = px[px["id"] == seg["id"]]
        d = pd.to_datetime(s["value_date"])
        keep = pd.Series(True, index=s.index)
        if seg.get("from"):
            keep &= d >= pd.Timestamp(seg["from"])
        if seg.get("to"):
            keep &= d <= pd.Timestamp(seg["to"])
        parts.append(
            pd.DataFrame(
                {"value_date": d[keep], "rate": s.loc[keep, "value"], "source_id": seg["id"]}
            )
        )
    if not parts:
        return pd.DataFrame(columns=["value_date", "rate", "source_id"])
    out = pd.concat(parts).sort_values("value_date").reset_index(drop=True)
    if out["value_date"].duplicated().any():
        raise ValueError("cash-rate segments overlap")
    return out


MAX_ACCRUAL_DAYS = 5  # longest TARGET closure: Maundy Thursday to Easter Tuesday


def compound_act360(fixings: pd.DataFrame) -> pd.Series:
    """Cash growth index (start = 1.0): each fixing accrues simple ACT/360 interest for the
    calendar days until the next fixing, compounded across fixings.

    Refuses to let a fixing accrue over a suspicious gap: more than ``MAX_ACCRUAL_DAYS``
    calendar days, or, where the source series changes (EONIA -> EUR STR), any missing weekday,
    so EONIA can never cover a missing EUR STR day.
    """
    f = fixings.sort_values("value_date")
    d = pd.to_datetime(f["value_date"]).to_numpy()
    days = np.diff(d).astype("timedelta64[D]").astype(float)
    src = (
        f["source_id"].astype(str).to_numpy()
        if "source_id" in f.columns
        else np.full(len(f), "", dtype=object)
    )
    for i in (int(k) for k in np.flatnonzero(days > 1)):
        lo, hi = pd.Timestamp(d[i]), pd.Timestamp(d[i + 1])
        crosses = bool(src[i] != src[i + 1])
        weekdays_between = len(pd.bdate_range(lo + pd.Timedelta(days=1), hi - pd.Timedelta(days=1)))
        if days[i] > MAX_ACCRUAL_DAYS or (crosses and weekdays_between):
            raise ValueError(
                f"fixing gap {lo.date()} -> {hi.date()} ({int(days[i])} days"
                f"{', across ' + str(src[i]) + ' -> ' + str(src[i + 1]) if crosses else ''}): "
                "fill the missing fixing in the data, never by accrual"
            )
    growth = 1.0 + f["rate"].to_numpy()[:-1] / 100.0 * days / 360.0
    index = np.concatenate([[1.0], np.cumprod(growth)])
    return pd.Series(index, index=pd.DatetimeIndex(d, name="value_date"), name="cash_index")


def missing_fixings(fixings: pd.DataFrame) -> pd.DatetimeIndex:
    """Weekdays between the first and last fixing that have no fixing.

    These include TARGET holidays (no fixing is published), so the list is for review, not an
    error by itself; a missing day is never filled from another series.
    """
    d = pd.DatetimeIndex(pd.to_datetime(fixings["value_date"]))
    if d.empty:
        return d
    return pd.bdate_range(d.min(), d.max()).difference(d)
