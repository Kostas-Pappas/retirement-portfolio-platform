"""Weekly EUR total returns of stocks, with the corrections a study needs (step 5.4b).

The stored tables are never changed. Three fixed rules are applied here, and every use is listed:

1. ``split error``: in one week the total return cannot be right given the price return: it is
   more than 30 points higher although the price hardly fell, or it lost more than half while the
   price did not. The price return is used for that week.
2. ``reversal``: a move by more than a factor of e that is undone in the next week (at most a
   fifth of it remains, in logs). Both weeks get half of the remaining move.
3. ``worthless``: a share whose prices end while it is an index member, after losing more than
   half in its last 13 weeks. Bloomberg's last exchange price is from before the collapse (Lehman
   Brothers: USD 3.65 on 2008-09-12), so the next week's return is -100%. Shares that end in any
   other way (a takeover) pay out their last price, and so do those listed as
   ``paid_after_collapse`` in the rules file (Bear Stearns was taken over). Total losses that this
   limit cannot see, because trading stopped before the price fell, are listed as ``total_loss``.

A share without a price in a week (a holiday, a suspension) keeps its last value. After a gap of
more than ``MAX_GAP_DAYS`` a ticker is a new listing: no return is taken across the gap.

Rule 2 looks one week ahead, so corrected returns must not feed a signal on that date.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
import pandas as pd

PAYOUT_GAP = 0.30
PRICE_HARDLY_FELL = -0.15
REVERSAL_LOG = 1.0
REVERSAL_LEFT = 0.2
COLLAPSE = -0.5
COLLAPSE_WEEKS = 13
MAX_GAP_DAYS = 366
MEMBER_DAYS = 140  # prices ended this soon after a list date: the share was still a member


@dataclass(frozen=True)
class StockReturns:
    """``ret``: weekly simple EUR returns, one row per Friday, one column per company.

    A return is NaN before the first price and after the last one. ``log`` lists corrections.
    """

    ret: pd.DataFrame
    log: pd.DataFrame


def weekly_returns_eur(
    tables: dict[str, pd.DataFrame],
    paid_after_collapse: Collection[str] = (),
    total_loss: Collection[str] = (),
) -> StockReturns:
    w = tables["weekly"].sort_values(["id", "date"], kind="stable").reset_index(drop=True)
    first = _first_of_listing(w)
    tr = np.log(w["tr"] / w["tr"].shift()).mask(first)
    px = np.log(w["px"] / w["px"].shift()).mask(first)
    log = []

    gap = np.expm1(tr) - np.expm1(px)
    wrong = (gap > PAYOUT_GAP) & (np.expm1(px) > PRICE_HARDLY_FELL)
    wrong |= (np.expm1(tr) < COLLAPSE) & (np.expm1(px) > PRICE_HARDLY_FELL)
    log.append(_entries(w[wrong], "split error", tr[wrong], px[wrong]))
    r = tr.mask(wrong, px)

    nxt = r.shift(-1).mask(first.shift(-1, fill_value=True))
    back = (r.abs() > REVERSAL_LOG) & (nxt.abs() > (1 - REVERSAL_LEFT) * r.abs())
    back &= np.sign(nxt).eq(-np.sign(r)) & ((r + nxt).abs() <= REVERSAL_LEFT * r.abs())
    log.append(_entries(w[back], "reversal", r[back], (r + nxt)[back] / 2))
    after = back.shift(1, fill_value=False)
    half = (r + nxt) / 2
    r = r.mask(back, half).mask(after, half.shift(1))

    w["r"] = r.fillna(0.0)
    fx = _fx_on(tables["fx"], w, tables["reference"])
    dfx = np.log(fx / fx.shift()).mask(first).fillna(0.0)
    w["eur"] = w["r"] - dfx  # fx is in currency units for one euro
    w["friday"] = w["date"] + pd.to_timedelta(4 - w["date"].dt.weekday, unit="D")
    level = w.assign(level=w.groupby("id")["eur"].cumsum())
    level = level.pivot(index="friday", columns="id", values="level")
    weeks = pd.date_range(level.index.min(), level.index.max(), freq="W-FRI")
    level = level.reindex(weeks)
    held = level.ffill().where(level.bfill().notna())
    ret = np.expm1(held.diff())

    done = ended(tables)
    lost = done["fall"].lt(COLLAPSE) & done["was_member"] & ~done["id"].isin(paid_after_collapse)
    lost |= done["id"].isin(total_loss)
    ends = done.loc[lost, ["id", "date", "friday"]]
    for r_ in ends.itertuples(index=False):
        k = ret.index.get_indexer([r_.friday])[0] + 1
        if k < len(ret):
            ret.iloc[k, ret.columns.get_loc(r_.id)] = -1.0
    log.append(ends.assign(rule="worthless", before=0.0, used=-1.0).drop(columns="friday"))
    return StockReturns(ret, pd.concat(log, ignore_index=True)[["rule", "id", "date", "before",
                                                                "used"]])  # fmt: skip


def weekly_payouts(tables: dict[str, pd.DataFrame], log: pd.DataFrame) -> pd.DataFrame:
    """The part of each week's return that was paid out: total less price return, never negative.
    Same shape as ``StockReturns.ret``. Weeks with a correction in ``log``, and the week after,
    count as 0."""
    w = tables["weekly"].sort_values(["id", "date"], kind="stable").reset_index(drop=True)
    first = _first_of_listing(w)
    paid = (w["tr"] / w["tr"].shift() - w["px"] / w["px"].shift()).mask(first)
    fixed = pd.MultiIndex.from_frame(log[["id", "date"]])
    wrong = pd.Series(pd.MultiIndex.from_frame(w[["id", "date"]]).isin(fixed), index=w.index)
    wrong |= wrong.shift(1, fill_value=False) & ~first
    w["paid"] = paid.clip(lower=0.0).mask(wrong, 0.0).fillna(0.0)
    w["friday"] = w["date"] + pd.to_timedelta(4 - w["date"].dt.weekday, unit="D")
    out = w.pivot(index="friday", columns="id", values="paid")
    weeks = pd.date_range(out.index.min(), out.index.max(), freq="W-FRI")
    return out.reindex(weeks).fillna(0.0)


def _first_of_listing(w: pd.DataFrame) -> pd.Series:
    """The first row of every company, and of a ticker used again after a long gap."""
    gap = w["date"].diff().dt.days > MAX_GAP_DAYS
    return w["id"].ne(w["id"].shift()) | gap


def _entries(rows: pd.DataFrame, rule: str, before: pd.Series, used: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({"rule": rule, "id": rows["id"], "date": rows["date"],
                         "before": np.expm1(before), "used": np.expm1(used)})  # fmt: skip


def _fx_on(fx: pd.DataFrame, w: pd.DataFrame, ref: pd.DataFrame) -> pd.Series:
    """Currency units per euro for each weekly row (the last rate on or before its date)."""
    code = w["currency"] if "currency" in w.columns else pd.Series(None, index=w.index)
    code = code.fillna(w["id"].map(ref.set_index("id")["crncy"])).str.upper()
    got = pd.Series(np.nan, index=w.index).mask(code.eq("EUR"), 1.0)
    for ccy, days in w.loc[code.ne("EUR")].groupby(code)["date"]:
        rate = fx[fx["currency"].eq(ccy)].set_index("date")["per_eur"].sort_index()
        if len(rate):
            got.loc[days.index] = rate.reindex(days, method="ffill").to_numpy()
    if got.isna().any():
        ids = sorted(set(w.loc[got.isna(), "id"]))
        raise ValueError(f"no exchange rate for {len(ids)} companies, e.g. {ids[:5]}")
    return got


def ended(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Companies whose prices end before the data do: id, date and friday of the last price, px,
    its fall from the highest of the last 13 weeks, and whether it was still an index member."""
    w = tables["weekly"].sort_values(["id", "date"], kind="stable")
    w = w.assign(friday=w["date"] + pd.to_timedelta(4 - w["date"].dt.weekday, unit="D"))
    last = w.groupby("id").tail(1).set_index("id")[["date", "friday", "px"]]
    last["fall"] = last["px"] / w.groupby("id").tail(COLLAPSE_WEEKS).groupby("id")["px"].max() - 1
    listed = tables["members"].groupby("id")["list_date"].max().reindex(last.index)
    last["was_member"] = (last["friday"] - listed).dt.days <= MEMBER_DAYS
    last = last[last["friday"] < last["friday"].max() - pd.Timedelta(days=21)]
    return last.reset_index()


def cap_weighted(e: pd.DataFrame, ret: pd.DataFrame, *, equal: bool = False) -> pd.Series:
    """Weekly returns of all companies in ``e`` (list_date, id, market_cap_eur), held in
    proportion to their size (or equally) and renewed at every list. Proceeds of a share that
    ends stay in cash until the next list. A list is bought at the end of its week, so no return
    from before the list date is used."""
    out = []
    dates = [pd.Timestamp(d) for d in sorted(e["list_date"].unique())]
    buy = [d + pd.Timedelta(days=(4 - d.weekday()) % 7) for d in dates]
    for k, d in enumerate(dates):
        x = e[e["list_date"].eq(d) & e["market_cap_eur"].gt(0) & e["id"].isin(ret.columns)]
        size = x.set_index("id")["market_cap_eur"].astype(float)
        weight = pd.Series(1.0, index=size.index) if equal else size
        weight = weight / weight.sum()
        stop = buy[k + 1] if k + 1 < len(dates) else ret.index[-1]
        block = ret.loc[(ret.index > buy[k]) & (ret.index <= stop), weight.index].fillna(0.0)
        if len(block):
            value = (1 + block).cumprod() @ weight
            out.append(value / value.shift(fill_value=1.0) - 1)
    return pd.concat(out)
