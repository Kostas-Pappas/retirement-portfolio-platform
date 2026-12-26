"""Ingest of a stock bundle (step 5.4b): raw answers -> clean tables, with checks.

Tables, one Parquet file each in a run of kind ``ingest-stocks``:

* ``members``: index, region, list_date, id, weight (only where Bloomberg gives one);
* ``weekly``: id, date (last trading day of the week), tr (total-return index in the share's own
  currency, windows chained), px (price, adjusted for splits only) and the currency of the price;
* ``monthly``: id, month, market_cap_eur, traded_value_eur (average per day), trading_days;
* ``reference``: one row per company, today's values: name, currency, country, sector, status;
* ``exits``: id, effective_date of a delisting;
* ``fx``: currency, date, per_eur (units of that currency for one euro).

Every row that a decision may use has ``available_at``. Reference data are today's values and
carry the download time, so a sector or country used in the past is a known approximation.

A bundle covers its whole history, so the newest one is used on its own; bundles are not merged.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from rpp.data.bundle import Bundle, QueryRecord
from rpp.data.validate.issues import Issue, Severity

STOCKS_KIND = "ingest-stocks"
SECTOR_FIELDS = ("gics_sector_name", "bics_level_1_sector_name", "industry_sector")


@dataclass(frozen=True)
class StockThresholds:
    min_list_share: float = 0.95  # lists found per required index; fewer blocks the bundle
    max_list_change: float = 0.10  # change in the number of members from one quarter to the next
    min_covered: float = 0.98  # members with a weekly value near the list date: below, a warning
    min_covered_critical: float = 0.90  # below, the bundle is blocked
    near_days: int = 14
    max_week_move: float = 1.0  # absolute log return of one week (x 2.7) to look at
    dividend_range: tuple[float, float] = (-0.02, 0.30)  # total minus price return in one week
    max_bad_share: float = 0.01  # companies with impossible prices before the bundle is blocked
    max_without_data: float = 0.01  # downloaded companies without any price, return or size
    max_examples: int = 8

    def as_json(self) -> dict[str, Any]:
        return asdict(self)


def is_stock_bundle(bundle: Bundle) -> bool:
    return bool(bundle.manifest["spec"].get("kind") == "stocks")


def _raw(bundle: Bundle, q: QueryRecord) -> pd.DataFrame:
    """One answer with columns id, date (or NaT) and value, plus the others in lower case."""
    assert q.file is not None
    df = pd.read_parquet(bundle.root / q.file)
    value = q.response_name if q.response_name in df.columns else None
    if value is None:
        raise ValueError(f"no value column among {list(df.columns)}")
    out = df.rename(columns={c: str(c).lower() for c in df.columns if c != value})
    out = out.rename(columns={value: "value"})
    if "id" not in out.columns:
        raise ValueError(f"no ID column among {list(df.columns)}")
    out["id"] = out["id"].astype(str)
    out["date"] = pd.to_datetime(out["date"]).dt.normalize() if "date" in out.columns else pd.NaT
    return out


def normalize_stocks(
    bundle: Bundle, th: StockThresholds, ingested_at: datetime
) -> tuple[dict[str, pd.DataFrame], list[Issue]]:
    issues: list[Issue] = []
    raw: dict[tuple[str, str], list[pd.DataFrame]] = {}
    for q in bundle.queries:
        if q.dataset == "accounts":
            continue  # a probe, read by hand
        if q.status != "ok":
            if q.dataset != "members":  # missing lists are judged per index below
                issues.append(
                    Issue(
                        "query_failed",
                        Severity.WARNING,
                        f"{q.query_id}: no answer for {len(q.ids)} securities ({q.error})",
                        id=q.ids[0] if len(q.ids) == 1 else None,
                        count=len(q.ids),
                    )
                )
            continue
        try:
            part = _raw(bundle, q)
        except ValueError as e:
            issues.append(Issue("schema", Severity.CRITICAL, f"{q.query_id}: {e}"))
            continue
        if q.dataset == "members":
            part = part.assign(index=q.ids[0], list_date=pd.Timestamp(q.field))
        raw.setdefault((q.dataset, q.field), []).append(part.assign(part=q.query_id))
    need = ("members", "market_cap", "total_return", "price", "traded_value", "delistings")
    have = {d for d, _ in raw}
    for d in (*need, "reference"):  # exchange rates are judged by the companies' currencies below
        if d not in have:
            issues.append(Issue("schema", Severity.CRITICAL, f"the bundle has no {d} data"))
    if any(i.severity is Severity.CRITICAL for i in issues):
        return {}, issues

    def table(dataset: str) -> pd.DataFrame:
        parts = [p for (d, _), ps in raw.items() if d == dataset for p in ps]
        if not parts:
            return pd.DataFrame(
                {"id": pd.Series(dtype=str), "date": pd.to_datetime([]), "value": []}
            )
        return pd.concat(parts, ignore_index=True)

    created = pd.Timestamp(bundle.manifest["created_at"])
    created = created.tz_localize("UTC") if created.tzinfo is None else created
    members = _members(bundle, table("members"))
    weekly, more = _weekly(table("total_return"), table("price"), th)
    issues += more
    tables = {
        "members": members,
        "weekly": weekly,
        "monthly": _monthly(table("market_cap"), table("traded_value")),
        "reference": _reference({f: ps for (d, f), ps in raw.items() if d == "reference"}),
        "exits": _exits(table("delistings")),
        "fx": _fx(table("fx")),
    }
    for name, day in (("members", "list_date"), ("weekly", "date"), ("monthly", "month"),
                      ("fx", "date")):  # fmt: skip
        t = tables[name]
        t[day] = t[day].astype("datetime64[ns]")  # pandas versions differ in the unit they read
        t["available_at"] = t[day].dt.tz_localize("UTC") + pd.Timedelta(days=1)
    tables["reference"]["available_at"] = created
    issues += check_stocks(bundle, tables, th)
    for t in tables.values():
        t.insert(0, "bundle_id", bundle.bundle_id)
        t["ingested_at"] = pd.Timestamp(ingested_at)
    return tables, issues


def _members(bundle: Bundle, m: pd.DataFrame) -> pd.DataFrame:
    region = {i["id"]: i["region"] for i in bundle.manifest["spec"]["indices"]}
    m = m[m["id"].str.endswith(" Equity") & ~m["id"].str.contains("'")]
    w = pd.to_numeric(m["weights"], errors="coerce") / 100 if "weights" in m.columns else np.nan
    out = pd.DataFrame({"index": m["index"], "region": m["index"].map(region),
                        "list_date": m["list_date"], "id": m["id"], "weight": w})  # fmt: skip
    out["weight"] = out["weight"].where(out["weight"] > 0)
    out = out.drop_duplicates(["index", "list_date", "id"])
    return out.sort_values(["index", "list_date", "id"]).reset_index(drop=True)


def _weekly(
    tr: pd.DataFrame, px: pd.DataFrame, th: StockThresholds
) -> tuple[pd.DataFrame, list[Issue]]:
    issues: list[Issue] = []
    parts = []
    for t, name in ((tr, "total return"), (px, "price")):
        v = pd.to_numeric(t["value"], errors="coerce")
        bad = ~(v > 0) | ~np.isfinite(v)
        n, total = t.loc[bad, "id"].nunique(), t["id"].nunique()
        if n:
            sev = Severity.CRITICAL if n > th.max_bad_share * total else Severity.WARNING
            ids = sorted(set(t.loc[bad, "id"]))[: th.max_examples]
            issues.append(
                Issue(
                    "bad_value",
                    sev,
                    f"{name}: values that are not positive numbers for {n} of {total} companies, "
                    f"left out: {ids}",
                    count=int(bad.sum()),
                )
            )
        parts.append(t.assign(value=v)[~bad])
    chained, more = chain_windows(parts[0], parts[1])
    issues += more
    p = parts[1].drop_duplicates(["id", "date"])
    p = p.assign(currency=p["currency"] if "currency" in p.columns else None)
    p = p[["id", "date", "value", "currency"]].rename(columns={"value": "px"})
    out = chained.merge(p, on=["id", "date"], how="left")
    return out.sort_values(["id", "date"]).reset_index(drop=True), issues


def chain_windows(tr: pd.DataFrame, px: pd.DataFrame) -> tuple[pd.DataFrame, list[Issue]]:
    """Join each company's total-return windows (columns id, date, value, part) into one series.

    Bloomberg restarts the index in every request. Each later window is scaled to equal the
    series so far on the last day both have. Where they share no day (a share suspended for more
    than the overlap), the later window is linked with the price change across the gap instead,
    so only a dividend paid during the suspension is missed; that is reported.
    """
    issues: list[Issue] = []
    out = []
    price = px.drop_duplicates(["id", "date"]).set_index(["id", "date"])["value"]
    first = tr.groupby(["id", "part"])["date"].transform("min")
    tr = tr.assign(first=first).sort_values(["id", "first", "date"], kind="stable")
    for sid, g in tr.groupby("id", sort=False):
        windows = [w for _, w in g.groupby("part", sort=False)]
        day = windows[0]["date"].to_numpy()
        val = windows[0]["value"].to_numpy(float)
        for w in windows[1:]:
            d, v = w["date"].to_numpy(), w["value"].to_numpy(float)
            _, i, j = np.intersect1d(day, d, return_indices=True)
            if len(i):
                factor = val[i[-1]] / v[j[-1]]
            else:
                p0, p1 = price.get((sid, day[-1])), price.get((sid, d[0]))
                gap = f"{pd.Timestamp(day[-1]).date()} to {pd.Timestamp(d[0]).date()}"
                if p0 is None or p1 is None:
                    issues.append(
                        Issue("chain_gap", Severity.WARNING,
                              f"no price to link the return index over {gap}: later weeks are "
                              "left out", id=str(sid), count=len(d))
                    )  # fmt: skip
                    break
                factor = val[-1] * float(p1) / float(p0) / v[0]
                issues.append(
                    Issue("chain_by_price", Severity.INFO,
                          f"return index linked with the price change over {gap}", id=str(sid))
                )  # fmt: skip
            new = d > day[-1]
            day, val = np.concatenate([day, d[new]]), np.concatenate([val, v[new] * factor])
        out.append(pd.DataFrame({"id": sid, "date": day, "tr": val}))
    chained = pd.concat(out, ignore_index=True)
    # A window that ends in mid-week leaves a value that is not that week's last one.
    week = chained["date"] - pd.to_timedelta(chained["date"].dt.weekday, unit="D")
    return chained[~chained.assign(week=week).duplicated(["id", "week"], keep="last")], issues


def _monthly(cap: pd.DataFrame, traded: pd.DataFrame) -> pd.DataFrame:
    end = cap["date"].dt.to_period("M").dt.end_time.dt.normalize()
    c = cap.assign(month=end, v=pd.to_numeric(cap["value"], errors="coerce")).dropna(subset=["v"])
    c = c.sort_values(["id", "date"]).drop_duplicates(["id", "month"], keep="last")
    # A month cut by a query window has two parts: join them by their number of days.
    t = traded.assign(v=pd.to_numeric(traded["value"], errors="coerce") * traded["days"])
    t = t.groupby(["id", "date"], as_index=False)[["v", "days"]].sum()
    t["v"] /= t["days"]
    out = c[["id", "month", "v"]].rename(columns={"v": "market_cap_eur"}).merge(
        t.rename(columns={"date": "month", "v": "traded_value_eur", "days": "trading_days"}),
        on=["id", "month"], how="outer",
    )  # fmt: skip
    return out.sort_values(["id", "month"]).reset_index(drop=True)


def _reference(parts: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    cols = []
    for name, ps in parts.items():
        v = pd.concat(ps, ignore_index=True).drop_duplicates("id").set_index("id")["value"]
        v = v.map(lambda x: None if x is None or x != x or not str(x).strip() else str(x).strip())
        cols.append(v.rename(name))
    out = pd.concat(cols, axis=1)
    out["sector"], out["sector_source"] = None, None
    for f in SECTOR_FIELDS:  # GICS first; Bloomberg's own classes where GICS is missing
        if f in out.columns:
            use = out["sector"].isna() & out[f].notna()
            out.loc[use, "sector"] = out.loc[use, f]
            out.loc[use, "sector_source"] = f
    return out.rename_axis("id").reset_index()


def _exits(d: pd.DataFrame) -> pd.DataFrame:
    e = pd.DataFrame({"id": d["id"], "effective_date": pd.to_datetime(d["effective_date"])})
    e = e.dropna().sort_values(["id", "effective_date"]).drop_duplicates("id", keep="last")
    return e.reset_index(drop=True)


def _fx(f: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"currency": f["id"].str[3:6], "date": f["date"],
                        "per_eur": pd.to_numeric(f["value"], errors="coerce")})  # fmt: skip
    out = out[out["per_eur"] > 0].drop_duplicates(["currency", "date"])
    return out.sort_values(["currency", "date"]).reset_index(drop=True)


# ---- checks --------------------------------------------------------------------------------


def coverage(
    members: pd.DataFrame, weekly: pd.DataFrame, chosen_ids: Collection[str], near_days: int
) -> pd.DataFrame:
    """Share of each list whose companies have a weekly return and price near the list date.

    Only companies the downloader chose count: the others were too small on every list date.
    """
    chosen = members[members["id"].isin(chosen_ids)].sort_values("list_date")
    w = weekly.loc[weekly["px"].notna(), ["id", "date"]].sort_values("date")
    m = pd.merge_asof(chosen, w, left_on="list_date", right_on="date", by="id",
                      direction="nearest", tolerance=pd.Timedelta(days=near_days))  # fmt: skip
    g = m.assign(ok=m["date"].notna()).groupby(["index", "list_date"])["ok"]
    return g.agg(["mean", "size"]).rename(columns={"mean": "covered", "size": "n"}).reset_index()


def check_stocks(
    bundle: Bundle, t: dict[str, pd.DataFrame], th: StockThresholds
) -> list[Issue]:  # fmt: skip
    spec = bundle.manifest["spec"]
    out: list[Issue] = []
    lists = t["members"].groupby(["index", "list_date"]).size()
    dates = pd.to_datetime(spec["list_dates"])
    for ix in spec["indices"]:
        n = lists[ix["id"]] if ix["id"] in lists.index.get_level_values(0) else pd.Series(dtype=int)
        gone = [str(d.date()) for d in dates if d not in n.index]
        if gone:
            short = len(gone) > (1 - th.min_list_share) * len(dates)
            sev = Severity.CRITICAL if ix.get("required") and short else Severity.WARNING
            out.append(Issue("lists_missing", sev, f"{len(gone)} of {len(dates)} member lists are "
                             f"missing, e.g. {gone[: th.max_examples]}", id=ix["id"],
                             count=len(gone)))  # fmt: skip
        step = n.pct_change().abs()
        for d, x in step[step > th.max_list_change].items():
            out.append(Issue("list_size_jump", Severity.WARNING, f"the number of members changed "
                             f"by {x:.0%} to {n[d]}", id=ix["id"],
                             value_date=str(d.date())))  # fmt: skip
    # What the downloader asked for, not what came back: a failed query must not hide itself.
    chosen = {i for q in bundle.queries if q.dataset == "reference" for i in q.ids}
    for what, table, col in (("return", "weekly", "tr"), ("price", "weekly", "px"),
                             ("market value", "monthly", "market_cap_eur")):  # fmt: skip
        gone = sorted(chosen - set(t[table].loc[t[table][col].notna(), "id"]))
        if gone:
            sev = Severity.CRITICAL if len(gone) > th.max_without_data * len(chosen) else (
                Severity.WARNING)  # fmt: skip
            out.append(Issue("companies_without_data", sev, f"no {what} at all for {len(gone)} of "
                             f"{len(chosen)} downloaded companies: {gone[: th.max_examples]}",
                             count=len(gone)))  # fmt: skip
    cov = coverage(t["members"], t["weekly"], chosen, th.near_days)
    for r in cov[cov["covered"] < th.min_covered].itertuples(index=False):
        sev = Severity.CRITICAL if r.covered < th.min_covered_critical else Severity.WARNING
        out.append(Issue("members_without_prices", sev, f"only {r.covered:.1%} of {r.n} companies "
                         "have a value near the list date", id=str(r.index),
                         value_date=str(r.list_date.date())))  # fmt: skip
    w = t["weekly"]
    if w.duplicated(["id", "date"]).any():
        out.append(Issue("duplicate_key", Severity.CRITICAL, "two weekly values for one day"))
    out += _moves(w, th)
    ref = t["reference"].set_index("id")
    known = {*t["fx"]["currency"], "EUR"}
    odd = ref.index[~ref["crncy"].fillna("").str.upper().isin(known)]
    if len(odd):
        many = len(odd) > (1 - th.min_covered) * len(ref)
        out.append(Issue("currency_unknown", Severity.CRITICAL if many else Severity.WARNING,
                         f"{len(odd)} companies without a "
                         f"usable currency: {list(odd[: th.max_examples])}",
                         count=len(odd)))  # fmt: skip
    none = ref.index[ref["sector"].isna()]
    if len(none):
        out.append(Issue("sector_missing", Severity.INFO, f"{len(none)} of {len(ref)} companies "
                         "have no sector", count=len(none)))  # fmt: skip
    return out


def _moves(w: pd.DataFrame, th: StockThresholds) -> list[Issue]:
    """Weekly moves that are more likely a data error than a market move, for a look by hand."""
    out = []
    same = w["id"].eq(w["id"].shift())
    r = np.log(w["tr"] / w["tr"].shift()).where(same)
    p = np.log(w["px"] / w["px"].shift()).where(same)
    big = r.abs() > th.max_week_move
    lo, hi = th.dividend_range
    gap = np.expm1(r) - np.expm1(p)
    for rule, mask, what in (
        ("weekly_move", big, f"weekly returns beyond a factor of {np.exp(th.max_week_move):.1f}"),
        ("dividend_implausible", (gap < lo) | (gap > hi),
         f"weeks where total return minus price return is outside {lo:.0%} to {hi:.0%}"),
    ):  # fmt: skip
        if not mask.any():
            continue
        x = w[mask]
        ex = [f"{i} {d.date()} ({np.expm1(r[k]):+.0%})"
              for k, i, d in zip(x.index, x["id"], x["date"], strict=True)]  # fmt: skip
        out.append(Issue(rule, Severity.WARNING, f"{len(x)} {what}, in {x['id'].nunique()} "
                         f"companies: {ex[: th.max_examples]}", count=len(x)))  # fmt: skip
    return out
