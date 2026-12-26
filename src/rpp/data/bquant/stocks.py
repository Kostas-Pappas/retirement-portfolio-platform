"""Stock-list downloader (step 5.4b): runs INSIDE BQuant and writes a data bundle.

What to download depends on what Bloomberg answers, so the work goes in stages:

1. ``members``: the members of every index at every quarter end, including companies that were
   delisted later (D-06);
2. ``market_cap``: monthly market value in EUR of every company that was ever a member. Companies
   below the spec's minimum on all their list dates go no further (their market values stay in
   the bundle, so the choice can be checked);
3. ``reference``, ``delistings``, ``fx`` and the ``accounts`` probe;
4. ``total_return``, ``price`` and ``traded_value``, only for the date windows around each
   company's membership.

Daily series of thousands of companies are too big to leave BQuant, so they are reduced there by
two fixed rules, recorded per query in the manifest: ``last_per_week`` keeps each company's last
observation of every calendar week, unchanged; ``mean_per_month`` keeps the average and the
number of days. Everything else is stored as returned.

The download can be interrupted: running it again continues where it stopped (same spec, within
``RESUME_DAYS``). A query that fails is tried again and then split, so that one bad security does
not lose its batch.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from rpp.data.bquant.downloader import (
    BqlService,
    _as_date,
    _parquet_safe,
    _utc,
    _versions,
    date_windows,
    quarter_ends,
)
from rpp.data.bundle import FORMAT, FORMAT_VERSION, MANIFEST_NAME, RAW_DIR, sha256_file

STOCKS_DOWNLOADER_VERSION = "1.0.1"
KIND = "stocks"
PROGRESS = "progress.jsonl"
RESUME_DAYS = 3
# Bloomberg restarts a total-return index in every request, so windows overlap and are chained at
# ingest. Longer than for ETFs: a suspended share can miss several weeks.
OVERLAP_DAYS = 60
MARGIN_DAYS = 200  # prices kept before the first and after the last list date of a company
ATTEMPTS = 3
MAX_FAILURES = 12  # failures in a row that mean Bloomberg stopped answering, not a bad ticker

REFERENCE_ITEMS = (
    "name", "market_status", "crncy", "cntry_of_risk", "cntry_of_domicile", "gics_sector_name",
    "bics_level_1_sector_name", "industry_sector", "id_isin", "fundamental_ticker",
)  # fmt: skip
# dataset -> (BQL item, reduction). px_last is adjusted for splits only (the catalogue default),
# so total return minus price return is the dividend.
SERIES: dict[str, tuple[str, str]] = {
    "total_return": ("tot_return_index_gross_dvds(dates=range({a},{b}),fill=NA)", "last_per_week"),
    "price": ("px_last(dates=range({a},{b}),fill=NA,ca_adj=SPLITS)", "last_per_week"),
    "traded_value": ("turnover(dates=range({a},{b}),fill=NA,currency=EUR)", "mean_per_month"),
}


@dataclass(frozen=True)
class StockSpec:
    name: str
    start: date
    members_from: date
    end: date
    min_market_cap_eur: float
    indices: tuple[dict[str, Any], ...]
    text: str
    max_years: int = 10
    max_ids: int = 25
    max_list_ids: int = 200
    accounts_probe: tuple[str, ...] = ()

    @classmethod
    def from_yaml_text(cls, text: str, today: date | None = None) -> StockSpec:
        import yaml

        d = yaml.safe_load(text)
        if not isinstance(d, dict) or d.get("kind") != KIND:
            raise ValueError(f"spec must be a mapping with kind: {KIND}")
        indices = [dict(i) for i in d.get("indices") or []]
        ids = [i.get("id") for i in indices]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("indices must be listed, each once")
        for i in indices:
            if not str(i.get("id", "")).endswith(" Index") or "'" in i["id"]:
                raise ValueError(f"not an index id: {i.get('id')!r}")
            if not i.get("region"):
                raise ValueError(f"{i['id']}: region is missing")
        start, first = _as_date(d["start"]), _as_date(d["members_from"])
        end = _as_date(d["end"]) if d.get("end") else (today or date.today()) - timedelta(days=1)
        if not start <= first <= end:
            raise ValueError("needs start <= members_from <= end")
        spec = cls(
            name=str(d["name"]),
            start=start,
            members_from=first,
            end=end,
            min_market_cap_eur=float(d["min_market_cap_eur"]),
            indices=tuple(indices),
            text=text,
            max_years=int(d.get("max_years_per_query", 10)),
            max_ids=int(d.get("max_ids_per_query", 25)),
            max_list_ids=int(d.get("max_ids_per_list_query", 200)),
            accounts_probe=tuple(d.get("accounts_probe") or ()),
        )
        if min(spec.max_years, spec.max_ids, spec.max_list_ids) < 1:
            raise ValueError("query limits must be >= 1")
        return spec

    @property
    def list_dates(self) -> list[date]:
        """Quarter ends, moved back to a weekday."""
        return [
            d - timedelta(days=max(0, d.weekday() - 4))
            for d in quarter_ends(self.members_from, self.end)
        ]

    def as_json(self) -> dict[str, Any]:
        return {
            "kind": KIND,
            "name": self.name,
            "start": self.start.isoformat(),
            "members_from": self.members_from.isoformat(),
            "end": self.end.isoformat(),
            "min_market_cap_eur": self.min_market_cap_eur,
            "indices": list(self.indices),
            "list_dates": [d.isoformat() for d in self.list_dates],
            "max_years_per_query": self.max_years,
            "max_ids_per_query": self.max_ids,
            "max_ids_per_list_query": self.max_list_ids,
            "accounts_probe": list(self.accounts_probe),
            "securities": [],
        }


class NoMembers(RuntimeError):
    """Bloomberg answered with an empty list (a holiday): asking again does not help."""


def _quoted(ids: Iterable[str]) -> str:
    return "[" + ",".join(f"'{i}'" for i in ids) + "]"


def _batches(ids: list[str], n: int) -> list[list[str]]:
    return [ids[i : i + n] for i in range(0, len(ids), n)]


def reduce_rows(df: pd.DataFrame, value: str, how: str | None) -> pd.DataFrame:
    """Apply a named reduction to a daily response (columns ``ID``, ``DATE`` and ``value``)."""
    if how is None:
        return df
    day = pd.to_datetime(df["DATE"])
    v = pd.to_numeric(df[value], errors="coerce")
    df, day = df[v.notna()], day[v.notna()]
    if how == "last_per_week":
        order = day.sort_values(kind="stable").index
        week = day - pd.to_timedelta(day.dt.weekday, unit="D")
        last = ~pd.DataFrame({"i": df["ID"], "w": week}).loc[order].duplicated(keep="last")
        return df.loc[last.index[last]].sort_values(["ID", "DATE"]).reset_index(drop=True)
    if how == "mean_per_month":
        g = v[v.notna()].groupby([df["ID"], day.dt.to_period("M").dt.end_time.dt.normalize()])
        out = g.agg(["mean", "size"]).reset_index()
        out.columns = ["ID", "DATE", value, "DAYS"]
        return out
    raise ValueError(f"unknown reduction {how!r}")


@dataclass
class _Session:
    """One bundle being written: runs queries, keeps every answer and its record."""

    bq: BqlService
    work: Path
    log: Callable[[str], None]
    pause: float
    records: dict[str, dict[str, Any]] = field(default_factory=dict)
    failures: int = 0

    def __post_init__(self) -> None:
        p = self.work / PROGRESS
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # the line being written when the session stopped
                if r["status"] == "ok" and (self.work / r["file"]).is_file():
                    self._drop_parts(r["query_id"])
                    self.records[r["query_id"]] = r

    def query(
        self, qid: str, dataset: str, name: str, ids: list[str], item: str,
        *, required: bool, how: str | None = None, universe: str | None = None,
        final: bool = True,
    ) -> list[dict[str, Any]]:  # fmt: skip
        """Run one query. Returns the records it produced (several if it had to be split)."""
        done = [r for q, r in self.records.items() if q == qid or q.startswith(qid + "-")]
        if done and set(ids) == {i for r in done for i in r["ids"]}:
            return done
        text = f"get({item}) for({universe or _quoted(ids)})"
        rec: dict[str, Any] = {
            "query_id": qid, "dataset": dataset, "field": name, "ids": ids, "bql": text,
            "required": required, "reduction": how, "requested_at": _utc(), "file": None,
            "sha256": None, "rows": None, "rows_received": None, "columns": [],
            "response_name": None, "error": None,
        }  # fmt: skip
        for attempt in range(1, ATTEMPTS + 1):
            try:
                self._store(rec, text, how)
                return [rec]
            except Exception as e:
                rec.update(status="error", error=f"{type(e).__name__}: {str(e)[:500]}")
                if attempt < ATTEMPTS and len(ids) == 1 and not isinstance(e, NoMembers):
                    time.sleep(self.pause * attempt)
                elif attempt < ATTEMPTS and len(ids) > 1 and attempt == 1:
                    time.sleep(self.pause)
                else:
                    break
        if len(ids) > 1 and universe is None:
            half = len(ids) // 2
            args: dict[str, Any] = {"required": required, "how": how}
            return self.query(f"{qid}-a", dataset, name, ids[:half], item, **args) + self.query(
                f"{qid}-b", dataset, name, ids[half:], item, **args
            )
        if final:
            self._keep(rec)
            self.log(f"  {'ERROR' if required else 'failed'} {qid}: {rec['error']}")
            self.failures += 1
            if self.failures >= MAX_FAILURES:
                raise RuntimeError(
                    f"{self.failures} queries failed in a row, so Bloomberg is probably not "
                    "answering. Nothing is lost: run the same script again to continue."
                )
        return [rec]

    def _store(self, rec: dict[str, Any], text: str, how: str | None) -> None:
        resp = list(self.bq.execute(text))
        if len(resp) != 1:
            raise RuntimeError(f"expected 1 response item, got {len(resp)}")
        df = _parquet_safe(resp[0].df())
        if rec["dataset"] == "members" and df.empty:
            raise NoMembers("no members on this date")
        value = str(resp[0].name)
        rec["rows_received"] = len(df)
        if how is not None:
            upper = {str(c).upper(): str(c) for c in df.columns}
            if "ID" not in upper or "DATE" not in upper or value not in df.columns:
                raise RuntimeError(f"unexpected columns {list(df.columns)}")
            df = df.rename(columns={upper["ID"]: "ID", upper["DATE"]: "DATE"})
            df = reduce_rows(df, value, how)
        rel = f"{RAW_DIR}/{rec['query_id']}.parquet"
        df.to_parquet(self.work / rel, index=False, compression="zstd")
        rec.update(
            status="ok", file=rel, sha256=sha256_file(self.work / rel), rows=len(df),
            columns=[str(c) for c in df.columns], response_name=value, error=None,
        )  # fmt: skip
        self._drop_parts(rec["query_id"])
        self.failures = 0
        self._keep(rec)

    def _drop_parts(self, qid: str) -> None:
        """Forget the parts of a query that was split first and answered whole later: they would
        repeat its rows."""
        for q in [q for q in self.records if q.startswith(qid + "-")]:
            del self.records[q]

    def _keep(self, rec: dict[str, Any]) -> None:
        rec["completed_at"] = _utc()
        self.records[rec["query_id"]] = rec
        with (self.work / PROGRESS).open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def read(self, recs: Iterable[dict[str, Any]]) -> pd.DataFrame:
        parts = []
        for r in recs:
            if r["status"] != "ok" or not r["rows"]:
                continue
            df = pd.read_parquet(self.work / r["file"])
            ids = next(c for c in df.columns if str(c).upper() == "ID")
            dates = next((c for c in df.columns if str(c).upper() == "DATE"), None)
            part = pd.DataFrame({"id": df[ids].astype(str), "value": df[r["response_name"]]})
            part["date"] = pd.to_datetime(df[dates]) if dates else pd.NaT
            parts.append(part)
        if not parts:
            return pd.DataFrame({"id": [], "value": [], "date": []})
        return pd.concat(parts, ignore_index=True)


def _members(s: _Session, spec: StockSpec) -> pd.DataFrame:
    """Lists per index and quarter end: columns index, list_date (asked for), id."""
    out = []
    for ix in spec.indices:
        tag = ix["id"].split()[0].lower()
        failed = 0
        for d in spec.list_dates:
            if failed == 3 and not ix.get("required"):
                break  # an index this access does not have
            # A date without a list (a holiday) falls back to the days before it.
            for back in range(6):
                day = d - timedelta(days=back)
                recs = s.query(
                    f"members__{tag}__{d:%Y%m%d}", "members", d.isoformat(), [ix["id"]], "id()",
                    required=bool(ix.get("required")), final=back == 5 or not ix.get("required"),
                    universe=f"members('{ix['id']}',dates={day.isoformat()})",
                )  # fmt: skip
                if recs[0]["status"] == "ok" and recs[0]["rows"]:
                    break
                if not ix.get("required"):
                    break
            ids = s.read(recs)["id"]
            failed = 0 if len(ids) else failed + 1
            out.append(pd.DataFrame({"index": ix["id"], "list_date": pd.Timestamp(d), "id": ids}))
        got = [len(x) for x in out if len(x) and x["index"].iloc[0] == ix["id"]]
        s.log(f"  {ix['id']}: {len(got)} of {len(spec.list_dates)} lists, "
              f"{min(got, default=0)} to {max(got, default=0)} members")  # fmt: skip
    m = pd.concat(out, ignore_index=True)
    bad = m["id"].str.contains("'") | ~m["id"].str.endswith(" Equity")
    if bad.any():
        s.log(f"  left out {m.loc[bad, 'id'].nunique()} ids that are not plain equity tickers")
    return m[~bad]


def choose(members: pd.DataFrame, caps: pd.DataFrame, spec: StockSpec) -> list[str]:
    """Companies big enough on at least one of their own list dates, or in a ``keep_all`` index.

    ``caps`` holds month-end market values in EUR (id, date, value). A company without any market
    value is kept: missing data must not quietly remove it.
    """
    keep_all = {i["id"] for i in spec.indices if i.get("keep_all")}
    c = caps.assign(m=pd.to_datetime(caps["date"]).dt.to_period("M"))
    c["value"] = pd.to_numeric(c["value"], errors="coerce")
    c = c.dropna(subset=["value"]).groupby(["id", "m"], as_index=False)["value"].last()
    m = members.assign(m=members["list_date"].dt.to_period("M")).merge(
        c, on=["id", "m"], how="left"
    )
    big = set(m.loc[m["value"] >= spec.min_market_cap_eur, "id"])
    unknown = set(m["id"]) - set(m.loc[m["value"].notna(), "id"])
    return sorted(big | unknown | set(m.loc[m["index"].isin(keep_all), "id"]))


def run_stock_download(
    bq: BqlService, spec: StockSpec, out_dir: Path,
    *, log: Callable[[str], None] = print, pause: float = 5.0,
) -> Path:  # fmt: skip
    """Run (or continue) the download, write the bundle folder and its zip; return the zip."""
    t0 = time.time()
    sha = hashlib.sha256(spec.text.encode("utf-8")).hexdigest()
    work = out_dir / f"stocks-{sha[:12]}.partial"
    head = work / "head.json"
    if head.is_file():
        h = json.loads(head.read_text(encoding="utf-8"))
        age = datetime.now(UTC) - datetime.fromisoformat(h["created_at"])
        if age > timedelta(days=RESUME_DAYS) or h["version"] != STOCKS_DOWNLOADER_VERSION:
            shutil.rmtree(work)
        else:
            spec = StockSpec(**{**spec.__dict__, "end": date.fromisoformat(h["end"])})
            log(f"continuing the download started {h['created_at']}")
    if not head.is_file():
        (work / RAW_DIR).mkdir(parents=True, exist_ok=True)
        created = datetime.now(UTC)
        h = {
            "bundle_id": f"bq-{created:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}",
            "created_at": created.isoformat(timespec="seconds"),
            "end": spec.end.isoformat(),
            "version": STOCKS_DOWNLOADER_VERSION,
        }
        head.write_text(json.dumps(h), encoding="utf-8")
    s = _Session(bq, work, log, pause)

    log(f"1/4 past index members: {len(spec.indices)} indices, {len(spec.list_dates)} dates")
    members = _members(s, spec)
    everyone = sorted(set(members["id"]))
    if not everyone:
        raise RuntimeError("Bloomberg returned no index members at all")

    log(f"2/4 market value of {len(everyone)} companies")
    recs = []
    for w, (a, b) in enumerate(date_windows(spec.start, spec.end, spec.max_years)):
        for k, ids in enumerate(_batches(everyone, spec.max_list_ids)):
            item = f"cur_mkt_cap(dates=range({a},{b}),per=M,fill=PREV,currency=EUR)"
            recs += s.query(f"market_cap__{w}-{k:03d}", "market_cap", "cur_mkt_cap", ids, item,
                            required=True)  # fmt: skip
    chosen = choose(members, s.read(recs), spec)
    log(f"  {len(chosen)} companies are big enough on at least one list date")

    log("3/4 names, sectors, currencies, delistings, exchange rates")
    ccy = []
    for item in REFERENCE_ITEMS:
        for k, ids in enumerate(_batches(chosen, spec.max_list_ids)):
            got = s.query(f"reference__{item}__{k:03d}", "reference", item, ids, f"{item}()",
                          required=item == "crncy")  # fmt: skip
            ccy += got if item == "crncy" else []
    for k, ids in enumerate(_batches(chosen, spec.max_list_ids)):
        s.query(f"delistings__{k:03d}", "delistings", "delistings", ids,
                f"delistings(effective_date=range({spec.start},{spec.end}))",
                required=True)  # fmt: skip
    codes = {str(v).upper() for v in s.read(ccy)["value"].dropna()} - {"EUR", ""}
    for code in sorted(codes):
        for w, (a, b) in enumerate(date_windows(spec.start, spec.end, spec.max_years)):
            s.query(f"fx__{code.lower()}-{w}", "fx", "px_last", [f"EUR{code} Curncy"],
                    f"px_last(dates=range({a},{b}),fill=NA)", required=True)  # fmt: skip
    for n, status in enumerate(("", ",fa_filing_status=OR", ",fa_filing_status=MR")):
        for as_of in ("2012-03-31", "2026-06-30"):
            if spec.accounts_probe:
                item = (f"net_income(fa_period_type=A,fa_period_reference=2010,"
                        f"as_of_date={as_of},fa_act_est_data=A{status})")  # fmt: skip
                s.query(f"accounts__probe-{n}-{as_of[:4]}", "accounts", "net_income",
                        list(spec.accounts_probe), item, required=False)  # fmt: skip

    span = members[members["id"].isin(chosen)].groupby("id")["list_date"].agg(["min", "max"])
    margin = pd.Timedelta(days=MARGIN_DAYS)
    plan = []
    for name, (template, how) in SERIES.items():
        overlap = OVERLAP_DAYS if name == "total_return" else 0
        for w, (a, b) in enumerate(date_windows(spec.start, spec.end, spec.max_years, overlap)):
            live = (span["min"] - margin <= pd.Timestamp(b)) & (
                span["max"] + margin >= pd.Timestamp(a)
            )
            for k, ids in enumerate(_batches(sorted(span.index[live]), spec.max_ids)):
                plan.append((f"{name}__{w}-{k:03d}", name, ids, template.format(a=a, b=b), how))
    log(f"4/4 returns, prices and traded value: {len(plan)} queries")
    t1 = time.time()
    for n, (qid, name, ids, item, how) in enumerate(plan, 1):
        s.query(qid, name, item.split("(")[0], ids, item, required=name != "traded_value", how=how)
        if n % 50 == 0 or n == len(plan):
            left = (time.time() - t1) / n * (len(plan) - n) / 60
            log(f"  {n} of {len(plan)}, about {left:.0f} min left")
    zpath = _finish(s, spec, h, sha, out_dir)
    log(f"finished in {(time.time() - t0) / 60:.0f} min: {zpath}")
    return zpath


def _finish(s: _Session, spec: StockSpec, h: dict[str, Any], sha: str, out_dir: Path) -> Path:
    records = list(s.records.values())
    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "bundle_id": h["bundle_id"],
        "created_at": h["created_at"],
        "source": "bloomberg-bquant-bql",
        "downloader_version": f"stocks-{STOCKS_DOWNLOADER_VERSION}",
        "environment": _versions(),
        "spec_sha256": sha,
        "spec": spec.as_json(),
        "queries": records,
    }
    listed = {r["file"] for r in records if r["file"]}
    for p in (s.work / RAW_DIR).iterdir():  # a file whose record was cut off by an interruption
        if f"{RAW_DIR}/{p.name}" not in listed:
            p.unlink()
    (s.work / MANIFEST_NAME).write_text(json.dumps(manifest, default=str), encoding="utf-8")
    zpath = out_dir / f"{h['bundle_id']}.zip"
    tmp = zpath.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(s.work / MANIFEST_NAME, f"{h['bundle_id']}/{MANIFEST_NAME}")
        for rel in sorted(listed):
            zf.write(s.work / rel, f"{h['bundle_id']}/{rel}")
    os.replace(tmp, zpath)
    errors = [r for r in records if r["status"] != "ok"]
    s.log(f"bundle {h['bundle_id']}: {len(records)} queries, {len(errors)} failed "
          f"({sum(r['required'] for r in errors)} required), "
          f"{zpath.stat().st_size / 1e6:.0f} MB")  # fmt: skip
    shutil.rmtree(s.work)
    return zpath
