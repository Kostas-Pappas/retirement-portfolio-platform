"""Step 5.4b downloader: stages, reductions, splitting of bad batches and resuming."""

from __future__ import annotations

import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _fakestocks import ATHENS, BIG, GONE, HOLIDAY, SMALL, SPEC, FakeStocks, _Item

from rpp.data.bquant.parts import split_zip
from rpp.data.bquant.stocks import StockSpec, choose, reduce_rows, run_stock_download
from rpp.data.bundle import Bundle, open_bundle, safe_extract_zip


def _run(tmp: Path, bq: FakeStocks, spec: str = SPEC) -> Bundle:
    z = run_stock_download(bq, StockSpec.from_yaml_text(spec), tmp, log=lambda _: None, pause=0)
    return open_bundle(safe_extract_zip(z, tmp / "x"))


def _rows(b: Bundle, dataset: str) -> pd.DataFrame:
    return pd.concat(
        pd.read_parquet(b.root / q.file).assign(q=q.query_id)
        for q in b.queries
        if q.dataset == dataset and q.file
    )


def test_stages_and_choice(tmp_path: Path) -> None:
    b = _run(tmp_path, FakeStocks())
    lists = _rows(b, "members")
    # the holiday's list comes from the day before, kept under the quarter end
    q = next(q for q in b.queries if q.query_id == "members__big__20050930")
    assert "2005-09-29" in q.bql and q.field == HOLIDAY and q.rows == 5
    assert GONE in set(lists["ID"])  # a company that disappeared is in the early lists
    tr = _rows(b, "total_return")
    # the small company is left out, the small Athens one stays, the delisted one is there
    assert set(tr["ID"]) == {*BIG, ATHENS}
    assert SMALL in set(_rows(b, "market_cap")["ID"])
    assert tr.loc[tr["ID"] == GONE, "DATE"].max() == pd.Timestamp("2005-08-10")
    # the optional index failed three times and was then left alone
    none = [q for q in b.queries if q.query_id.startswith("members__none")]
    assert [q.status for q in none] == ["error"] * 3
    assert b.manifest["spec"]["kind"] == "stocks"
    assert not list(tmp_path.glob("*.partial"))


def test_overlapping_windows_share_weeks(tmp_path: Path) -> None:
    tr = _rows(_run(tmp_path, FakeStocks()), "total_return")
    one = tr[tr["ID"] == BIG[0]]
    first = one.loc[one["q"].str.startswith("total_return__0"), "DATE"]
    second = one.loc[one["q"].str.startswith("total_return__1"), "DATE"]
    assert len(set(first) & set(second)) >= 7


def test_bad_id_does_not_lose_its_batch(tmp_path: Path) -> None:
    b = _run(tmp_path, FakeStocks(poison=BIG[1]))
    px = _rows(b, "price")
    assert set(px["ID"]) == {*BIG, ATHENS} - {BIG[1]}
    bad = [q for q in b.queries if q.dataset == "price" and q.status == "error"]
    assert bad and all(q.ids == (BIG[1],) for q in bad)
    assert not px.duplicated(["ID", "DATE"]).any()


@pytest.mark.parametrize("stop", [3, 20, 45])
def test_interrupted_download_continues(tmp_path: Path, stop: int) -> None:
    whole = _run(tmp_path / "a", FakeStocks(poison=BIG[1]))
    (tmp_path / "b").mkdir()
    broken = FakeStocks(poison=BIG[1], stop_after=stop)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path / "b", broken)
    again = FakeStocks(poison=BIG[1])
    b = _run(tmp_path / "b", again)
    assert {q.query_id: q.sha256 for q in b.queries} == {
        q.query_id: q.sha256 for q in whole.queries
    }
    # answered queries are not asked again (those with a failing id or index are)
    answered = {q.bql for q in whole.queries if q.status == "ok"}
    assert not set(broken.asked[:stop]) & set(again.asked) & answered


class _StopsAfterOnePrice(FakeStocks):
    """Breaks off after one answered price query; ``busy``: batches fail, so they are split."""

    def __init__(self, busy: bool) -> None:
        super().__init__()
        self.busy, self.answered = busy, 0

    def execute(self, query: str) -> list[_Item]:
        if "SPLITS" in query:
            if self.answered:
                raise KeyboardInterrupt
            if self.busy and query.count("Equity") > 1:
                raise RuntimeError("busy")
            self.answered += 1
        return super().execute(query)


def test_two_interruptions_around_a_split_batch_keep_no_row_twice(tmp_path: Path) -> None:
    for busy in (True, False):  # stored in parts first, answered whole in the next session
        with pytest.raises(KeyboardInterrupt):
            _run(tmp_path, _StopsAfterOnePrice(busy))
    b = _run(tmp_path, FakeStocks())
    assert not _rows(b, "price").duplicated(["ID", "DATE"]).any()
    assert not [q for q in b.queries if q.query_id.startswith("price__0-000-")]


def test_a_failed_list_is_asked_again_before_the_day_before(tmp_path: Path) -> None:
    class Once(FakeStocks):
        failed = False

        def execute(self, query: str) -> list[_Item]:
            if "BIG Index" in query and "2005-06-30" in query and not self.failed:
                self.failed = True
                raise RuntimeError("busy")
            return super().execute(query)

    q = next(q for q in _run(tmp_path, Once()).queries if q.query_id == "members__big__20050630")
    assert "2005-06-30" in q.bql


def test_stops_when_bloomberg_is_down(tmp_path: Path) -> None:
    class Down(FakeStocks):
        def execute(self, query: str) -> list[_Item]:
            if "members" in query:
                return super().execute(query)
            raise RuntimeError("connection lost")

    with pytest.raises(RuntimeError, match="run the same script again"):
        _run(tmp_path, Down())
    assert _run(tmp_path, FakeStocks()).queries  # and the next run finishes


def test_reductions() -> None:
    d = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-08", "2020-02-03"])
    df = pd.DataFrame({"ID": "A", "DATE": d, "v": [1.0, 2.0, 3.0, np.nan, 5.0]})
    w = reduce_rows(df, "v", "last_per_week")
    assert list(w["v"]) == [2.0, 3.0, 5.0]
    m = reduce_rows(df, "v", "mean_per_month")
    assert list(m["v"]) == [2.0, 5.0] and list(m["DAYS"]) == [3, 1]
    assert list(m["DATE"]) == list(pd.to_datetime(["2020-01-31", "2020-02-29"]))


def test_choice_uses_only_the_companys_own_list_dates() -> None:
    spec = StockSpec.from_yaml_text(SPEC)
    lists = pd.DataFrame({"index": "BIG Index", "id": ["A", "B", "C"],
                          "list_date": pd.to_datetime(["2004-12-31"] * 3)})  # fmt: skip
    days = pd.to_datetime(["2004-12-31", "2004-12-31", "2005-12-31"])
    caps = pd.DataFrame({"id": ["A", "B", "B"], "value": [2e9, 5e8, 9e9], "date": days})
    # B grew only after it had left; C has no market value and is kept
    assert choose(lists, caps, spec) == ["A", "C"]


def test_spec_rules() -> None:
    s = StockSpec.from_yaml_text(SPEC)
    assert s.list_dates[0] == date(2004, 12, 31) and s.list_dates[-1] == date(2006, 3, 31)
    assert all(d.weekday() < 5 for d in s.list_dates)
    for a, b in (
        ("kind: stocks", "kind: x"),
        ("BIG Index", "BIG Equity"),
        (", region: europe", ""),
    ):
        with pytest.raises(ValueError):
            StockSpec.from_yaml_text(SPEC.replace(a, b, 1))


def test_split_zip_keeps_every_file(tmp_path: Path) -> None:
    z = run_stock_download(
        FakeStocks(), StockSpec.from_yaml_text(SPEC), tmp_path, log=lambda _: None, pause=0
    )
    parts = split_zip(z, 20_000)
    assert len(parts) > 2 and parts[0].name.endswith(f"-part1of{len(parts)}.zip")
    names = [n for p in parts for n in zipfile.ZipFile(p).namelist()]
    assert sorted(names) == sorted(zipfile.ZipFile(z).namelist())
    assert [p.name for p in split_zip(z, 10**9)] == [f"{z.stem}-part1of1.zip"]
