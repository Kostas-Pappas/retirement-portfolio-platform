"""Step 5.4b on the PC: ingest of a stock bundle and the companies that could be held."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _fakestocks import ATHENS, BIG, GONE, SMALL, SPEC, FakeStocks, _Item

from rpp.cli import REPO_ROOT, main
from rpp.config.models import Workspace
from rpp.data.bquant.parts import split_zip
from rpp.data.bquant.stocks import StockSpec, run_stock_download
from rpp.data.bundle import BundleError, safe_extract_zip
from rpp.data.ingest.pipeline import AlreadyIngestedError, ingest_bundle, ingested_bundles
from rpp.data.ingest.stocks import chain_windows, coverage
from rpp.universe.stocks.eligible import (
    SameCompany,
    StockRules,
    average_traded_value,
    eligible,
    load_stock_rules,
    load_stock_tables,
    summary,
)


def _zip(tmp: Path, bq: FakeStocks | None = None, spec: str = SPEC) -> Path:
    return run_stock_download(
        bq or FakeStocks(), StockSpec.from_yaml_text(spec), tmp, log=lambda _: None, pause=0
    )


def test_split_bundle_is_ingested_and_read_back(ws: Workspace, tmp_path: Path) -> None:
    parts = split_zip(_zip(tmp_path), 20_000)
    args = ["ingest", str(ws.root), *(str(p) for p in reversed(parts))]
    assert main(args) == 0
    t = load_stock_tables(ws)
    assert set(t) == {"members", "weekly", "monthly", "reference", "exits", "fx"}
    w = t["weekly"]
    assert not w.duplicated(["id", "date"]).any()
    assert w.loc[w["id"] == GONE, "date"].max() == pd.Timestamp("2005-08-10")
    assert list(t["exits"]["id"]) == [GONE]
    assert (t["weekly"]["available_at"] > t["weekly"]["date"].dt.tz_localize("UTC")).all()
    # one index over both query windows: the fake restarts it at 100 in each
    one = w[w["id"] == BIG[0]].set_index("date")
    seam = one["tr"].pct_change().loc["2005-08-15":"2005-09-30"]  # type: ignore[misc]
    assert (seam > 0).all() and one["tr"].iloc[-1] > 260
    assert [b["kind"] for b in ingested_bundles(ws)] == ["ingest-stocks"]
    with pytest.raises(AlreadyIngestedError):
        ingest_bundle(ws, *parts)


def test_parts_of_two_bundles_are_refused(ws: Workspace, tmp_path: Path) -> None:
    parts = split_zip(_zip(tmp_path), 20_000)
    res = ingest_bundle(ws, *parts[1:])  # part 1 holds the manifest
    assert not res.accepted
    with pytest.raises(BundleError, match="two of the zips"):
        safe_extract_zip(parts[0], tmp_path / "x", parts[0])


def test_missing_lists_block_the_bundle(ws: Workspace, tmp_path: Path) -> None:
    text = SPEC.replace("{id: NONE Index, region: pacific, required: false}",
                        "{id: NONE Index, region: pacific, required: true}")  # fmt: skip
    res = ingest_bundle(ws, _zip(tmp_path, spec=text))
    rep = json.loads((res.run_dir / "dq_report.json").read_text())
    crit = [i for i in rep["issues"] if i["severity"] == "critical"]
    assert not res.accepted and [(i["rule"], i["id"]) for i in crit] == [
        ("lists_missing", "NONE Index")
    ]
    with pytest.raises(LookupError):
        load_stock_tables(ws)


def _series(sid: str, part: str, days: list[str], values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"id": sid, "part": part, "date": pd.to_datetime(days), "value": values})


def test_windows_are_chained_on_the_last_common_day() -> None:
    a = _series("A", "0", ["2020-01-03", "2020-01-10", "2020-01-17"], [10.0, 11.0, 12.0])
    b = _series("A", "1", ["2020-01-10", "2020-01-17", "2020-01-24"], [50.0, 60.0, 66.0])
    out, issues = chain_windows(pd.concat([b, a]), pd.concat([a, b]))
    assert np.allclose(out["tr"], [10, 11, 12, 13.2]) and not issues


def test_a_window_ending_in_mid_week_leaves_no_second_value() -> None:
    a = _series("A", "0", ["2020-01-10", "2020-01-14"], [10.0, 10.5])  # ends on a Tuesday
    b = _series("A", "1", ["2020-01-10", "2020-01-17"], [50.0, 60.0])
    out, _ = chain_windows(pd.concat([a, b]), pd.concat([a, b]))
    assert list(out["date"].dt.day) == [10, 17] and np.allclose(out["tr"], [10, 12])


def test_suspended_share_is_linked_by_price_and_reported() -> None:
    a = _series("A", "0", ["2020-01-03", "2020-01-10"], [10.0, 12.0])
    b = _series("A", "1", ["2020-06-05", "2020-06-12"], [100.0, 110.0])
    px = pd.concat([_series("A", "0", ["2020-01-10", "2020-06-05"], [4.0, 3.0])])
    out, issues = chain_windows(pd.concat([a, b]), px)
    assert np.allclose(out["tr"], [10, 12, 9, 9.9])
    assert [i.rule for i in issues] == ["chain_by_price"]
    out, issues = chain_windows(pd.concat([a, b]), px.iloc[:1])
    assert len(out) == 2 and [i.rule for i in issues] == ["chain_gap"]


def test_coverage_counts_members_without_prices() -> None:
    d = pd.Timestamp("2020-06-30")
    ids = ["A", "OLD", "NOPX", "FAILED", "NOT CHOSEN"]
    m = pd.DataFrame({"index": "I", "list_date": d, "id": ids})
    days = pd.to_datetime(["2020-06-26", "2020-03-06", "2020-06-26"])
    w = pd.DataFrame({"id": ["A", "OLD", "NOPX"], "px": [1.0, 1.0, np.nan], "date": days})
    m["list_date"], w["date"] = (x.astype("datetime64[ns]") for x in (m["list_date"], w["date"]))
    c = coverage(m, w, set(ids[:4]), 14)
    assert c["n"].iloc[0] == 4 and c["covered"].iloc[0] == 0.25


@pytest.mark.parametrize("item", ["px_last", "tot_return", "cur_mkt_cap"])
def test_failed_required_queries_block_the_bundle(ws: Workspace, tmp_path: Path, item: str) -> None:
    class Failing(FakeStocks):
        def execute(self, query: str) -> list[_Item]:
            if item in query and any(i in query for i in BIG[:4]):
                raise RuntimeError("simulated failure")
            return super().execute(query)

    res = ingest_bundle(ws, _zip(tmp_path, Failing()))
    rep = json.loads((res.run_dir / "dq_report.json").read_text())
    crit = {i["rule"] for i in rep["issues"] if i["severity"] == "critical"}
    assert not res.accepted and "companies_without_data" in crit


def test_the_bundle_downloaded_last_is_used(ws: Workspace, tmp_path: Path) -> None:
    zips = [_zip(tmp_path)]
    time.sleep(1.1)  # a bundle's time is kept in whole seconds
    zips.append(_zip(tmp_path))
    for z in reversed(zips):
        assert ingest_bundle(ws, z).accepted
    assert load_stock_tables(ws)["members"]["bundle_id"].iloc[0] == zips[1].stem


def test_a_folder_with_zip_parts_is_refused(ws: Workspace, tmp_path: Path) -> None:
    folder = safe_extract_zip(_zip(tmp_path), tmp_path / "x")
    assert not ingest_bundle(ws, folder, tmp_path / "part2of2.zip").accepted


RULES = StockRules(2e9, 8000, 500, 3, {"HK Index": ("CN",)})


def _tables() -> dict[str, pd.DataFrame]:
    d = pd.Timestamp("2020-06-30")
    ids = ["OK", "SMALL", "THIN", "CHINA", "CLASS A", "CLASS B", "NOCAP", "NOPX"]
    cap = [3e9, 1e9, 3e9, 9e9, 5e9, 5e9, np.nan, 3e9]
    adv = [1e7, 1e7, 3e6, 1e7, 1e7, 2e7, 1e7, 1e7]
    months = pd.to_datetime(["2020-04-30", "2020-05-31", "2020-06-30"])
    monthly = pd.concat(
        pd.DataFrame({"id": i, "month": months, "market_cap_eur": c, "traded_value_eur": a,
                      "trading_days": 20}) for i, c, a in zip(ids, cap, adv, strict=True)
    )  # fmt: skip
    members = pd.DataFrame({"index": ["I"] * 8, "region": "r", "list_date": d, "id": ids})
    members.loc[3, "index"] = "HK Index"
    both = members.iloc[[0]].assign(index="J")  # one company in two indices
    ref = pd.DataFrame({"id": ids, "cntry_of_risk": ["US"] * 3 + ["CN"] + ["US"] * 4,
                        "fundamental_ticker": [*ids[:4], "CLASS", "CLASS", *ids[6:]]})  # fmt: skip
    weekly = pd.DataFrame({"id": ids[:-1], "date": d})
    return {"members": pd.concat([members, both]), "monthly": monthly, "reference": ref,
            "weekly": weekly}  # fmt: skip


def test_reasons_for_leaving_a_company_out() -> None:
    e = eligible(_tables(), RULES)
    assert dict(zip(e["id"], e["status"], strict=True)) == {
        "OK": "ok", "SMALL": "too small", "THIN": "too little traded", "CHINA": "country",
        "CLASS A": "second share class", "CLASS B": "ok", "NOCAP": "no market value",
        "NOPX": "no prices",
    }  # fmt: skip
    s = summary(e)
    assert s["could be held"].iloc[0] == 2 and s["members"].iloc[0] == 8


def test_two_lines_of_one_business_are_one_candidate() -> None:
    d = pd.Timestamp("2020-06-30")
    same = (SameCompany(("OK", "CLASS A", "CLASS B")),)
    e = eligible(_tables(), replace(RULES, same_company=same)).set_index("id")["status"]
    assert e["CLASS B"] == "ok" and e["OK"] == e["CLASS A"] == "second share class"
    later = (SameCompany(("OK", "CLASS B"), d + pd.Timedelta(days=1)),)
    assert eligible(_tables(), replace(RULES, same_company=later)).set_index("id")["status"][
        "OK"
    ] == ("ok")


def test_rules_that_contradict_themselves_are_refused(tmp_path: Path) -> None:
    base = "min_market_cap_eur: 1\nposition_eur: 1\nadv_multiple: 1\nadv_months: 3\n"
    p = tmp_path / "r.yaml"
    for text in ("paid_after_collapse: [A]\ntotal_loss: [A]\n", "same_company:\n- ids: [A]\n",
                 "same_company:\n- ids: [A, B]\n- ids: [B, C]\n"):  # fmt: skip
        p.write_text(base + text)
        with pytest.raises(ValueError):
            load_stock_rules(p)


def test_size_and_trading_use_only_the_past() -> None:
    t = _tables()
    before = eligible(t, RULES)
    later = t["monthly"].assign(month=pd.Timestamp("2020-07-31"), market_cap_eur=1e12,
                                traded_value_eur=1e12)  # fmt: skip
    t["monthly"] = pd.concat([t["monthly"], later])
    pd.testing.assert_frame_equal(before, eligible(t, RULES))


def test_average_traded_value_weights_months_by_their_days() -> None:
    m = pd.DataFrame({"id": "A", "month": pd.to_datetime(["2020-04-30", "2020-05-31"]),
                      "traded_value_eur": [10.0, 40.0], "trading_days": [10, 20]})  # fmt: skip
    dates = pd.to_datetime(pd.Series(["2020-05-29", "2020-05-28"]))
    v = average_traded_value(m, dates, 3).set_index("list_date")["traded_value_eur"]
    assert v[pd.Timestamp("2020-05-29")] == 30.0  # May's last weekday is over
    assert v[pd.Timestamp("2020-05-28")] == 10.0  # one day earlier May does not count


def test_whole_path_on_the_repository_rules(ws: Workspace, tmp_path: Path) -> None:
    res = ingest_bundle(ws, _zip(tmp_path))
    assert res.accepted
    rules = load_stock_rules(REPO_ROOT / "config" / "universe" / "stocks.yaml")
    assert rules.min_traded_value_eur == 4_000_000
    e = eligible(load_stock_tables(ws), StockRules(2e9, 0, 0, 3))
    first = e[e["list_date"] == datetime(2004, 12, 31, tzinfo=UTC).replace(tzinfo=None)]
    st = dict(zip(first["id"], first["status"], strict=True))
    assert st[GONE] == "ok" and st[ATHENS] == "too small" and st[SMALL] == "too small"
    assert GONE not in set(e.loc[e["list_date"] >= "2005-09-30", "id"])
