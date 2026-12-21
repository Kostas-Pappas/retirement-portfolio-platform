from __future__ import annotations

import itertools
import json
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pytest
from _fakebql import SPEC_YAML, FakeBql

from rpp.data.bquant.downloader import DownloadSpec, build_queries, run_download
from rpp.data.bundle import BundleError, open_bundle, safe_extract_zip


def _spec(text: str = SPEC_YAML) -> DownloadSpec:
    return DownloadSpec.from_yaml_text(text)


def test_build_queries_exact_bql_text() -> None:
    qs = {q["query_id"]: q for q in build_queries(_spec())}
    assert qs["prices__px_last"]["bql"] == (
        "get(px_last(dates=range(2023-01-02,2023-12-29),fill=NA,ca_adj=RAW)) "
        "for(['EUNL GY Equity','IWDA LN Equity','NDDUWI Index','EURUSD Curncy',"
        "'ESTRON Index','CPTFEMU Index'])"
    )
    assert qs["reference__id_isin"]["ids"] == ["EUNL GY Equity", "IWDA LN Equity"]
    assert qs["dividends__dividends"]["bql"].startswith(
        "get(dividends(ex_date=range(2023-01-02,2023-12-29),ca_adj=RAW))"
    )
    assert qs["prices__px_last"]["required"] and not qs["prices__px_bid"]["required"]
    assert qs["macro_release__eco_release_dt"]["ids"] == ["CPTFEMU Index"]


def test_spec_validation() -> None:
    with pytest.raises(ValueError, match="role"):
        _spec("name: x\nstart: 2020-01-01\nsecurities:\n  - {id: A, role: bond}\n")
    with pytest.raises(ValueError, match="duplicate"):
        _spec(
            "name: x\nstart: 2020-01-01\nsecurities:\n"
            "  - {id: A, role: fx}\n  - {id: A, role: fx}\n"
        )
    with pytest.raises(ValueError, match="quote"):
        _spec('name: x\nstart: 2020-01-01\nsecurities:\n  - {id: "A\'B", role: fx}\n')
    with pytest.raises(ValueError, match="before start"):
        _spec("name: x\nstart: 2020-01-01\nend: 2019-01-01\nsecurities:\n  - {id: A, role: fx}\n")
    s = DownloadSpec.from_yaml_text(
        "name: x\nstart: 2020-01-01\nsecurities:\n  - {id: A, role: fx}\n", today=date(2026, 1, 5)
    )
    assert s.end == date(2026, 1, 4)


def test_download_writes_verified_bundle(tmp_path: Path) -> None:
    zpath = run_download(FakeBql(), _spec(), tmp_path, log=lambda _m: None)
    assert zpath.is_file() and not list(tmp_path.glob("*.partial"))
    root = safe_extract_zip(zpath, tmp_path / "x")
    b = open_bundle(root)
    assert b.manifest["spec"]["name"] == "test"
    assert all(q.status == "ok" for q in b.queries)
    px = next(q for q in b.queries if q.query_id == "prices__px_last")
    assert (
        px.rows and px.rows > 1000 and "DATE" in px.columns and px.response_name == px.columns[-1]
    )
    assert px.response_name.startswith("px_last(dates=range(")


def test_failed_optional_query_is_recorded_not_fatal(tmp_path: Path) -> None:
    zpath = run_download(FakeBql(fail={"px_bid"}), _spec(), tmp_path, log=lambda _m: None)
    b = open_bundle(safe_extract_zip(zpath, tmp_path / "x"))
    bid = next(q for q in b.queries if q.query_id == "prices__px_bid")
    assert bid.status == "error" and "simulated" in (bid.error or "") and bid.file is None


def test_tampered_or_unsafe_bundle_is_refused(tmp_path: Path) -> None:
    zpath = run_download(FakeBql(), _spec(), tmp_path, log=lambda _m: None)
    root = safe_extract_zip(zpath, tmp_path / "x")
    f = next((root / "raw").glob("prices__px_last.parquet"))
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(BundleError, match="checksum"):
        open_bundle(root)
    (root / "raw" / "extra.parquet").write_bytes(b"")
    bad = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../escape/manifest.json", json.dumps({}))
    with pytest.raises(BundleError, match="unsafe"):
        safe_extract_zip(bad, tmp_path / "y")


def test_long_ranges_and_big_id_lists_are_split() -> None:
    from rpp.data.bquant.downloader import date_windows

    text = SPEC_YAML.replace("start: 2023-01-02", "start: 2000-01-01").replace(
        "price_ca_adj: RAW", "price_ca_adj: RAW\nmax_years_per_query: 10\nmax_ids_per_query: 4"
    )
    qs = build_queries(_spec(text))
    px = [q for q in qs if q["field"] == "px_last"]
    # 2000-01-01..2023-12-29 = 3 windows; 6 priced ids in batches of 4 = 2 batches.
    assert [q["query_id"] for q in px] == [f"prices__px_last__{k:03d}" for k in range(6)]
    assert [len(q["ids"]) for q in px] == [4, 2, 4, 2, 4, 2]
    assert "range(2000-01-01,2009-12-31)" in px[0]["bql"]
    assert "range(2010-01-01,2019-12-31)" in px[2]["bql"]
    assert "range(2020-01-01,2023-12-29)" in px[4]["bql"]
    # Reference items have no date range: batched only.
    isin = [q for q in qs if q["field"] == "id_isin"]
    assert [q["query_id"] for q in isin] == ["reference__id_isin"]
    w = date_windows(date(2000, 2, 29), date(2021, 3, 1), 10)
    assert w == [
        (date(2000, 2, 29), date(2010, 2, 28)),
        (date(2010, 3, 1), date(2020, 2, 29)),
        (date(2020, 3, 1), date(2021, 3, 1)),
    ]
    assert all(b[0] == a[1] + timedelta(days=1) for a, b in itertools.pairwise(w))


def test_holdings_queries_and_validation() -> None:
    from rpp.data.bquant.downloader import quarter_ends

    text = SPEC_YAML + (
        "holdings:\n  funds: ['EUNL GY Equity']\n  dates: [2023-06-30, 2023-03-31]\n"
    )
    hq = [q for q in build_queries(_spec(text)) if q["dataset"] == "holdings"]
    assert [q["bql"] for q in hq] == [
        "get(id()) for(holdings('EUNL GY Equity',dates=2023-03-31))",
        "get(id()) for(holdings('EUNL GY Equity',dates=2023-06-30))",
    ]
    assert (
        hq[0]["query_id"] == "holdings__eunl-gy-equity__20230331" and hq[0]["field"] == "2023-03-31"
    )
    with pytest.raises(ValueError, match="etf_listing"):
        _spec(SPEC_YAML + "holdings:\n  funds: ['NDDUWI Index']\n  dates: [2023-06-30]\n")
    assert quarter_ends(date(2023, 2, 1), date(2024, 1, 15)) == [
        date(2023, 3, 31), date(2023, 6, 30), date(2023, 9, 30), date(2023, 12, 31)
    ]  # fmt: skip
