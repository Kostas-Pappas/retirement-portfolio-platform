from __future__ import annotations

import json
import zipfile
from datetime import date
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
