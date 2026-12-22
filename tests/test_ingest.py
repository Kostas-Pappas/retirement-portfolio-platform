from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
from _fakebql import SPEC_YAML, FakeBql, dividend_rows, split_rows

from rpp.cli import main
from rpp.config.models import Workspace
from rpp.data.bquant.downloader import DownloadSpec, run_download
from rpp.data.ingest.pipeline import AlreadyIngestedError, ingest_bundle, ingested_bundles
from rpp.data.pit import as_of, load_table
from rpp.data.validate.issues import Issue
from rpp.storage.snapshot import create_snapshot, restore_snapshot
from rpp.storage.workspace import init_workspace, open_reader, open_writer


def _bundle(tmp_path: Path, fake: FakeBql | None = None, name: str = "dl") -> Path:
    spec = DownloadSpec.from_yaml_text(SPEC_YAML)
    return run_download(fake or FakeBql(), spec, tmp_path / name, log=lambda _m: None)


def _report(res_dir: Path) -> dict:  # type: ignore[type-arg]
    return json.loads((res_dir / "dq_report.json").read_text())


def _rules(rep: dict) -> set[str]:  # type: ignore[type-arg]
    return {i["rule"] for i in rep["issues"]}


def test_clean_bundle_is_accepted_and_readable(ws: Workspace, tmp_path: Path) -> None:
    res = ingest_bundle(ws, _bundle(tmp_path))
    assert res.accepted, _report(res.run_dir)["issues"]
    assert res.counts["critical"] == 0
    assert (res.run_dir / "dq_report.md").read_text().startswith("# Data-quality report")
    assert (ws.bundles_dir / res.bundle_id / "manifest.json").is_file()
    px = load_table(ws, "prices")
    last = px[(px["id"] == "EUNL GY Equity") & (px["field"] == "px_last")]
    assert len(last) == 260 and (last["currency"] == "EUR").all()
    assert set(px["available_at_source"]) == {
        "rule:close_plus_1d",
        "bloomberg:eco_release_dt",
        "rule:t_plus_36h",
    }
    ref = load_table(ws, "reference")
    isin = ref[(ref["id"] == "EUNL GY Equity") & (ref["field"] == "id_isin")]["value"]
    assert list(isin) == ["IE00B4L5Y983"]
    assert len(load_table(ws, "macro_release")) == 11  # month-ends to 2023-11-30
    assert [b["bundle_id"] for b in ingested_bundles(ws)] == [res.bundle_id]


def test_point_in_time_view(ws: Workspace, tmp_path: Path) -> None:
    ingest_bundle(ws, _bundle(tmp_path))
    px = load_table(ws, "prices")
    view = as_of(px, "prices", datetime(2023, 6, 30, 12, tzinfo=UTC))
    last = view[(view["id"] == "EUNL GY Equity") & (view["field"] == "px_last")]
    assert pd.to_datetime(last["value_date"]).max() == pd.Timestamp("2023-06-29")
    hicp = view[view["id"] == "CPTFEMU Index"]
    # May's HICP (2023-05-31) was released 2023-06-17 in the fake, so known from 18 June.
    assert pd.to_datetime(hicp["value_date"]).max() == pd.Timestamp("2023-05-31")
    early = as_of(px, "prices", datetime(2023, 6, 17, 12, tzinfo=UTC))
    early_hicp = early[early["id"] == "CPTFEMU Index"]
    assert pd.to_datetime(early_hicp["value_date"]).max() == pd.Timestamp("2023-04-30")
    with pytest.raises(ValueError, match="timezone"):
        as_of(px, "prices", datetime(2023, 6, 30))


def test_reingest_is_refused(ws: Workspace, tmp_path: Path) -> None:
    z = _bundle(tmp_path)
    ingest_bundle(ws, z)
    with pytest.raises(AlreadyIngestedError):
        ingest_bundle(ws, z)


def _tweak(item: str, fn: Callable[[pd.DataFrame], pd.DataFrame]) -> FakeBql:
    return FakeBql(tweak=lambda it, df: fn(df) if it == item else df)


@pytest.mark.parametrize(
    ("fake", "rule"),
    [
        (FakeBql(isin="IE0000000000"), "isin_mismatch"),
        (FakeBql(fail={"px_last"}), "query_failed"),
        (_tweak("crncy", lambda d: d.assign(crncy="GBP")), "currency_mismatch"),
        (
            _tweak(
                "px_last",
                lambda d: d.assign(px_last=d["px_last"].where(d.index != "IWDA LN Equity", -1.0)),
            ),
            "bad_value",
        ),
        (_tweak("px_last", lambda d: pd.concat([d, d.iloc[:3]])), "duplicate_key"),
        (_tweak("px_last", lambda d: d.rename(columns={"DATE": "When"})), "schema"),
        (_tweak("px_last", lambda d: d[d.index != "ESTRON Index"]), "no_data"),
        (
            _tweak(
                "dividends",
                lambda d: pd.DataFrame(
                    {"Foo": [1.0]}, index=pd.Index(["EUNL GY Equity"], name="ID")
                ),
            ),
            "schema",
        ),
    ],
)
def test_critical_issue_rejects_bundle(
    ws: Workspace, tmp_path: Path, fake: FakeBql, rule: str
) -> None:
    res = ingest_bundle(ws, _bundle(tmp_path, fake))
    assert not res.accepted
    assert rule in {
        i["rule"] for i in _report(res.run_dir)["issues"] if i["severity"] == "critical"
    }
    assert not (res.run_dir / "data").exists()
    assert load_table(ws, "prices").empty  # nothing readable as data
    assert not (ws.bundles_dir / res.bundle_id).exists()
    assert ingested_bundles(ws)[0]["kind"] == "ingest-rejected"


def test_tampered_bundle_produces_rejection_report(ws: Workspace, tmp_path: Path) -> None:
    from rpp.data.bundle import safe_extract_zip

    root = safe_extract_zip(_bundle(tmp_path), tmp_path / "x")
    f = root / "raw" / "prices__px_last.parquet"
    f.write_bytes(f.read_bytes()[:-10])
    res = ingest_bundle(ws, root)
    assert not res.accepted and _rules(_report(res.run_dir)) == {"bundle_integrity"}


def _inject(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    m = d.index == "EUNL GY Equity"
    v = d.loc[m, "px_last"].to_numpy().copy()
    v[100:107] = v[99]  # stale run
    v[150:] *= 1.5  # jump with no corporate action
    d.loc[m, "px_last"] = v
    gap = m & (d["DATE"] > "2023-08-01") & (d["DATE"] < "2023-08-20")
    return d[~gap]


def test_warnings_are_reported_but_do_not_block(ws: Workspace, tmp_path: Path) -> None:
    res = ingest_bundle(ws, _bundle(tmp_path, _tweak("px_last", _inject)))
    assert res.accepted
    rules = _rules(_report(res.run_dir))
    assert {
        "stale_price",
        "jump_without_corporate_action",
        "missing_observations",
        "tr_vs_price_unexplained",
    } <= rules


def test_bid_above_ask_and_optional_failure_warn(ws: Workspace, tmp_path: Path) -> None:
    fake = FakeBql(
        fail={"fund_expense_ratio"},
        tweak=lambda it, d: d.assign(px_bid=d["px_bid"] * 1.01) if it == "px_bid" else d,
    )
    res = ingest_bundle(ws, _bundle(tmp_path, fake))
    assert res.accepted
    assert {"bid_above_ask", "query_failed"} <= _rules(_report(res.run_dir))


def test_revision_is_new_vintage_known_only_from_its_bundle(ws: Workspace, tmp_path: Path) -> None:
    first = ingest_bundle(ws, _bundle(tmp_path, name="a"))
    bump = _tweak("px_last", lambda d: d.assign(px_last=d["px_last"] * 1.001))
    res = ingest_bundle(ws, _bundle(tmp_path, bump, name="b"))
    assert res.accepted and "revision" in _rules(_report(res.run_dir))
    px = load_table(ws, "prices")
    key = (px["id"] == "EUNL GY Equity") & (px["field"] == "px_last")
    assert px[key]["bundle_id"].nunique() == 2  # nothing overwritten
    revised = px[key & (px["bundle_id"] == res.bundle_id)]
    assert set(revised["available_at_source"]) == {"revision:bundle_created_at"}

    def served(ts: datetime) -> set[str]:
        view = as_of(px, "prices", ts)
        v = view[(view["id"] == "EUNL GY Equity") & (view["field"] == "px_last")]
        return set(v["bundle_id"])

    # Before the second bundle existed, only the first vintage was knowable ...
    assert served(datetime(2024, 1, 1, tzinfo=UTC)) == {first.bundle_id}
    # ... afterwards the correction is served.
    assert served(datetime(2100, 1, 1, tzinfo=UTC)) == {res.bundle_id}


def test_macro_dates_not_at_month_end_are_not_given_the_lag_rule(
    ws: Workspace, tmp_path: Path
) -> None:
    def month_start(d: pd.DataFrame) -> pd.DataFrame:
        m = d.index == "CPTFEMU Index"
        d = d.copy()
        d.loc[m, "DATE"] = d.loc[m, "DATE"] - pd.offsets.MonthBegin(1)
        return d

    res = ingest_bundle(ws, _bundle(tmp_path, _tweak("px_last", month_start)))
    assert res.accepted and "macro_date_convention" in _rules(_report(res.run_dir))
    px = load_table(ws, "prices")
    hicp = px[px["id"] == "CPTFEMU Index"]
    assert set(hicp["available_at_source"]) == {"unknown"}
    assert (
        as_of(px, "prices", datetime(2024, 6, 1, tzinfo=UTC)).query("id == 'CPTFEMU Index'").empty
    )


def test_corporate_actions_without_announcement_date_use_ex_or_effective_date(
    ws: Workspace, tmp_path: Path
) -> None:
    div = dividend_rows(
        "EUNL GY Equity", [{"EX_DATE": pd.Timestamp("2023-05-10"), "dividends": 0.4}]
    )
    split = split_rows(
        "EUNL GY Equity", [{"EFFECTIVE_DATE": pd.Timestamp("2023-07-03"), "stock_splits": 2.0}]
    )
    fake = FakeBql(
        tweak=lambda it, d: div if it == "dividends" else split if it == "stock_splits" else d
    )
    res = ingest_bundle(ws, _bundle(tmp_path, fake))
    assert res.accepted
    divs, splits = load_table(ws, "dividends"), load_table(ws, "splits")
    assert list(divs["available_at_source"]) == ["rule:ex_date"]
    assert list(splits["available_at_source"]) == ["rule:effective_date"]
    for table, df, day in (("dividends", divs, "2023-05-10"), ("splits", splits, "2023-07-03")):
        before = datetime.fromisoformat(day + "T00:00:00+00:00") - pd.Timedelta(seconds=1)
        assert as_of(df, table, before).empty
        assert len(as_of(df, table, datetime.fromisoformat(day + "T00:00:00+00:00"))) == 1


def test_late_dividend_record_is_invisible_before_it_is_known(
    ws: Workspace, tmp_path: Path
) -> None:
    T = pd.Timestamp
    div = dividend_rows(
        "EUNL GY Equity",
        [
            {"EX_DATE": T("2023-03-15"), "DECLARED_DATE": T("2023-03-01"), "dividends": 0.5},
            {"EX_DATE": T("2023-09-15"), "DECLARED_DATE": T("2023-12-20"), "dividends": 0.6},
        ],
    )
    res = ingest_bundle(ws, _bundle(tmp_path, _tweak("dividends", lambda _d: div)))
    assert res.accepted
    divs = load_table(ws, "dividends")
    seen = as_of(divs, "dividends", datetime(2023, 10, 1, tzinfo=UTC))
    assert list(pd.to_datetime(seen["ex_date"])) == [pd.Timestamp("2023-03-15")]
    assert set(divs["available_at_source"]) == {"bloomberg:DECLARED_DATE"}
    assert list(divs["amount"]) == [0.5, 0.6]


def test_snapshot_restore_keeps_ingested_data(ws: Workspace, tmp_path: Path) -> None:
    ingest_bundle(ws, _bundle(tmp_path))
    before = load_table(ws, "prices").sort_values(["id", "field", "value_date"])
    store, engine, _ = open_writer(ws)
    with store:
        archive = create_snapshot(ws, engine)
    engine.dispose()
    ws2 = restore_snapshot(archive, tmp_path / "restored")
    after = load_table(ws2, "prices").sort_values(["id", "field", "value_date"])
    pd.testing.assert_frame_equal(before.reset_index(drop=True), after.reset_index(drop=True))
    with open_reader(ws2) as r:
        assert [x.kind for x in r.completed_runs()] == ["ingest"]


def test_cli_ingest_and_bundles(
    ws: Workspace, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    z = _bundle(tmp_path)
    assert main(["ingest", str(ws.root), str(z)]) == 0
    assert "ACCEPTED" in capsys.readouterr().out
    assert main(["ingest", str(ws.root), str(z)]) == 2
    assert main(["bundles", str(ws.root)]) == 0
    assert "ingest" in capsys.readouterr().out
    bad = _bundle(tmp_path, FakeBql(isin="X"), name="bad")
    assert main(["ingest", str(ws.root), str(bad)]) == 1


def test_negative_rates_are_valid_but_negative_prices_are_not(
    ws: Workspace, tmp_path: Path
) -> None:
    def negative(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        m = d.index == "ESTRON Index"
        d.loc[m, "px_last"] = d.loc[m, "px_last"] - 3.5  # EUR STR was negative 2019-2022
        return d

    res = ingest_bundle(ws, _bundle(tmp_path, _tweak("px_last", negative)))
    assert res.accepted, _report(res.run_dir)["issues"]
    estr = load_table(ws, "prices").query("id == 'ESTRON Index'")
    assert (estr["value"] < 0).any()


def test_partial_errors_are_surfaced(ws: Workspace, tmp_path: Path) -> None:
    def partial(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        d["Partial Errors"] = None
        d.loc["NDDUWI Index", "Partial Errors"] = "Field not applicable to security"
        d.loc["NDDUWI Index", "security_typ"] = None
        return d

    res = ingest_bundle(ws, _bundle(tmp_path, _tweak("security_typ", partial)))
    assert res.accepted  # security_typ is optional: a warning naming the id
    issues = [i for i in _report(res.run_dir)["issues"] if i["rule"] == "partial_error"]
    assert [(i["id"], i["severity"]) for i in issues] == [("NDDUWI Index", "warning")]

    def partial_required(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        d["Partial Errors"] = None
        d.loc["IWDA LN Equity", "Partial Errors"] = "Unknown security"
        return d

    bad = ingest_bundle(ws, _bundle(tmp_path, _tweak("crncy", partial_required), name="b"))
    assert not bad.accepted and "partial_error" in _rules(_report(bad.run_dir))


def test_market_wide_moves_are_not_flagged_as_jumps(ws: Workspace, tmp_path: Path) -> None:
    def crash(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        m = d.index.isin(["EUNL GY Equity", "IWDA LN Equity", "NDDUWI Index"])
        late = m & (d["DATE"] >= "2023-03-16")
        d.loc[late, "px_last"] = d.loc[late, "px_last"] * 0.85  # a -16% market day
        return d

    res = ingest_bundle(ws, _bundle(tmp_path, _tweak("px_last", crash)))
    assert res.accepted
    assert "jump_without_corporate_action" not in _rules(_report(res.run_dir))


def test_bql_placeholder_rows_for_no_events_are_dropped(ws: Workspace, tmp_path: Path) -> None:
    res = ingest_bundle(ws, _bundle(tmp_path))  # fake returns one empty row per ETF listing
    assert res.accepted
    rep = _report(res.run_dir)
    assert rep["dropped_missing_values"]["dividends__dividends"] == 2
    assert load_table(ws, "dividends").empty


def test_macro_falls_back_to_lag_rule_without_release_dates(ws: Workspace, tmp_path: Path) -> None:
    res = ingest_bundle(ws, _bundle(tmp_path, FakeBql(fail={"eco_release_dt"})))
    assert res.accepted
    hicp = load_table(ws, "prices").query("id == 'CPTFEMU Index'")
    assert set(hicp["available_at_source"]) == {"rule:lag_45d"}


def test_series_starting_after_spec_start_is_flagged(ws: Workspace, tmp_path: Path) -> None:
    late = _tweak("px_last", lambda d: d[(d.index != "ESTRON Index") | (d["DATE"] >= "2023-06-01")])
    res = ingest_bundle(ws, _bundle(tmp_path, late))
    assert res.accepted
    flagged = [i for i in _report(res.run_dir)["issues"] if i["rule"] == "series_starts_late"]
    assert [i["id"] for i in flagged] == ["ESTRON Index"]


def test_partial_error_on_a_macro_series_is_only_a_warning(ws: Workspace, tmp_path: Path) -> None:
    def partial(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        d["Partial Errors"] = None
        d.loc["CPTFEMU Index", "Partial Errors"] = "CPTFEMU Index - unsupported security type"
        d.loc["CPTFEMU Index", "crncy"] = None
        return d

    res = ingest_bundle(ws, _bundle(tmp_path, _tweak("crncy", partial)))
    assert res.accepted
    issues = [i for i in _report(res.run_dir)["issues"] if i["rule"] == "partial_error"]
    assert [(i["id"], i["severity"]) for i in issues] == [("CPTFEMU Index", "warning")]


def test_name_check_and_optional_security(ws: Workspace, tmp_path: Path) -> None:
    from rpp.data.bquant.downloader import DownloadSpec

    spec = SPEC_YAML.replace(
        '  - {id: "ESTRON Index", role: rate}',
        '  - {id: "ESTRON Index", role: rate, expected_name_contains: "EONIA"}\n'
        '  - {id: "NOPE Index", role: rate, required: false}',
    )
    z = run_download(
        FakeBql(), DownloadSpec.from_yaml_text(spec), tmp_path / "dl", log=lambda _m: None
    )
    res = ingest_bundle(ws, z)
    issues = {(i["rule"], i["id"]): i["severity"] for i in _report(res.run_dir)["issues"]}
    assert issues[("name_mismatch", "ESTRON Index")] == "critical"
    assert issues[("no_data", "NOPE Index")] == "warning"


def _div_fake(rows: list[dict]) -> FakeBql:  # type: ignore[type-arg]
    div = dividend_rows("EUNL GY Equity", rows)
    return _tweak("dividends", lambda _d: div)


def test_restated_dividend_is_one_row_and_changed_amount_is_a_revision(
    ws: Workspace, tmp_path: Path
) -> None:
    T = pd.Timestamp
    row = {"EX_DATE": T("2023-03-15"), "DECLARED_DATE": T("2023-03-01"), "TYPE": "Income",
           "dividends": 0.5, "STATUS": "P"}  # fmt: skip
    ingest_bundle(ws, _bundle(tmp_path, _div_fake([row]), name="a"))
    # Same dividend, only the status changed (P -> F): a new vintage, but still one dividend.
    res = ingest_bundle(ws, _bundle(tmp_path, _div_fake([{**row, "STATUS": "F"}]), name="b"))
    assert res.accepted and "revision" not in _rules(_report(res.run_dir))
    divs = load_table(ws, "dividends")
    assert len(as_of(divs, "dividends", datetime(2100, 1, 1, tzinfo=UTC))) == 1
    # A changed amount is a revision, known only from the later bundle.
    res = ingest_bundle(ws, _bundle(tmp_path, _div_fake([{**row, "dividends": 0.55}]), name="c"))
    assert res.accepted and "revision" in _rules(_report(res.run_dir))
    divs = load_table(ws, "dividends")
    revised = divs[divs["bundle_id"] == res.bundle_id]
    assert set(revised["available_at_source"]) == {"revision:bundle_created_at"}
    assert list(as_of(divs, "dividends", datetime(2023, 6, 1, tzinfo=UTC))["amount"]) == [0.5]
    assert list(as_of(divs, "dividends", datetime(2100, 1, 1, tzinfo=UTC))["amount"]) == [0.55]


def test_duplicate_dividend_key_in_one_bundle_is_rejected(ws: Workspace, tmp_path: Path) -> None:
    row = {"EX_DATE": pd.Timestamp("2023-03-15"), "TYPE": "Income", "dividends": 0.5}
    res = ingest_bundle(ws, _bundle(tmp_path, _div_fake([row, {**row, "dividends": 0.6}])))
    assert not res.accepted and "duplicate_key" in _rules(_report(res.run_dir))


def test_backfilled_old_dates_are_known_only_from_the_later_bundle(
    ws: Workspace, tmp_path: Path
) -> None:
    def drop_march(d: pd.DataFrame) -> pd.DataFrame:
        m = (d.index == "EUNL GY Equity") & (pd.to_datetime(d["DATE"]).dt.month == 3)
        return d[~m]

    ingest_bundle(ws, _bundle(tmp_path, _tweak("px_last", drop_march), name="a"))
    res = ingest_bundle(ws, _bundle(tmp_path, name="b"))
    assert res.accepted and "backfill" in _rules(_report(res.run_dir))
    px = load_table(ws, "prices")
    later = px[(px["bundle_id"] == res.bundle_id) & (px["id"] == "EUNL GY Equity")]
    later = later[later["field"] == "px_last"]
    march = pd.to_datetime(later["value_date"]).dt.month == 3
    assert set(later.loc[march, "available_at_source"]) == {"backfill:bundle_created_at"}
    assert "backfill:bundle_created_at" not in set(later.loc[~march, "available_at_source"])


def test_blank_bql_currency_is_missing_not_a_mismatch(ws: Workspace, tmp_path: Path) -> None:
    # Real bundle 2026-12-16: px_last for EONIA Index carries CURRENCY '' while crncy() says EUR.
    def blank(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        d.loc[d.index == "ESTRON Index", "CURRENCY"] = ""
        return d

    res = ingest_bundle(ws, _bundle(tmp_path, _tweak("px_last", blank)))
    assert res.accepted and "currency_mismatch" not in _rules(_report(res.run_dir))
    px = load_table(ws, "prices")
    assert px.loc[px["id"] == "ESTRON Index", "currency"].isna().all()


def test_chunked_download_ingests_like_one_query(ws: Workspace, tmp_path: Path) -> None:
    text = SPEC_YAML.replace(
        "price_ca_adj: RAW", "price_ca_adj: RAW\nmax_years_per_query: 1\nmax_ids_per_query: 2"
    ).replace("end: 2023-12-29", "end: 2024-06-28")
    spec = DownloadSpec.from_yaml_text(text)
    res = ingest_bundle(ws, run_download(FakeBql(), spec, tmp_path / "dl", log=lambda _m: None))
    assert res.accepted, _report(res.run_dir)["issues"]
    px = load_table(ws, "prices")
    last = px[(px["id"] == "EUNL GY Equity") & (px["field"] == "px_last")]
    assert len(last) == len(pd.bdate_range("2023-01-02", "2024-06-28"))
    assert not last.duplicated("value_date").any()


def test_holdings_are_ingested_point_in_time(ws: Workspace, tmp_path: Path) -> None:
    text = SPEC_YAML + (
        "holdings:\n  funds: ['EUNL GY Equity']\n  dates: [2022-12-31, 2023-03-31, 2023-06-30]\n"
    )
    spec = DownloadSpec.from_yaml_text(text)
    fake = FakeBql(no_holdings={"2022-12-31"})
    res = ingest_bundle(ws, run_download(fake, spec, tmp_path / "dl", log=lambda _m: None))
    assert res.accepted, _report(res.run_dir)["issues"]
    sev = {i["rule"]: i["severity"] for i in _report(res.run_dir)["issues"]}
    assert sev.get("holdings_unavailable") == "info" and "query_failed" not in sev
    h = load_table(ws, "holdings")
    q1 = h[pd.to_datetime(h["as_of_date"]) == pd.Timestamp("2023-03-31")]
    # MSFT listed twice (30 + 5) is summed; cash and the short future are kept as returned.
    w = q1.set_index("security")["weight"]
    assert w["MSFT US Equity"] == pytest.approx(0.35) and w["ESZ6 Index"] == pytest.approx(-0.01)
    assert w.sum() == pytest.approx(1.0) and len(q1) == 5
    assert (pd.to_datetime(q1["report_date"]) == pd.Timestamp("2023-03-28")).all()
    assert set(h["available_at_source"]) == {"rule:snapshot_plus_30d"}
    seen = as_of(h, "holdings", datetime(2023, 7, 15, tzinfo=UTC))
    assert set(pd.to_datetime(seen["as_of_date"])) == {pd.Timestamp("2023-03-31")}
    seen = as_of(h, "holdings", datetime(2023, 8, 1, tzinfo=UTC))
    assert set(pd.to_datetime(seen["as_of_date"])) == {
        pd.Timestamp("2023-03-31"), pd.Timestamp("2023-06-30")
    }  # fmt: skip


def test_early_history_in_another_currency_warns_latest_mismatch_rejects(
    ws: Workspace, tmp_path: Path
) -> None:
    # SXR8 GY (check 3, 2026-12-21): early closes quoted in USD, later ones in EUR.
    def early_usd(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        d.loc[
            (d.index == "EUNL GY Equity") & (pd.to_datetime(d["DATE"]).dt.month <= 2), "CURRENCY"
        ] = "USD"
        return d

    res = ingest_bundle(ws, _bundle(tmp_path, _tweak("px_last", early_usd), name="a"))
    rules = _rules(_report(res.run_dir))
    assert res.accepted and "currency_history" in rules and "currency_mismatch" not in rules

    def late_usd(d: pd.DataFrame) -> pd.DataFrame:
        d = d.copy()
        d.loc[
            (d.index == "EUNL GY Equity") & (pd.to_datetime(d["DATE"]).dt.month == 12), "CURRENCY"
        ] = "USD"
        return d

    res = ingest_bundle(ws, _bundle(tmp_path, _tweak("px_last", late_usd), name="b"))
    assert not res.accepted and "currency_mismatch" in _rules(_report(res.run_dir))


def test_rebased_total_return_windows_are_chained(tmp_path: Path) -> None:
    # Bloomberg restarts tot_return_index_gross_dvds at the price on each request's first day
    # (real bundle 2026-12-21). Split into 1-year windows, the chained series must match a
    # single-query download's daily returns exactly.
    def tr(text: str, name: str) -> pd.Series:
        w = init_workspace(tmp_path / f"ws-{name}")
        spec = DownloadSpec.from_yaml_text(text)
        res = ingest_bundle(w, run_download(FakeBql(), spec, tmp_path / name, log=lambda _m: None))
        assert res.accepted, _report(res.run_dir)["issues"]
        assert "tr_vs_price_unexplained" not in _rules(_report(res.run_dir))
        px = load_table(w, "prices")
        s = px[(px["id"] == "EUNL GY Equity") & (px["field"] == "tot_return_index_gross_dvds")]
        return s.set_index(pd.to_datetime(s["value_date"]))["value"].sort_index()

    base = SPEC_YAML.replace("start: 2023-01-02", "start: 2021-01-04")
    one = tr(base, "one")
    split = tr(
        base.replace("price_ca_adj: RAW", "price_ca_adj: RAW\nmax_years_per_query: 1"), "split"
    )
    assert split.index.equals(one.index) and not split.index.duplicated().any()
    pd.testing.assert_series_equal(split.pct_change(), one.pct_change(), rtol=1e-9)


def test_window_without_shared_day_is_dropped_not_misplaced() -> None:
    from rpp.data.ingest.normalize import _chain_rebased

    def part(q: str, days: list[str], vals: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {"id": "X", "field": "tot_return_index_gross_dvds",
             "value_date": pd.to_datetime(days), "value": vals, "_part": q}
        )  # fmt: skip

    issues: list[Issue] = []
    out = _chain_rebased(
        [
            part("a", ["2024-01-02", "2024-01-03"], [100.0, 110.0]),
            part("b", ["2024-01-03", "2024-01-04"], [50.0, 55.0]),  # shares 01-03: x2.2
            part("c", ["2024-02-01"], [7.0]),  # shares nothing: dropped
        ],
        issues,
    )
    got = pd.concat(out).set_index("value_date")["value"]
    assert list(got) == [100.0, 110.0, pytest.approx(121.0)]
    assert [i.rule for i in issues] == ["chain_gap"]


def test_rebased_total_return_keeps_its_level_across_bundles_with_other_starts(
    ws: Workspace, tmp_path: Path
) -> None:
    # A TR index that grows faster than the price (a distributing fund) restarts at the price on
    # each bundle's first day. A later bundle with another start must not "revise" the stored
    # levels or make the latest view jump where its data starts (review of PR 8, M1).
    def bundle(start: str, name: str) -> Path:
        text = SPEC_YAML.replace("start: 2023-01-02", f"start: {start}")
        return run_download(FakeBql(), DownloadSpec.from_yaml_text(text), tmp_path / name,
                            log=lambda _m: None)  # fmt: skip

    def tr(df: pd.DataFrame) -> pd.Series:
        s = df[(df["id"] == "EUNL GY Equity") & (df["field"] == "tot_return_index_gross_dvds")]
        return s.set_index(pd.to_datetime(s["value_date"]))["value"].sort_index()

    first = ingest_bundle(ws, bundle("2023-01-02", "a"))
    stored = tr(load_table(ws, "prices"))
    res = ingest_bundle(ws, bundle("2023-06-01", "b"))
    assert res.accepted, _report(res.run_dir)["issues"]
    revs = [i for i in _report(res.run_dir)["issues"] if i["rule"] == "revision"]
    assert not [i for i in revs if "tot_return" in i["message"]], revs
    latest = tr(as_of(load_table(ws, "prices"), "prices", datetime(2100, 1, 1, tzinfo=UTC)))
    pd.testing.assert_series_equal(latest, stored, check_names=False, rtol=1e-9)
    assert first.accepted


def test_rebased_series_with_no_day_in_common_with_the_store_is_refused(
    ws: Workspace, tmp_path: Path
) -> None:
    a = SPEC_YAML.replace("start: 2023-01-02", "start: 2021-01-04").replace(
        "end: 2023-12-29", "end: 2021-12-31"
    )
    ingest_bundle(ws, run_download(FakeBql(), DownloadSpec.from_yaml_text(a), tmp_path / "a",
                                   log=lambda _m: None))  # fmt: skip
    res = ingest_bundle(ws, _bundle(tmp_path, name="b"))
    assert not res.accepted
    assert "rebased_no_common_day" in _rules(_report(res.run_dir))
