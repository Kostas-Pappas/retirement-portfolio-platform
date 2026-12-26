"""Step 5.4b: weekly EUR returns, their corrections, and the rebuilt-index report."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _fakestocks import GONE, SPEC, FakeStocks

import rpp.universe.stocks.report as report
from rpp.cli import main
from rpp.config.models import Workspace
from rpp.data.bquant.stocks import StockSpec, run_stock_download
from rpp.data.ingest.pipeline import ingest_bundle
from rpp.universe.stocks.returns import cap_weighted, weekly_returns_eur

FRIDAYS = pd.date_range("2020-01-03", periods=30, freq="W-FRI")


def _tables(
    tr: dict[str, list[float]], px: dict[str, list[float]] | None = None, ccy: str = "EUR",
    fx: list[float] | None = None, last_list: str = "2020-06-30",
) -> dict[str, pd.DataFrame]:  # fmt: skip
    px = px or tr
    weekly = pd.concat(
        pd.DataFrame({"id": k, "date": FRIDAYS[: len(v)], "tr": v, "px": px[k], "currency": ccy})
        for k, v in tr.items()
    )
    rates = pd.DataFrame({"currency": "USD", "date": FRIDAYS, "per_eur": fx or [1.0] * 30})
    ref = pd.DataFrame({"id": list(tr), "crncy": ccy})
    members = pd.DataFrame({"id": list(tr), "list_date": pd.Timestamp(last_list)})
    return {"weekly": weekly, "fx": rates, "reference": ref, "members": members}


def _flat(n: int = 30) -> list[float]:
    return [100.0] * n


def test_returns_are_converted_to_euro() -> None:
    fx = [1.0, 1.25, *[1.25] * 28]  # the dollar loses a fifth
    r = weekly_returns_eur(_tables({"A": [100, 110, *[110] * 28]}, ccy="USD", fx=fx))
    assert r.ret["A"].iloc[1] == pytest.approx(1.10 / 1.25 - 1)
    assert r.ret["A"].iloc[2:].abs().max() < 1e-12 and r.log.empty


def test_split_error_uses_the_price_return() -> None:
    tr = [100.0, 10.2, *[10.2] * 28]  # a 10:1 consolidation missed by the total return
    px = [50.0, 51.0, *[51.0] * 28]
    r = weekly_returns_eur(_tables({"A": tr}, {"A": px}))
    assert r.ret["A"].iloc[1] == pytest.approx(0.02)
    assert list(r.log["rule"]) == ["split error"]


def test_a_large_payout_is_not_a_split_error() -> None:
    tr, px = [100.0, 104.0, *[104.0] * 28], [100.0, 40.0, *[40.0] * 28]  # a spin-off
    r = weekly_returns_eur(_tables({"A": tr}, {"A": px}))
    assert r.ret["A"].iloc[1] == pytest.approx(0.04) and r.log.empty


def test_reversal_is_smoothed_and_a_crash_is_not() -> None:
    a = [100.0, 1000.0, 90.0, *[90.0] * 27]
    b = [100.0, 20.0, *[20.0] * 28]  # a crash that stays
    r = weekly_returns_eur(_tables({"A": a, "B": b}))
    assert (1 + r.ret["A"].iloc[1:3]).prod() == pytest.approx(0.9)
    assert r.ret["A"].iloc[1] == pytest.approx(0.9**0.5 - 1)
    assert r.ret["B"].iloc[1] == pytest.approx(-0.8)
    assert list(r.log["id"]) == ["A"]


def test_collapse_before_the_end_is_a_total_loss_and_a_takeover_is_not() -> None:
    bust = [100.0] * 15 + [30.0]
    bid = [100.0] * 15 + [130.0]
    t = _tables({"BUST": bust, "BID": bid, "ON": _flat()}, last_list="2020-03-31")
    r = weekly_returns_eur(t)
    assert r.ret["BUST"].iloc[16] == -1.0 and r.ret["BUST"].iloc[17:].isna().all()
    assert r.ret["BID"].iloc[16:].isna().all()
    assert list(r.log["id"]) == ["BUST"]
    assert weekly_returns_eur(t, ["BUST"]).log.empty  # listed as paid out
    t["members"]["list_date"] = pd.Timestamp("2019-06-28")  # it had left the index long before
    assert weekly_returns_eur(t).log.empty


def test_a_fall_just_under_the_limit_needs_the_list_of_total_losses() -> None:
    t = _tables({"SHUT": [100.0] * 15 + [51.0], "ON": _flat()}, last_list="2020-03-31")
    r = weekly_returns_eur(t)
    assert r.log.empty and r.ret["SHUT"].iloc[16:].isna().all()  # paid out at the last price
    r = weekly_returns_eur(t, total_loss=["SHUT", "ON"])
    assert r.ret["SHUT"].iloc[16] == -1.0 and list(r.log["id"]) == ["SHUT"]
    assert r.ret["ON"].iloc[1:].eq(0).all()  # still trading: nothing is lost


def test_a_ticker_used_again_after_years_has_no_return_across_the_gap() -> None:
    days = pd.to_datetime(["2015-01-02", "2015-01-09", "2020-01-03", "2020-01-10"])
    w = pd.DataFrame({"id": "A", "date": days, "tr": [100.0, 110, 4, 5], "px": [100.0, 110, 4, 5],
                      "currency": "USD"})  # fmt: skip
    fx = pd.DataFrame({"currency": "USD", "date": days, "per_eur": [1.0, 1.0, 1.5, 1.5]})
    t = _tables({"A": _flat()}) | {"weekly": w, "fx": fx}
    r = weekly_returns_eur(t).ret["A"].dropna()
    assert r[r != 0].to_dict() == pytest.approx({days[1]: 0.10, days[3]: 0.25})


def test_missing_weeks_keep_the_last_value() -> None:
    t = _tables({"A": [100, 110, 121], "ON": _flat()})
    t["weekly"] = t["weekly"][~(t["weekly"]["id"].eq("A") & t["weekly"]["date"].eq(FRIDAYS[1]))]
    r = weekly_returns_eur(t).ret["A"]
    assert r.iloc[1] == 0 and r.iloc[2] == pytest.approx(0.21) and r.iloc[3:].isna().all()


def test_unknown_currency_is_an_error() -> None:
    with pytest.raises(ValueError, match="no exchange rate"):
        weekly_returns_eur(_tables({"A": _flat()}, ccy="XXX"))


def test_index_rebuild_by_hand() -> None:
    ret = pd.DataFrame({"A": [9.0, 0.10, 0.10, 0.0], "B": [9.0, -0.10, np.nan, np.nan]},
                       index=FRIDAYS[:4])  # fmt: skip
    # listed on a Wednesday: bought on that week's Friday, whose own return (9.0) is not earned
    e = pd.DataFrame({"list_date": pd.Timestamp("2020-01-01"), "id": ["A", "B"],
                      "market_cap_eur": [3.0, 1.0]})  # fmt: skip
    r = cap_weighted(e, ret)
    assert list(r.index) == list(FRIDAYS[1:4])
    v = [0.75 * 1.1 + 0.25 * 0.9, 0.75 * 1.21 + 0.25 * 0.9]
    assert r.iloc[0] == pytest.approx(v[0] - 1) and r.iloc[1] == pytest.approx(v[1] / v[0] - 1)
    assert cap_weighted(e, ret, equal=True).iloc[0] == pytest.approx(0.0)


def test_report_on_a_downloaded_bundle(
    ws: Workspace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    z = run_stock_download(
        FakeStocks(), StockSpec.from_yaml_text(SPEC), tmp_path, log=lambda _: None, pause=0
    )
    ingest_bundle(ws, z)
    rules = tmp_path / "rules.yaml"
    rules.write_text(
        "min_market_cap_eur: 1000000000\nposition_eur: 0\nadv_multiple: 0\nadv_months: 3\n"
    )
    args = ["stock-report", str(ws.root), str(tmp_path / "out"), "--rules", str(rules)]
    with pytest.raises(LookupError, match="no ETF bundle"):
        main(args)
    days = pd.bdate_range("2004-09-01", "2006-03-31")  # the fake's shares rise by 1 a day
    px = pd.DataFrame({"id": "NDDUWI Index", "field": "px_last", "value_date": days,
                       "value": np.arange(len(days)) + 100.0, "ingested_at": 0})  # fmt: skip
    px = pd.concat([px, px.assign(id="EURUSD Curncy", value=1.0)])
    monkeypatch.setattr(report, "load_table", lambda _ws, _t: px)
    one = (("Big ones", "BIG Index", "NDDUWI Index", "USD", 0.5, 1.0),)
    monkeypatch.setattr(report, "REBUILDS", one)
    assert main(args) == 0
    text = capsys.readouterr().out
    assert "| Big ones |" in text and "PASS" in text and "2005-12-30" in text
    assert (tmp_path / "out" / "companies.csv").is_file()
    gone = pd.read_csv(tmp_path / "out" / "ended.csv")
    assert list(gone["id"]) == [GONE] and list(gone["counted_as"]) == ["last price"]
    assert f"({GONE}) | 2005-08-10 | 0% | x | last price |" in text
    monkeypatch.setattr(report, "REBUILDS", ((*one[0][:4], 0.0, 1.0),))
    assert main([*args[:2], str(tmp_path / "out2"), *args[3:]]) == 1
