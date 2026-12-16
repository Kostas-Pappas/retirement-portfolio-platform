from __future__ import annotations

import textwrap
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from rpp.data.bquant.downloader import DownloadSpec
from rpp.data.pit.cash import compound_act360, missing_fixings, splice

CASH = {
    "day_count": "ACT/360",
    "base": [
        {"id": "EONIA Index", "from": None, "to": "2019-09-30"},
        {"id": "ESTRON Index", "from": "2019-10-01", "to": None},
    ],
}


def _px(sid: str, lo: str, hi: str, rate: float) -> pd.DataFrame:
    d = pd.date_range(lo, hi, freq="B")
    return pd.DataFrame({"id": sid, "field": "px_last", "value_date": d, "value": rate})


PRICES = pd.concat(
    [
        _px("EONIA Index", "2019-09-02", "2019-10-31", -0.40),  # continues after 2019-09-30
        _px("ESTRON Index", "2019-10-01", "2019-10-31", -0.55),
    ]
)


def test_base_splice_cuts_each_series_at_its_dates() -> None:
    s = splice(PRICES, CASH)
    eonia = s[s["source_id"] == "EONIA Index"]["value_date"]
    estr = s[s["source_id"] == "ESTRON Index"]["value_date"]
    assert eonia.max() == pd.Timestamp("2019-09-30")  # EONIA after the switch never leaks in
    assert estr.min() == pd.Timestamp("2019-10-01")
    assert not s["value_date"].duplicated().any()


def test_act360_compounding_uses_calendar_days() -> None:
    f = pd.DataFrame(
        {
            "value_date": pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09"]),  # Fri, Mon
            "rate": [3.6, 3.6, 3.6],
        }
    )
    idx = compound_act360(f)
    # Friday's fixing accrues 3 calendar days (over the weekend), Monday's 1 day.
    assert idx.iloc[1] == pytest.approx(1 + 0.036 * 3 / 360)
    assert idx.iloc[2] == pytest.approx((1 + 0.036 * 3 / 360) * (1 + 0.036 / 360))


def test_overlapping_segments_are_rejected() -> None:
    bad = {**CASH, "base": [{"id": "EONIA Index", "to": None}, {"id": "ESTRON Index"}]}
    with pytest.raises(ValueError, match="overlap"):
        splice(PRICES, bad)


SPEC = """\
name: x
start: 2015-01-01
securities:
  - {id: "EONIA Index", role: rate, purpose: cash_base}
  - {id: "ESTRON Index", role: rate, purpose: cash_base}
cash_rate:
  day_count: ACT/360
  base:
    - {id: "EONIA Index", to: 2019-09-30}
    - {id: "ESTRON Index", from: %s}
"""


def test_spec_rejects_a_sensitivity_section() -> None:
    with pytest.raises(ValueError, match="only day_count and base"):
        DownloadSpec.from_yaml_text(
            (SPEC % "2019-10-01") + '  sensitivity:\n    - {id: "EONIA Index"}\n'
        )


def test_spec_cash_validation() -> None:
    s = DownloadSpec.from_yaml_text(SPEC % "2019-10-01", today=date(2026, 1, 2))
    assert s.cash_rate is not None
    assert s.cash_rate["base"][1] == {"id": "ESTRON Index", "from": "2019-10-01", "to": None}
    with pytest.raises(ValueError, match="contiguous"):
        DownloadSpec.from_yaml_text(SPEC % "2019-10-02")
    with pytest.raises(ValueError, match="ACT/360"):
        DownloadSpec.from_yaml_text((SPEC % "2019-10-01").replace("ACT/360", "ACT/365"))
    with pytest.raises(ValueError, match="real_return_deflator"):
        DownloadSpec.from_yaml_text(
            textwrap.dedent("""\
            name: x
            start: 2015-01-01
            securities:
              - {id: A, role: macro, purpose: real_return_deflator}
              - {id: B, role: macro, purpose: real_return_deflator}
            """)
        )


def test_repo_config_parses() -> None:
    cfg = Path(__file__).parents[1] / "config/bquant/test-universe.yaml"
    s = DownloadSpec.from_yaml_text(cfg.read_text(encoding="utf-8"))
    purposes = {x["id"]: x.get("purpose") for x in s.securities}
    assert purposes["CPTFEMU Index"] == "linker_indexation"
    assert purposes["CPALEMU Index"] == "real_return_deflator"
    assert s.cash_rate and [x["id"] for x in s.cash_rate["base"]] == ["EONIA Index", "ESTRON Index"]


def test_cutover_with_pks_bloomberg_fixtures() -> None:
    """Values PK retrieved in BQuant (2026-12-16, % p.a.). Bloomberg keeps printing EONIA after
    the switch (e.g. 2019-10-01 -0.464, 2019-10-02 -0.466): the date alone must exclude it."""
    rows = [
        ("EONIA Index", "2019-09-30", -0.451),
        ("EONIA Index", "2019-10-01", -0.464),
        ("EONIA Index", "2019-10-02", -0.466),
        ("ESTRON Index", "2019-10-01", -0.549),
        # EUR STR for 2019-10-02 deliberately missing: EONIA must still not fill the gap.
    ]
    px = pd.DataFrame(
        [
            {"id": i, "field": "px_last", "value_date": pd.Timestamp(d), "value": v}
            for i, d, v in rows
        ]
    )
    s = splice(px, CASH)
    got = {(r.source_id, r.value_date.date().isoformat()): r.rate for r in s.itertuples()}
    assert got == {
        ("EONIA Index", "2019-09-30"): -0.451,
        ("ESTRON Index", "2019-10-01"): -0.549,
    }
    # With 2019-10-02 also present for EONIA only, the missing EUR STR day stays a visible gap.
    px2 = pd.concat(
        [px, pd.DataFrame([{"id": "ESTRON Index", "field": "px_last",
                            "value_date": pd.Timestamp("2019-10-03"), "value": -0.555}])]
    )  # fmt: skip
    s2 = splice(px2, CASH)
    assert list(missing_fixings(s2)) == [pd.Timestamp("2019-10-02")]
    assert pd.Timestamp("2019-10-02") not in set(s2["value_date"])


def test_ecb_verified_fixtures_splice_and_weekend_accrual() -> None:
    """EONIA and EUR STR fixings that the reviewer matched exactly to the ECB Data Portal
    (EON.D.EONIA_TO.RATE, EST.B.EU000A2X2A25.WT) and to Bloomberg, 2026-12-16."""
    eonia = {"2019-09-27": -0.452, "2019-09-30": -0.451, "2019-10-01": -0.464,
             "2019-10-02": -0.466, "2019-10-03": -0.470, "2019-10-04": -0.468}  # fmt: skip
    estr = {"2019-10-01": -0.549, "2019-10-02": -0.551, "2019-10-03": -0.555,
            "2019-10-04": -0.553}  # fmt: skip
    px = pd.DataFrame(
        [
            {"id": sid, "field": "px_last", "value_date": pd.Timestamp(d), "value": v}
            for sid, vals in (("EONIA Index", eonia), ("ESTRON Index", estr))
            for d, v in vals.items()
        ]
    )
    s = splice(px, CASH)
    assert list(s["rate"]) == [-0.452, -0.451, -0.549, -0.551, -0.555, -0.553]
    idx = compound_act360(s)
    # Friday 2019-09-27 accrues 3 calendar days at EONIA; 2019-09-30 one day at EONIA; then STR.
    expected = (1 - 0.00452 * 3 / 360) * (1 - 0.00451 / 360)
    assert idx[pd.Timestamp("2019-10-01")] == pytest.approx(expected, rel=1e-15)
    for d, r in (("2019-10-01", -0.549), ("2019-10-02", -0.551), ("2019-10-03", -0.555)):
        expected *= 1 + r / 100 / 360
        nxt = pd.Timestamp(d) + pd.Timedelta(days=1)
        assert idx[nxt] == pytest.approx(expected, rel=1e-15)


def test_missing_first_estr_day_is_never_covered_by_eonia() -> None:
    px = pd.DataFrame(
        [
            {"id": "EONIA Index", "field": "px_last", "value_date": pd.Timestamp(d), "value": v}
            for d, v in (("2019-09-27", -0.452), ("2019-09-30", -0.451), ("2019-10-01", -0.464))
        ]
        + [
            {"id": "ESTRON Index", "field": "px_last", "value_date": pd.Timestamp(d), "value": v}
            for d, v in (("2019-10-02", -0.551), ("2019-10-03", -0.555))
        ]
    )
    s = splice(px, CASH)
    assert list(s["value_date"].dt.strftime("%m-%d")) == ["09-27", "09-30", "10-02", "10-03"]
    with pytest.raises(ValueError, match="across EONIA Index -> ESTRON Index"):
        compound_act360(s)


def test_long_gaps_are_refused_but_easter_is_not() -> None:
    def fx(days: list[str]) -> pd.DataFrame:
        return pd.DataFrame(
            {"value_date": pd.to_datetime(days), "rate": -0.5, "source_id": "ESTRON Index"}
        )

    # Maundy Thursday -> Easter Tuesday 2021 (Good Friday and Easter Monday closed): 5 days.
    assert len(compound_act360(fx(["2021-04-01", "2021-04-06", "2021-04-07"]))) == 3
    with pytest.raises(ValueError, match="fixing gap"):
        compound_act360(fx(["2021-04-01", "2021-04-08"]))
