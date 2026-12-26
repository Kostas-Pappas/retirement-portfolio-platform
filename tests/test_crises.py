"""Step 5.9: crises and shocks, on made-up companies and hand-worked cases."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_backtest import _inputs
from test_sleeves import RULES, _companies
from test_sleeves import _study as _step_5_8

from rpp.backtest.report import Inputs
from rpp.research.crises import (
    Crisis,
    CrisisReport,
    CrisisStudy,
    _mix,
    absolute,
    load_crises,
    longest_below_peak,
    matched_share,
    names_in_funds,
    relative,
    run_crises,
    write_crises,
)
from rpp.research.sleeves import Market, build_market
from rpp.research.study import study_kind
from rpp.scenarios.paths import YEAR, PathCase, World, change, own_spread
from rpp.scenarios.shocks import Bond, Shares, Shock, betas

REPO = Path(__file__).resolve().parents[1]
FILE = REPO / "config/research/step-5.9-crises.yaml"


def _x() -> Inputs:
    """The two made-up funds, A (shares, worldwide) and B (bonds), from 2016, with holdings."""
    x = _inputs()
    days = pd.bdate_range("2016-06-01", "2025-12-31")
    rng = np.random.default_rng(8)
    prices = x.data.prices
    first = prices[prices["id"].eq("EURUSD Curncy")].iloc[[0]]
    early = pd.Timestamp("2016-05-31")
    more = [first.assign(value_date=early),
            first.assign(id="ESTRON Index", value=2.0, value_date=early),
            first.assign(id="CPALEMU Index", value=100.0, value_date=early),
            pd.DataFrame({"id": "I Index", "field": "px_last", "value_date": days,
                          "value": 100 * np.cumprod(1 + rng.normal(4e-4, 0.009, len(days)))}),
            ]  # fmt: skip
    held = pd.DataFrame({
        "fund": x.histories["A"].listing, "security": ["S79 GR Equity", "BIG US Equity"],
        "weight": [0.4, 0.6], "report_date": pd.Timestamp("2025-06-30"),
        "available_at": pd.Timestamp("2021-06-30", tz="UTC"),
    })  # fmt: skip
    data = replace(x.data, prices=pd.concat([prices, *more], ignore_index=True), holdings=held)
    histories = {}
    for b, vol in (("A", 0.009), ("B", 0.003)):
        h = x.histories[b]
        level = 100 * np.cumprod(1 + rng.normal(3e-4, vol, len(days)))
        s = pd.DataFrame({"level": level, "layer": str(h.series["layer"].iloc[-1])}, index=days)
        histories[b] = replace(h, series=s)
    return replace(x, data=data, histories=histories,
                   blocks=[replace(b, group="equity" if b.id == "A" else "bonds")
                           for b in x.blocks if b.id in "AB"])  # fmt: skip


def _study() -> CrisisStudy:
    s = load_crises(FILE)
    crises = [Crisis("Bad year", date(2022, 1, 3), date(2022, 11, 30)),
              Crisis("Before all lists", date(2017, 1, 1), date(2018, 1, 1))]  # fmt: skip
    base = replace(_step_5_8(), sleeve=0.2, sleeves=60)
    base = replace(base, windows=[base.windows[1], base.windows[0]])
    paths = [replace(p, crisis="Bad year" if p.crisis else None, years=2 if p.years else None,
                     draws=min(p.draws, 6))
             for p in s.paths]  # fmt: skip
    shocks = [replace(k, shares={**k.shares}) for k in s.shocks]
    return replace(
        s, base=base, shares=[0.1, 0.2], rolling_years=[1, 3], crises=crises, paths=paths,
        etf_only=Crisis("Early", date(2016, 12, 31), date(2017, 12, 31)), path_sleeves=60,
        path_window=base.windows[1].id, extra_return=[-0.05, 0.1], shocks=shocks,
        subperiods=[Crisis("late", date(2022, 12, 30), None)], known={},
        matched={"months": 36, "min_months": 24, "own_risk_weeks": 260},
        bonds={"B": Bond("EUR", 7.0, 80.0)},
    )  # fmt: skip


@pytest.fixture(scope="module")
def market() -> Market:
    return build_market(_study().base, _x(), _companies(), RULES)


@pytest.fixture(scope="module")
def report() -> CrisisReport:
    return run_crises(_study(), _x(), _companies(), RULES)


def test_the_study_file_loads() -> None:
    s = load_crises(FILE)
    assert study_kind(FILE) == "crises"
    assert s.shares == [0.05, 0.1, 0.15, 0.2] and s.base.counts == [10, 15, 20, 30]
    for share in s.shares:
        at = s.at(share)
        assert at.etf_book["EQ_GLOBAL"] == pytest.approx(0.64 - share)
        assert sum(at.etf_book.values()) + at.sleeve == pytest.approx(1)
    # At 20% it is the portfolio of step 5.8.
    assert s.at(0.2).etf_book == pytest.approx(dict(s.base.etf_book))
    with pytest.raises(ValueError, match="stock shares"):
        replace(s, shares=[0.7])
    with pytest.raises(ValueError, match="unknown crisis"):
        replace(s, crises=s.crises[1:])


def test_time_below_a_peak() -> None:
    v = np.array([[1.0, 1.0], [0.9, 1.1], [0.8, 1.0], [1.0, 1.05], [1.2, 1.0]])
    longest, still = longest_below_peak(v)
    assert longest.tolist() == [2, 3] and still.tolist() == [0, 1]


def test_measures_by_hand() -> None:
    weeks = pd.date_range("2020-01-03", periods=202, freq="W-FRI")
    rng = np.random.default_rng(2)
    v = 100 * np.cumprod(1 + rng.normal(0.001, 0.02, (202, 3)), axis=0)
    prices = 1.0005 ** np.arange(202.0)
    a = absolute(v, prices, weeks, 100.0, [1, 3, 5])
    real = pd.DataFrame(v / prices[:, None], weeks)
    assert a["end_real_eur"] == pytest.approx(real.iloc[-1])
    assert a["max_fall_real"] == pytest.approx((real / real.cummax() - 1).min())
    assert a["worst_1y_real"] == pytest.approx((real / real.shift(52) - 1).min(), abs=2e-3)
    assert "worst_5y_real" not in a
    # Months end on their last Friday, the unfinished last one is left out.
    r = pd.DataFrame(v, weeks).groupby(weeks.to_period("M")).last().iloc[:-1]
    r = pd.concat([pd.DataFrame(v[:1]), r]).pct_change().dropna()
    assert a["volatility"] == pytest.approx(r.std() * np.sqrt(12))
    worst = r[0].nsmallest(int(np.ceil(len(r) * 0.05)))
    assert a["es95_month"][0] == pytest.approx(-worst.mean())
    b = relative(v, v[:, 0], weeks, prices, [1])
    assert b["ahead_eur"][0] == 0 and b["tracking_error"][0] == 0 and b["max_fall_vs"][0] == 0
    ratio = pd.Series(v[:, 1] / v[:, 0])
    assert b["max_fall_vs"][1] == pytest.approx((ratio / ratio.cummax() - 1).min())


def test_the_matched_benchmark_has_the_asked_volatility() -> None:
    s = _study()
    rng = np.random.default_rng(5)
    m = pd.DataFrame({"A": rng.normal(0, 0.05, 60), "B": rng.normal(0, 0.01, 60)})
    assert matched_share(s, m, ["A"], 0.0) == pytest.approx(s.control["A"], abs=1e-4)
    e = matched_share(s, m, ["A"], 0.0009)
    cov, w0, w = m.cov() * 12, pd.Series(s.control), pd.Series(_mix(s.control, ["A"], e))
    assert w.sum() == pytest.approx(1) and w["A"] == pytest.approx(e)
    assert w @ cov @ w == pytest.approx(w0 @ cov @ w0 + 0.0009, rel=1e-3)


def test_shocks_by_hand() -> None:
    held = Shares(["us", "europe"], ["USD", "EUR"], np.array([True, False]), np.array([1.5, 1.0]))
    s = Shock("x", shares={"us": -0.4, "europe": -0.1}, currencies={"USD": -0.2},
              rates={"EUR": 0.02}, giants=-0.1)  # fmt: skip
    # The currency is applied once, to what is left after the fall in dollars.
    assert held.value(s) == pytest.approx([(1 - 0.7) * 0.8 - 1, -0.1])
    assert held.effects(s)[:, :2] == pytest.approx(np.array([[-0.7, -0.2], [-0.1, 0.0]]))
    assert Shares(["us"], ["USD"], np.array([False]), np.array([3.0])).value(s)[0] == -1
    assert Bond("EUR", 7, 80).value(s) == pytest.approx(-0.14 + 40 * 0.0004)
    assert Bond("USD", 7, 80).value(s) == 0
    given = s.inputs()
    assert (given["source"] == "set in the study file").sum() == 5
    with pytest.raises(ValueError, match="unknown"):
        Shock("y", shares={"mars": -1})


def test_share_classes_are_found_in_a_fund() -> None:
    ref = pd.DataFrame({
        "id": ["GOOG UW Equity", "GOOGL UQ Equity", "NESN SE Equity", "X UN Equity"],
        "fundamental_ticker": ["GOOGL US Equity"] * 2 + ["NESN SW Equity", "X US Equity"],
    })  # fmt: skip
    got = names_in_funds(ref, {"GOOGL US Equity", "NESN SW Equity"})
    assert got == {"GOOG US", "GOOGL US", "NESN SW"}


def test_betas_are_moved_half_way_to_one() -> None:
    days = pd.RangeIndex(300)
    rng = np.random.default_rng(1)
    m = pd.Series(rng.normal(0, 0.02, 300), days)
    ret = pd.DataFrame({"twice": 2 * m, "new": np.r_[np.full(280, np.nan), 3 * m[280:]]})
    b = betas(ret, m, 52, 0.5)
    assert b["twice"] == pytest.approx(1.5) and b["new"] == 1


def _change(m: Market, case: PathCase) -> tuple[World, World, int]:
    w = World(m.panel.ret, m.etf, m.real)
    start = int(m.panel.list_week[0])
    half = np.full(len(m.panel.weeks), 0.5)
    return w, change(case, w, m, start, "A", half, {"c": (150, 160)}, None), start


def test_paths_change_what_they_say(market: Market) -> None:
    m = market
    a, b = m.blocks.index("A"), m.blocks.index("B")
    n = len(m.panel.weeks)
    ended = ~m.panel.live

    w, c, s = _change(m, PathCase("flat", real_share_growth=0.0))
    assert np.prod(1 + c.etf[s + 1 :, a]) == pytest.approx(w.prices[-1] / w.prices[s])
    live = m.panel.live[s + 1 :]
    ratio = (1 + c.ret[s + 1 :][live]) / (1 + w.ret[s + 1 :][live])
    assert np.ptp(ratio) < 1e-9 and (c.ret[ended] == w.ret[ended]).all()
    assert (c.etf[:, b] == w.etf[:, b])[1:].all() and (c.ret[: s + 1] == w.ret[: s + 1]).all()

    w, c, s = _change(m, PathCase("prices", years=2, inflation=0.04, bonds=-0.03))
    t = 2 * YEAR
    assert c.prices[s] == w.prices[s]
    assert c.prices[-1] / w.prices[-1] == pytest.approx(1.04 ** (round(t) / YEAR))
    gone = np.prod(1 + c.etf[s + 1 :, b]) / np.prod(1 + w.etf[s + 1 :, b])
    assert gone == pytest.approx(0.97 ** (round(t) / YEAR))
    assert (c.etf[1:, a] == w.etf[1:, a]).all() and (c.ret == w.ret).all()

    # The last year only.
    w, c, s = _change(m, PathCase("late", years=1, last=True, inflation=0.04, bonds=-0.03))
    k = n - 1 - round(YEAR)
    assert (c.etf[1 : k + 1] == w.etf[1 : k + 1]).all() and (
        c.prices[: k + 1] == w.prices[: k + 1]
    ).all()
    assert (c.etf[k + 1 :, b] < w.etf[k + 1 :, b]).all()
    assert c.prices[-1] / w.prices[-1] == pytest.approx(1.04 ** (round(YEAR) / YEAR))

    w, c, s = _change(m, PathCase("deeper", crisis="c", times=1.5))
    assert c.etf[151:161, a] == pytest.approx(1.5 * w.etf[151:161, a])
    assert (c.etf[161:] == w.etf[161:]).all() and c.ret.min() >= -1

    w, c, s = _change(m, PathCase("dollar", years=1, dollar=-0.1))
    us, eu = (m.panel.ids.index(i) for i in ("S9", "S10"))
    y = slice(s + 1, s + 1 + round(YEAR))
    assert np.prod((1 + c.ret[y, us]) / (1 + w.ret[y, us])) == pytest.approx(0.9, abs=2e-3)
    assert (c.ret[:, eu] == w.ret[:, eu]).all()
    fund = np.prod((1 + c.etf[y, a]) / (1 + w.etf[y, a]))
    assert fund == pytest.approx(0.95, abs=3e-3)

    w, c, s = _change(m, PathCase("giants", giants=2, lag=-0.1))
    size = np.nan_to_num(m.panel.size[0]) * m.panel.ok[0]
    top = np.argsort(-size)[:2]
    changed = np.flatnonzero((c.ret != w.ret).any(0))
    assert set(changed) == set(top)
    step = 1 - 0.9 ** (1 / YEAR)
    lost = 1 - (1 + c.etf[s + 1, a]) / (1 + w.etf[s + 1, a])
    assert lost == pytest.approx(step * size[top].sum() / size.sum())

    w, c, s = _change(m, PathCase("bonds", bond_correlation=0.6))
    x, y_ = c.etf[s + 1 :, a], c.etf[s + 1 :, b]
    assert np.corrcoef(x, y_)[0, 1] == pytest.approx(0.6)
    old = w.etf[s + 1 :, b]
    assert (y_.mean(), y_.std()) == pytest.approx((old.mean(), old.std()))

    w, c, s = _change(m, PathCase("own", shared_own_risk=0.3, seed=1))
    full = np.flatnonzero(m.panel.live[s + 1 :].all(0))

    def own(z: World) -> np.ndarray:
        return z.ret[s + 1 :, full] - m.index[s + 1 :, None]

    before, after = (np.corrcoef(own(z).T)[np.triu_indices(len(full), 1)].mean() for z in (w, c))
    assert after - before * 0.7 == pytest.approx(0.3, abs=0.03)
    # One path has a common drift; it is as wide as a random mean, not a bias.
    drift = own(c).mean(0) - own(w).mean(0)
    assert np.abs(drift).max() < 4 * own(w).std(0).max() * np.sqrt(0.3 / len(own(w)))
    assert n == len(c.ret)


def test_own_spread_counts_only_weeks_on_a_list(market: Market) -> None:
    p, m = market.panel, market
    start, week = int(p.list_week[0]), int(p.list_week[2])
    k = int(np.flatnonzero(p.live[start + 1 :].all(0) & p.keep.all(0))[0])
    keep = p.keep.copy()
    keep[:2, k] = False  # joins with the third list
    late = replace(p, keep=keep)
    avg, sd = own_spread(late, p.ret, m.index, start, 26)
    own = (p.ret[:, k] - m.index)[week + 1 :]
    assert (avg[k], sd[k]) == pytest.approx((own.mean(), own.std(ddof=1)))

    jump = p.ret.copy()
    jump[week - 1, k] = 400.0  # before it joined
    assert own_spread(late, jump, m.index, start, 26)[1][k] == sd[k]
    assert own_spread(p, jump, m.index, start, 26)[1][k] > 10

    keep[2:, k] = False  # never listed: the median company
    avg, never = own_spread(replace(p, keep=keep), p.ret, m.index, start, 26)
    others = np.delete(never, k)
    assert avg[k] == 0 and others.min() < never[k] < others.max()
    with pytest.raises(ValueError, match="no company"):
        own_spread(p, p.ret, m.index, start, 10_000)


def test_nothing_changes_without_a_change(market: Market) -> None:
    w, c, _ = _change(market, PathCase("same"))
    assert np.array_equal(w.ret, c.ret) and np.array_equal(w.etf, c.etf, equal_nan=True)


def test_the_whole_study_on_made_up_data(report: CrisisReport) -> None:
    c = report.tables["checks"]
    assert report.passed, c[~c["result"]].to_string()
    t = report.tables
    o = t["observed"]
    assert len(o) == 2 * (1 + 2 * 2 * 2)
    zero = o[o["window"].eq("primary") & o["reading"].eq("zero alpha")]
    zero = zero.set_index(["stock_share", "companies"])
    te = zero["tracking_error_p50"]
    # Half the stock share is half the distance from P0; fewer companies are further away.
    assert te[0.2, 5] / te[0.1, 5] == pytest.approx(2, rel=0.05) and te[0.2, 5] > te[0.2, 10]
    assert (zero["share_of_volatility_p50"] > 0).all()
    assert set(t["crises"]["crisis"]) == {"Bad year"}
    crisis = t["crises"].iloc[0]
    parts = [v for k, v in crisis.items() if str(k).startswith("from_") and str(k).endswith("mean")]
    assert sum(parts) == pytest.approx(crisis["loss_mean"])
    # The unchanged path is the observed zero-alpha run.
    p = t["paths"]
    assert set(p["case"]) == {"Unchanged (zero alpha)", *(x.id for x in report.study.paths)}
    e = t["extra_return"]
    same = p[p["case"].eq("Unchanged (zero alpha)") & (p["stock_share"] > 0)]
    none = e[e["extra_return"] == 0]
    assert same["end_real_eur_p50"].to_numpy() == pytest.approx(zero["end_real_eur_p50"].to_numpy())
    assert same["end_real_eur_p50"].to_numpy() == pytest.approx(none["end_real_eur_p50"].to_numpy())
    # P0-RM goes through the same change; unchanged, it is the observed one.
    seen = zero["ahead_eur_rm_p50"].to_numpy()
    assert same["ahead_eur_rm_p50"].to_numpy() == pytest.approx(seen)
    assert zero["actual_share_p50"].to_numpy() == pytest.approx([0.1, 0.1, 0.2, 0.2], abs=0.01)
    assert (zero["largest_share_p50"] > zero["actual_share_p50"]).all()
    # What helps the giants in one case hurts them in the other.
    mid = p[p["stock_share"].eq(0)].set_index("case")["end_real_eur_p50"]
    plain = mid["Unchanged (zero alpha)"]
    for down, up in (("Giants fall behind", "Giants pull ahead"),
                     ("Dollar slides for ten years", "Dollar climbs for ten years")):  # fmt: skip
        assert mid[down] < plain < mid[up]
    q = t["bond_correlation"].iloc[0]
    assert q["weekly"] == pytest.approx(0.6) and q["monthly"] == pytest.approx(0.6, abs=0.15)
    assert (t["liquidity"]["trading_unknown"] == 0).all()
    level = t["needed_return"]["level_with_p0"]
    assert level.between(-0.05, 0.1).all()


def test_the_matched_benchmark_holds_more_shares_with_more_risk(report: CrisisReport) -> None:
    q = report.tables["matched"].set_index(["window", "stock_share", "companies"])["equity_share"]
    whole = report.study.control["A"]
    assert q["primary", 0.2, 5] > q["primary", 0.2, 10] > whole
    assert q["primary", 0.2, 5] > q["primary", 0.1, 5]


def test_shocks_to_the_portfolio(report: CrisisReport) -> None:
    t = report.tables
    s = t["shocks"].set_index(["shock", "stock_share", "companies"])
    # P0: 80% in a fund of 40% euro and 60% US shares, 20% bonds.
    d = s.loc[("Dollar loses a quarter", 0.0, 0)]
    c = report.study.control
    assert d["loss_p50"] == pytest.approx(c["A"] * 0.6 * -0.25)
    # P0-RM holds more shares, so it loses more than P0 and the sleeve compares better with it.
    e = s.loc[("Shares and bonds fall together", 0.2, 5)]
    assert e["vs_p0_rm_p50"] > e["vs_p0_p50"]
    f = s.loc[("Financial crisis", 0.0, 0)]
    bond = 7 * 0.01 + 40 * 0.0001
    want = c["A"] * (0.4 * -0.5 + 0.6 * (0.5 * 1.1 - 1)) + c["B"] * bond
    assert f["loss_p50"] == pytest.approx(want)
    lost = t["companies_lost"].set_index(["companies_lost", "stock_share", "companies"])["loss"]
    assert lost[1, 0.2, 10] == pytest.approx(-0.02) and lost[3, 0.1, 5] == pytest.approx(-0.06)
    assert set(t["shock_inputs"]["source"]) == {"set in the study file", "unchanged"}


def test_the_report_is_written(report: CrisisReport, tmp_path: Path) -> None:
    class Folder:
        def file(self, name: str) -> Path:
            f = tmp_path / name
            f.parent.mkdir(parents=True, exist_ok=True)
            return f

        def write_text(self, name: str, text: str) -> None:
            self.file(name).write_text(text, encoding="utf-8")

    md = write_crises(report, Folder(), "test")  # type: ignore[arg-type]
    assert "Nothing is selected here" in md and " nan" not in md
    assert "Part 1: observed history" in md and "Part 2: hypothetical paths" in md
    assert (tmp_path / "tables/crises.csv").is_file()
