"""Step 5.9: crises and shocks, on made-up companies and hand-worked cases."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_backtest import _inputs
from test_sleeves import RULES, _companies
from test_sleeves import _study as _step_5_8

from rpp.backtest.report import Inputs
from rpp.backtest.sleeves import Paths
from rpp.research.crises import (
    Crisis,
    CrisisReport,
    CrisisStudy,
    _crisis_rows,
    _etf_only,
    _join,
    _liquidity,
    _mix,
    _needed,
    _risk_shares,
    _subperiods,
    _Window,
    absolute,
    load_crises,
    longest_below_peak,
    matched_share,
    matched_shares,
    names_in_funds,
    own_variance,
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


# ---- the figures in the tables, each worked out a second time -------------------------------
CASE = (0.2, 5)


@pytest.fixture(scope="module")
def window(market: Market) -> _Window:
    return _Window(_study(), market, 1, _x().capital_eur)


def _world(m: Market) -> World:
    return World(m.panel.ret, m.etf, m.real)


def _row(t: pd.DataFrame, pair: tuple[float, int] = CASE, **where: Any) -> pd.Series:
    where |= {"stock_share": pair[0], "companies": pair[1]}
    got = t[np.logical_and.reduce([t[k] == v for k, v in where.items()])]
    assert len(got) == 1
    return got.iloc[0]


def _made_up(wealth: np.ndarray, spans: dict[str, tuple[int, int]], **study: Any) -> Any:
    """A window that starts at week 10 and a path in it, for tables with answers known by hand."""
    weeks = pd.date_range("2020-01-03", periods=10 + len(wealth), freq="W-FRI")
    size = wealth.shape[1]
    m = SimpleNamespace(blocks=["A"], panel=SimpleNamespace(weeks=weeks))
    win = SimpleNamespace(study=SimpleNamespace(**study), start=10, spans=spans, m=m)
    zero = np.zeros(size)
    path = Paths(weeks[10:], wealth, wealth[1:] * 0, zero, zero, zero, zero, zero, zero,
                 np.zeros((len(spans), size, 4)))  # fmt: skip
    return win, path


def test_the_matched_benchmark_knows_nothing_after_the_start(market: Market) -> None:
    s, x, m, number = _study(), _x(), market, 8
    week = int(m.panel.list_week[number])
    day = m.panel.weeks[week]
    want = matched_shares(s, x, m, number)

    def changed(after: bool) -> dict[tuple[float, int], dict[str, float]]:
        """The share fund swings half as much and the companies three times as much, after the
        start or before it."""
        h = {}
        for b, old in x.histories.items():
            r = old.series["level"].pct_change().fillna(0.0)
            on = r.index > day if after else r.index <= day
            f = 0.5 if b == "A" else 1.0
            level = 100 * (1 + r * np.where(on, f, 1.0)).cumprod()
            h[b] = replace(old, series=old.series.assign(level=level))
        ret = m.panel.ret.copy()
        on = np.arange(len(ret)) > week if after else np.arange(len(ret)) <= week
        ret[on] *= 3
        return matched_shares(s, replace(x, histories=h),
                              replace(m, panel=replace(m.panel, ret=ret)), number)  # fmt: skip

    later, earlier = changed(after=True), changed(after=False)
    for case, got in want.items():
        assert later[case] == pytest.approx(got)
        assert earlier[case]["own_risk_of_a_company"] > 2 * got["own_risk_of_a_company"]
        assert abs(earlier[case]["equity_share"] - got["equity_share"]) > 0.01


def test_own_risk_is_measured_up_to_the_start(market: Market) -> None:
    m, number, weeks = market, 8, 60
    stop = int(m.panel.list_week[number])
    own = []
    for i in np.flatnonzero(m.panel.ok[number]):
        r = [m.panel.ret[t, i] - m.index[t] for t in range(stop - weeks + 1, stop + 1)
             if m.panel.live[t, i]]  # fmt: skip
        own.append(np.var(r, ddof=1))
    assert own_variance(m, number, weeks) == pytest.approx(np.mean(own) * 52, rel=5e-3)


def test_recovery_is_real_and_counted_from_the_start_of_the_crisis() -> None:
    # Prices double at once. The first portfolio is back at 100 after 3 weeks, but its real value
    # only after 5; the second never comes back; the third in the week of the low itself.
    v = np.array([[100.0, 100, 100], [60, 60, 60], [50, 50, 200], [100, 60, 200],
                  [150, 70, 200], [200, 80, 200], [210, 90, 200]])  # fmt: skip
    prices = np.array([1.0, 2, 2, 2, 2, 2, 2])
    win, path = _made_up(v, {"c": (10, 12)})
    for column, weeks in ((0, 5.0), (1, np.inf), (2, 2.0)):
        one = replace(path, wealth=v[:, [column]], gains=path.gains[:, [column]])
        got = _crisis_rows(win, one, one, prices, {})[0]
        assert got["years_to_real_recovery_p50"] == pytest.approx(weeks / YEAR)
        assert got["loss_p50"] == pytest.approx(v[2, column] / 100 - 1) and got["vs_p0_p50"] == 0


def test_growth_in_a_period_is_a_year() -> None:
    # Two years in which the portfolio doubles and P0 stands still; before it both fall.
    n = round(2 * YEAR)
    v = np.r_[200.0, 100 * 2 ** (np.arange(n + 1) / n)][:, None]
    first = date(2020, 1, 3)
    periods = [Crisis("p", first + timedelta(weeks=11), None),
               Crisis("too early", first + timedelta(weeks=5), None)]  # fmt: skip
    win, path = _made_up(v, {}, subperiods=periods)
    rows = _subperiods(win, path, np.r_[200.0, np.full(n + 1, 100.0)], np.ones(n + 2), {})
    assert [r["period"] for r in rows] == ["p"] and rows[0]["p0_growth"] == 0
    assert rows[0]["growth_vs_p0_p50"] == pytest.approx(2 ** (YEAR / n) - 1)
    assert rows[0]["behind_p0"] == 0


def test_the_needed_return_is_read_from_the_right_line() -> None:
    t = pd.DataFrame({"stock_share": 0.2, "companies": 10, "extra_return": [0.0, 0.01, 0.02],
                      "ahead_eur_p50": [-10_000.0, 10_000, 30_000],
                      "ahead_eur_p10": [-30_000.0, -10_000, 30_000]})  # fmt: skip
    study: Any = SimpleNamespace(hurdle_eur=20_000.0)
    got = _needed(study, {"extra_return": t}, []).iloc[0]
    assert got["level_with_p0"] == pytest.approx(0.005)
    assert got["ahead_by_hurdle"] == pytest.approx(0.015)
    assert got["nine_in_ten_level"] == pytest.approx(0.0125)
    study.hurdle_eur = 40_000.0
    assert np.isnan(_needed(study, {"extra_return": t}, []).iloc[0]["ahead_by_hurdle"])


def test_the_part_of_the_worst_weeks_by_hand(window: _Window) -> None:
    share, n = CASE
    p = window.run(share, n, _world(window.m), None, 4)
    got = _risk_shares(window.study.at(share), window.m, p)["share_of_shortfall"]
    for k in range(4):
        r = pd.Series(p.wealth[:, k]).pct_change().iloc[1:].to_numpy()
        worst = np.argsort(r)[: int(np.ceil(0.05 * len(r)))]
        want = share * p.sleeve_ret[worst, k].sum() / r[worst].sum()
        assert got[k] == pytest.approx(want)


def test_the_giants_are_those_of_the_current_list(market: Market) -> None:
    m = market
    # From the second list on the order of size is turned round.
    size = m.panel.size.copy()
    size[1:] = np.nanmax(size) + np.nanmin(size) - size[1:]
    m = replace(m, panel=replace(m.panel, size=size))
    w, c, s = _change(m, PathCase("giants", giants=2, lag=-0.1))
    second = int(m.panel.list_week[1])
    for q, weeks in ((0, slice(s + 1, second + 1)), (1, slice(second + 1, second + 5))):
        now = np.where(m.panel.ok[q], np.nan_to_num(size[q]), 0.0)
        top = np.argsort(-now)[:2]
        changed = (c.ret[weeks] != w.ret[weeks]).any(0)
        assert set(np.flatnonzero(changed)) == set(top)
        lost = 1 - (1 + c.etf[weeks, 0]) / (1 + w.etf[weeks, 0])
        assert lost == pytest.approx((1 - 0.9 ** (1 / YEAR)) * now[top].sum() / now.sum())


def test_the_dollar_part_of_the_emerging_fund_moves(market: Market) -> None:
    m = market
    w = _world(m)
    start, none = int(m.panel.list_week[0]), np.zeros(len(m.panel.weeks))
    case = PathCase("dollar", dollar=-0.1, emerging_part=0.5)
    c = change(case, w, m, start, "A", none, {}, "B")
    weekly = 0.9 ** (1 / YEAR) - 1
    b = m.blocks.index("B")
    assert (1 + c.etf[start + 1 :, b]) / (1 + w.etf[start + 1 :, b]) == pytest.approx(
        1 + 0.5 * weekly
    )
    assert np.array_equal(c.etf[:, m.blocks.index("A")], w.etf[:, m.blocks.index("A")], True)


def _middle(win: _Window, p: Paths) -> float:
    return float(np.median(p.wealth[-1]) / (win.m.real[-1] / win.m.real[win.start]))


def test_the_paths_are_run_as_the_study_says(report: CrisisReport, window: _Window) -> None:
    win, m, t = window, window.m, report.tables
    base, study = _world(m), report.study
    raw = win.run(*CASE, base, None)
    shift = np.zeros(len(m.panel.weeks))
    shift[win.start + 1 :] = win.zero(raw)
    zero = replace(base, ret=base.ret + shift[:, None])

    def path(case: PathCase, of: World) -> World:
        half = np.full(len(m.panel.weeks), 0.5)
        return change(case, of, m, win.start, "A", half, win.spans, None)

    # "As happened" changes the history itself, not its zero-alpha reading.
    deeper = next(c for c in study.paths if c.as_happened)
    row = _row(t["paths"], case=deeper.id)
    seen = _middle(win, win.run(*CASE, path(deeper, base), None))
    assert row["end_real_eur_p50"] == pytest.approx(seen)
    assert _middle(win, win.run(*CASE, path(deeper, zero), None)) != pytest.approx(seen, rel=1e-3)

    # Every random path has its own dice and its own part of the portfolios.
    own = next(c for c in study.paths if c.shared_own_risk is not None)
    part = study.path_sleeves // own.draws
    runs = [win.run(*CASE, path(replace(own, seed=own.seed + k), zero), None,
                    slice(part * k, part * (k + 1))) for k in range(own.draws)]  # fmt: skip
    row = _row(t["paths"], case=own.id)
    assert own.draws > 1 and row["end_real_eur_p50"] == pytest.approx(_middle(win, _join(runs)))

    # Extra return is earned by companies that are alive, not by cash after their end.
    step = 1.1 ** (1 / YEAR) - 1
    more = replace(zero, ret=zero.ret + step * m.panel.live)
    row = _row(t["extra_return"], extra_return=0.1)
    seen = _middle(win, win.run(*CASE, more, None))
    assert row["end_real_eur_p50"] == pytest.approx(seen)
    assert _middle(win, win.run(*CASE, replace(zero, ret=zero.ret + step), None)) != seen

    # Weights by size, brought to zero alpha with those weights.
    by_size = win.run(*CASE, base, None, None, True)
    p = win.run(*CASE, base, win.zero(by_size), None, True)
    row = _row(t["robustness"], case="weights by size")
    assert row["end_real_eur_p50"] == pytest.approx(_middle(win, p))
    assert row["end_real_eur_p50"] != _row(t["robustness"], case="double costs")["end_real_eur_p50"]


def test_the_real_loss_in_a_shock_counts_inflation(report: CrisisReport) -> None:
    t = report.tables["shocks"]
    shock = next(s for s in report.study.shocks if s.inflation > 0)
    for case in ((0.0, 0), CASE):
        row = _row(t, case, shock=shock.id)
        for q in ("p10", "p50", "p90"):
            want = (1 + row[f"loss_{q}"]) / (1 + shock.inflation) - 1
            assert row[f"loss_real_{q}"] == pytest.approx(want)


def test_the_early_crisis_is_rebalanced_each_quarter(market: Market) -> None:
    x = _x()
    prices = x.data.prices
    hicp = prices[prices["id"].eq("CPALEMU Index")].iloc[[0]]
    hicp = hicp.assign(value_date=pd.Timestamp("2017-06-30"), value=105.0)
    x = replace(x, data=replace(x.data, prices=pd.concat([prices, hicp], ignore_index=True)))
    got = _etf_only(_study(), x, market).iloc[0]
    level = pd.DataFrame({b: x.histories[b].series["level"] for b in "AB"})
    ends = pd.to_datetime(["2016-12-31", "2017-03-31", "2017-06-30", "2017-09-30", "2017-12-31"])
    at = level.reindex(level.index.union(ends)).ffill().loc[ends]
    # Each quarter starts at the target weights again.
    quarters = (at / at.shift()).iloc[1:] @ pd.Series(_study().control)
    assert got["loss"] == pytest.approx(quarters.prod() - 1)
    kept = (at.iloc[-1] / at.iloc[0]) @ pd.Series(_study().control)
    assert abs(kept - quarters.prod()) > 1e-5
    assert got["loss_real"] == pytest.approx(quarters.prod() / 1.05 - 1)


def test_the_liquidity_table_by_hand(report: CrisisReport, window: _Window) -> None:
    win, m, p = window, window.m, window.m.panel
    share, n = CASE
    row = _row(report.tables["liquidity"], crisis="Bad year")
    # The last list before the low of 30 November 2022, not the one after it.
    assert row["list"] == date(2022, 9, 30)
    low = int(p.weeks.searchsorted(pd.Timestamp("2022-11-30"), side="right")) - 1
    q = max(k for k, week in enumerate(p.list_week) if week <= low)
    wealth = win.etfs(win.study.control, _world(m)).wealth[low - win.start, 0]
    assert row["position_eur"] == pytest.approx(share * wealth / n)
    held = win.picks[q - win.first][:, :n]
    day = share * wealth / n / p.traded[q][held].min()
    assert row["largest_part_of_a_day"] == pytest.approx(day)
    # Spreads ten times as wide cost nine more half spreads.
    more = row["cost_in_a_crisis"] - row["cost_of_selling_all"]
    assert more == pytest.approx(9 * m.costs.half_spread)
    # The need of EUR 20,000 has risen with prices since the start.
    rise = m.real[low] / m.real[win.start]
    assert rise > 1.02
    years = win.study.control["B"] * wealth / (20_000 * rise)
    assert row["years_of_need_in_bonds"] == pytest.approx(years)


def test_every_total_loss_counts(market: Market) -> None:
    win = _Window(_study(), market, 1, _x().capital_eur)
    p = market.panel
    # Two companies of the first list go to zero in the same quarter; one portfolio holds both,
    # one holds one of them, nobody else holds any that ends.
    safe = [int(i) for i in np.flatnonzero(p.keep.all(0) & p.live[win.start + 1 :].all(0))]
    a, b, *rest = safe
    picks = np.empty_like(win.picks)
    picks[:] = rest[: picks.shape[2]]
    picks[:, 0, :2] = a, b
    picks[:, 1, 0] = a
    win.picks = picks
    ret = p.ret.copy()
    ret[p.list_week[3] + 2, [a, b]] = -1.0
    m = replace(market, panel=replace(p, ret=ret))
    _, work = _liquidity(win.study, m, [win], _world(m), _companies())
    size = picks.shape[1]
    assert work["total_losses_per_portfolio"].to_numpy() == pytest.approx(3 / size)
    assert work["portfolios_with_a_total_loss"].to_numpy() == pytest.approx(2 / size)
