"""Step 5.4a universe report: candidate scores, holdings overlap and per-block spliced histories,
written as CSV files plus one Markdown summary (``rpp universe-report``).

Data are read point-in-time at the moment the report runs (reference fields such as TER exist
only from the first download, so an earlier decision time would hide them); ``as_of`` cuts the
price history. Nothing here changes data: suspect prices are listed, not removed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rpp.config.models import Workspace
from rpp.data.pit.access import as_of as pit_as_of
from rpp.data.pit.access import load_table
from rpp.tax.model import TaxConfig
from rpp.universe.etf.build import (
    MAX_GAP_DAYS,
    SPIKE_FLOOR,
    SPIKE_MULTIPLE,
    SPIKE_WINDOW,
    BlockHistory,
    UniverseData,
    block_history,
    holdings_overlap,
    score_candidates,
    suspect_moves,
    te_budget,
)
from rpp.universe.etf.registry import Block, Extra
from rpp.universe.etf.watch import SOLID_MONTHS, watch_table

# Real-data gate (plan for 5.4a): the P0 fund overlaps another MSCI World fund almost fully.
P0_FUND = "EUNL GY Equity"  # iShares Core MSCI World, IE00B4L5Y983
P0_TWIN = "XDWD GY Equity"  # Xtrackers MSCI World
P0_MIN_OVERLAP = 0.95
HISTORY_START_BY = pd.Timestamp("2005-03-01")  # every block covers the 2005+ window
# 2000-2004 initialises the 2005+ test (M2-05) and 2000-02 is replayed (E-06). WARN: some indices
# start later; the block then joins those runs late or not at all.
INIT_START_BY = pd.Timestamp("2000-01-31")
# Decision D5-05: three kinds of check, kept apart. FAIL rows decide the gate; WARN rows are
# listed for investigation and never delete or change data.
#  - data integrity (WARN): suspect reversals, daily and weekly, in the fund's own layers;
#  - exposure fit (FAIL): weekly tracking error of each proxy layer used, against the fund, over
#    the fit window, within its budget by proxy type (build.te_budget, decision D5-06); beta and
#    stress-window active return are WARN;
#  - return level (WARN): the drag on later 3-year windows differs from the fitted one.
# Weekly correlation under MIN_PROXY_CORR is a WARN only.
MIN_PROXY_CORR = 0.80
BETA_RANGE = (0.8, 1.2)
MAX_STRESS_ACTIVE = 0.03  # cumulative active return in one stress window
MAX_DRAG_SPREAD = 0.005  # per year, between the fitted drag and any later window's
TE_FLAG = 0.10  # listed in the notes


def load_universe_data(ws: Workspace, decision_ts: datetime | None = None) -> UniverseData:
    ts = decision_ts or datetime.now(UTC)
    names = ("prices", "reference", "dividends", "holdings")
    tables = {n: pit_as_of(load_table(ws, n), n, ts) for n in names}
    return UniverseData(**tables)


def suspect_days(ret: pd.Series) -> pd.Series:
    """Days whose return looks like a bad print (see :func:`build.suspect_moves`)."""
    return suspect_moves(ret)


def history_summary(h: BlockHistory) -> dict[str, object]:
    s = h.series
    r = s["ret"].dropna()
    years = (s.index[-1] - s.index[0]).days / 365.25
    level = s["level"]
    dd = float((level / level.cummax() - 1.0).min())
    spikes = suspect_days(r)
    return {
        "block": h.block,
        "listing": h.listing,
        "start": s.index[0].date(),
        "end": s.index[-1].date(),
        "layers": " -> ".join(dict.fromkeys(s["layer"])),
        "joins": "; ".join(f"{d.date()} {a}->{b}" for d, (a, b) in h.joins.iterrows()),
        "adj_us_etf": h.adjustments.get("us_etf", np.nan),
        "adj_index": h.adjustments.get("index", np.nan),
        "cagr": float(level.iloc[-1] ** (1 / years) - 1) if years > 0 else np.nan,
        "vol_annual": float(r.std() * np.sqrt(len(r) / years)) if years > 0 else np.nan,
        "max_drawdown": dd,
        "max_abs_daily": float(r.abs().max()) if len(r) else np.nan,
        "suspect_days": "; ".join(f"{d.date()} {v:+.2%}" for d, v in spikes.items()),
        "fit_us_etf": _fit_text(h, "us_etf"),
        "fit_index": _fit_text(h, "index"),
        "drag_windows": "; ".join(
            f"{k} {d.date()} {v:+.2%}" for k, w in h.drag_windows.items() for d, v in w
        ),
        "notes": "; ".join(
            [
                *h.notes,
                *(
                    f"{k}: tracking error {te:.1%}/y vs the fund over the fit window"
                    for k, (_, te) in h.fit.items()
                    if te > TE_FLAG
                ),
            ]
        ),
    }


def _fit_text(h: BlockHistory, layer: str) -> str:
    if layer not in h.fit:
        return ""
    c, te = h.fit[layer]
    return f"corr {c:.2f}, TE {te:.1%}"


@dataclass
class UniverseReport:
    scores: pd.DataFrame
    overlap: pd.DataFrame
    overlap_date: pd.Timestamp | None
    histories: dict[str, BlockHistory]
    summary: pd.DataFrame
    errors: dict[str, str]
    gate: (
        pd.DataFrame
    )  # check, kind (integrity/exposure/return/structure), severity, result, detail
    watch: pd.DataFrame = field(default_factory=pd.DataFrame)  # watch list and research (D5-16)

    @property
    def passed(self) -> bool:
        fails = self.gate[(self.gate["severity"] == "fail") & ~self.gate["result"]]
        return not self.errors and fails.empty

    def levels(self) -> pd.DataFrame:
        return pd.DataFrame({k: h.series["level"] for k, h in self.histories.items()})


def build_report(
    blocks: list[Block],
    data: UniverseData,
    as_of: pd.Timestamp,
    tax: TaxConfig | None = None,
    extras: list[Extra] | None = None,
) -> UniverseReport:
    scores = score_candidates(blocks, data, as_of, tax=tax)
    funds = [c.listing for b in blocks for c in b.ucits if c.listing]
    overlap, odate = holdings_overlap(data, funds, as_of)
    hist: dict[str, BlockHistory] = {}
    errors: dict[str, str] = {}
    for b in blocks:
        best = scores[(scores["block"] == b.id) & (scores["rank"] == 1)]
        listing = str(best["listing"].iloc[0]) if len(best) else None
        if b.implementation:  # PK's choice outranks the score (e.g. DBXN, decision D5-05)
            listing = b.implementation
        try:
            hist[b.id] = block_history(b, data, as_of, listing)
        except ValueError as e:
            errors[b.id] = str(e)
    summary = pd.DataFrame([history_summary(h) for h in hist.values()])
    gate = gate_checks(hist, overlap, {b.id: b.group for b in blocks},
                       {b.id: b.index_te_budget for b in blocks if b.index_te_budget},
                       {b.id for b in blocks if b.async_index})  # fmt: skip
    watch = watch_table(extras or [], data, {k: h.series["level"] for k, h in hist.items()}, as_of)
    return UniverseReport(scores, overlap, odate, hist, summary, errors, gate, watch)


def join_jumps(h: BlockHistory) -> list[str]:
    """Joins whose return is an outlier against the 60 returns before it (a level jump)."""
    r = h.series["ret"]
    out = []
    for day in h.joins.index:
        pos = r.index.get_loc(day)
        before = r.iloc[max(0, pos - SPIKE_WINDOW) : pos].dropna()
        usual = float(before.abs().median()) if len(before) else np.nan
        v = float(r.iloc[pos])
        if abs(v) >= SPIKE_FLOOR and not abs(v) <= SPIKE_MULTIPLE * usual:
            out.append(f"{day.date()} {v:+.2%}")
    return out


def price_days(h: BlockHistory) -> pd.DatetimeIndex:
    """Days with a new price. Bloomberg repeats a month-end level on every day of the month for
    some early index history (MSDEE15N in 2000), which is not a daily price."""
    s = h.series
    return pd.DatetimeIndex(s.index[~((s["layer"] == "index") & s.index.isin(h.repeated))])


def _is_rate(h: BlockHistory) -> bool:
    return any("cash index" in n for n in h.notes)


def gate_checks(
    hist: dict[str, BlockHistory],
    overlap: pd.DataFrame,
    groups: dict[str, str] | None = None,
    index_budgets: dict[str, float] | None = None,
    async_index: set[str] | None = None,
) -> pd.DataFrame:
    """Real-data checks of the 5.4a gate (the synthetic ones are unit tests)."""
    rows: list[tuple[str, str, str, bool, str]] = []

    def add(check: str, kind: str, severity: str, ok: bool, detail: str) -> None:
        rows.append((check, kind, severity, bool(ok), detail))

    for k, h in hist.items():
        s = h.series
        used = set(s["layer"])
        group = (groups or {}).get(k)
        asynchronous = k in (async_index or set())

        def budget_for(layer: str, group: str | None = group, later: bool = asynchronous) -> float:
            return te_budget(group, layer, later) if group else np.inf

        one = bool(s["layer"].notna().all() and not s.index.duplicated().any())
        jumps = join_jumps(h)
        add(f"{k}: one layer per day", "structure", "fail", one, f"{len(s)} days")
        add(f"{k}: no jump at a join", "structure", "fail", not jumps,
            "; ".join(jumps) or f"{len(h.joins)} joins")  # fmt: skip
        add(f"{k}: starts by {HISTORY_START_BY.date()}", "structure", "fail",
            s.index[0] <= HISTORY_START_BY, str(s.index[0].date()))  # fmt: skip
        gaps = price_days(h).to_series().diff().dt.days
        sparse = gaps[gaps > MAX_GAP_DAYS]
        add(f"{k}: daily from {INIT_START_BY.date()}", "structure", "warn",
            s.index[0] <= INIT_START_BY and sparse.empty,
            f"starts {s.index[0].date()}"
            + (f"; no new price for over {MAX_GAP_DAYS} days until {sparse.index[-1].date()}"
               if len(sparse) else ""))  # fmt: skip
        # Data integrity: active-return reversals in the fund's own layers (build.qualify_from).
        add(f"{k}: fund prices without suspect reversals", "integrity", "warn", h.flags.empty,
            "; ".join(f"{d.date()} {v:+.2%}" for d, v in h.flags.items()) or "none")  # fmt: skip
        for layer, (corr, te) in h.fit.items():
            if layer == "index" and _is_rate(h):
                continue  # a cash index against a money-market fund: tiny moves, no signal
            if layer not in used:
                continue  # fitted but never used in the history
            if np.isnan(te):  # under 26 shared weeks: nothing to measure, say so
                add(f"{k}: {layer} TE vs fund measurable", "exposure", "warn", False,
                    "under 26 shared weeks")  # fmt: skip
            else:
                own = (index_budgets or {}).get(k) if layer == "index" else None
                budget = own or budget_for(layer)
                add(f"{k}: {layer} TE vs fund <= {budget:.1%}/y", "exposure", "fail", te <= budget,
                    f"{te:.2%}, {budget - te:+.2%} to budget"
                    + (" (budget set for this block)" if own else "")
                    + (" (index priced hours apart)" if asynchronous and layer == "index" else "")
                    )  # fmt: skip
            add(f"{k}: {layer} weekly corr >= {MIN_PROXY_CORR}", "exposure", "warn",
                corr >= MIN_PROXY_CORR, f"{corr:.3f}")  # fmt: skip
            ex = h.exposure.get(layer, {})
            if "beta" in ex:
                lo, hi = BETA_RANGE
                add(f"{k}: {layer} beta in [{lo}, {hi}]", "exposure", "warn",
                    lo <= ex["beta"] <= hi, f"{ex['beta']:.3f}")  # fmt: skip
            for name, v in ex.items():
                if name.startswith("stress"):
                    add(f"{k}: {layer} {name} active return within {MAX_STRESS_ACTIVE:.0%}",
                        "exposure", "warn", abs(v) <= MAX_STRESS_ACTIVE, f"{v:+.2%}")  # fmt: skip
            w = h.drag_windows.get(layer, [])
            if len(w) > 1:
                spread = max(abs(v - w[0][1]) for _, v in w[1:] if not np.isnan(v)) if any(
                    not np.isnan(v) for _, v in w[1:]) else 0.0  # fmt: skip
                add(f"{k}: {layer} drag stable within {MAX_DRAG_SPREAD:.1%}/y", "return", "warn",
                    spread <= MAX_DRAG_SPREAD,
                    "; ".join(f"{d.date()} {v:+.2%}" for d, v in w))  # fmt: skip
        if h.basis is not None:
            budget = budget_for("index")
            add(f"{k}: fund benchmark vs block index TE <= {budget:.1%}/y", "exposure", "warn",
                h.basis[1] <= budget, f"corr {h.basis[0]:.3f}, TE {h.basis[1]:.2%}")  # fmt: skip
    if P0_FUND in overlap.index and P0_TWIN in overlap.index:
        v = float(overlap.loc[P0_FUND, P0_TWIN])
        add(f"overlap {P0_FUND} ~ {P0_TWIN} >= {P0_MIN_OVERLAP}", "structure", "fail",
            v >= P0_MIN_OVERLAP, f"{v:.3f}")  # fmt: skip
    else:
        add(f"overlap {P0_FUND} ~ {P0_TWIN}", "structure", "fail", False,
            "no common holdings snapshot")  # fmt: skip
    return pd.DataFrame(rows, columns=["check", "kind", "severity", "result", "detail"])


def write_report(rep: UniverseReport, out: Path, as_of: pd.Timestamp, source: str) -> Path:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    rep.scores.to_csv(out / "scores.csv", index=False)
    rep.overlap.to_csv(out / "overlap.csv")
    rep.summary.to_csv(out / "block_histories_summary.csv", index=False)
    rep.levels().to_csv(out / "block_histories_levels.csv", index_label="date")
    odate = rep.overlap_date.date() if rep.overlap_date is not None else "none"
    g = rep.gate
    fails = g[(g["severity"] == "fail") & ~g["result"]]
    warns = g[(g["severity"] == "warn") & ~g["result"]]
    n_fail = int((g["severity"] == "fail").sum())
    md = [
        "# ETF universe report (step 5.4a)",
        "",
        f"**Gate: {'PASS' if rep.passed else 'FAIL'}** ({n_fail - len(fails)}/{n_fail} "
        f"pass/fail checks pass; {len(warns)} warnings to investigate)",
        "",
        f"- Source: {source}",
        f"- Prices up to {as_of.date()}; data read point-in-time at report time.",
        "- Block history: the block's chosen implementation fund where the block file names one "
        "(PK decisions), else the top-ranked eligible fund, else the first candidate; proxies "
        "adjusted to it (see block_histories_summary.csv).",
        "",
        "## Candidates",
        "",
        _table(rep.scores, SCORE_COLS),
        "",
        f"## Holdings overlap ({odate})",
        "",
        "Pairs above 0.5 by weight:",
        "",
        _pairs(rep.overlap),
        "",
        "## Block histories (EUR total return)",
        "",
        _table(rep.summary, SUMMARY_COLS),
    ]
    if len(rep.watch):
        rep.watch.to_csv(out / "watch_list.csv", index=False)
        md += ["", "## Watch list and research (not scored, not usable in a portfolio)", ""]
        md += [f"Correlations on fewer than {SOLID_MONTHS} months are only indicative.", ""]
        md += [_table(rep.watch, list(rep.watch.columns))]
    for title, rows in (
        ("Failed checks", fails),
        ("Warnings (investigate; data unchanged)", warns),
    ):
        if len(rows):
            md += ["", f"## {title}", ""]
            md += [f"- {r.check}: {r.detail}" for r in rows.itertuples()]
    if rep.errors:
        md += ["", "## Blocks without history", ""]
        md += [f"- {k}: {v}" for k, v in rep.errors.items()]
    notes = rep.summary[rep.summary["notes"] != ""] if len(rep.summary) else rep.summary
    if len(notes):
        md += ["", "## Notes", ""]
        md += [f"- {r.block}: {r.notes}" for r in notes.itertuples()]
    rep.gate.to_csv(out / "gate_checks.csv", index=False)
    path = out / "universe_report.md"
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return path


SCORE_COLS = ["block", "listing", "eligible", "rank", "score", "ter", "aum_eur",
              "tracking_difference_3y", "spread_bps", "fail_reasons"]  # fmt: skip
SUMMARY_COLS = ["block", "listing", "start", "joins", "adj_us_etf", "adj_index", "fit_us_etf",
                "fit_index", "cagr", "vol_annual", "max_drawdown", "suspect_days"]  # fmt: skip


def _fmt(v: object) -> str:
    if isinstance(v, float):
        return "" if np.isnan(v) else (f"{v:.4g}" if abs(v) >= 1 else f"{v:.4f}")
    return str(v).replace("|", "/")


def _table(df: pd.DataFrame, cols: list[str]) -> str:
    if df.empty:
        return "(none)"
    cols = [c for c in cols if c in df.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in df[cols].itertuples(index=False)]
    return "\n".join(rows)


def _pairs(m: pd.DataFrame) -> str:
    if m.empty:
        return "(no snapshot with two funds)"
    out = []
    names = list(m.index)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            v = float(m.loc[a, b])
            if v > 0.5:
                out.append(f"- {a} ~ {b}: {v:.2f}")
    return "\n".join(out) or "(none)"
