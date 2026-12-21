"""Step 5.4a universe report: candidate scores, holdings overlap and per-block spliced histories,
written as CSV files plus one Markdown summary (``rpp universe-report``).

Data are read point-in-time at the moment the report runs (reference fields such as TER exist
only from the first download, so an earlier decision time would hide them); ``as_of`` cuts the
price history. Nothing here changes data: suspect prices are listed, not removed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rpp.config.models import Workspace
from rpp.data.pit.access import as_of as pit_as_of
from rpp.data.pit.access import load_table
from rpp.universe.etf.build import (
    BlockHistory,
    UniverseData,
    block_history,
    holdings_overlap,
    score_candidates,
)
from rpp.universe.etf.registry import Block

SPIKE_MULTIPLE = 8.0  # a return this many times the usual daily move, reversed next day
SPIKE_WINDOW = 60
SPIKE_FLOOR = 0.01  # moves under 1% are never listed (money-market noise)
# Real-data gate (plan for 5.4a): the P0 fund overlaps another MSCI World fund almost fully.
P0_FUND = "EUNL GY Equity"  # iShares Core MSCI World, IE00B4L5Y983
P0_TWIN = "XDWD GY Equity"  # Xtrackers MSCI World
P0_MIN_OVERLAP = 0.95
HISTORY_START_BY = pd.Timestamp("2005-03-01")  # every block covers the 2005+ window
# Adjusted proxy vs UCITS fund over the fit window, weekly returns (review of PR 8, m1). A US
# ETF closes hours after a Xetra fund, so equity proxies show a few % of tracking error from
# timing alone; a wrong proxy, currency or scale shows as a low correlation.
MIN_PROXY_CORR = 0.80
TE_FLAG = 0.10  # listed in the notes, not a gate failure


def load_universe_data(ws: Workspace, decision_ts: datetime | None = None) -> UniverseData:
    ts = decision_ts or datetime.now(UTC)
    names = ("prices", "reference", "dividends", "holdings")
    tables = {n: pit_as_of(load_table(ws, n), n, ts) for n in names}
    return UniverseData(**tables)


def suspect_days(ret: pd.Series) -> pd.Series:
    """Days whose return looks like a bad print: far larger than the usual move and reversed
    (to within a quarter) the next day. Returns those days' returns."""
    r = ret.dropna()
    usual = r.abs().rolling(SPIKE_WINDOW, min_periods=20).median().shift(1)
    nxt = r.shift(-1)
    big = (r.abs() > SPIKE_MULTIPLE * usual) & (r.abs() >= SPIKE_FLOOR)
    reversed_ = (np.sign(nxt) == -np.sign(r)) & ((r + nxt).abs() < 0.25 * r.abs())
    return r[big & reversed_]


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
    gate: pd.DataFrame  # check, result, detail

    @property
    def passed(self) -> bool:
        return not self.errors and bool(self.gate["result"].all())

    def levels(self) -> pd.DataFrame:
        return pd.DataFrame({k: h.series["level"] for k, h in self.histories.items()})


def build_report(blocks: list[Block], data: UniverseData, as_of: pd.Timestamp) -> UniverseReport:
    scores = score_candidates(blocks, data, as_of)
    funds = [c.listing for b in blocks for c in b.ucits if c.listing]
    overlap, odate = holdings_overlap(data, funds, as_of)
    hist: dict[str, BlockHistory] = {}
    errors: dict[str, str] = {}
    for b in blocks:
        best = scores[(scores["block"] == b.id) & (scores["rank"] == 1)]
        listing = str(best["listing"].iloc[0]) if len(best) else None
        try:
            hist[b.id] = block_history(b, data, as_of, listing)
        except ValueError as e:
            errors[b.id] = str(e)
    summary = pd.DataFrame([history_summary(h) for h in hist.values()])
    gate = gate_checks(hist, overlap)
    return UniverseReport(scores, overlap, odate, hist, summary, errors, gate)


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


def _is_rate(h: BlockHistory) -> bool:
    return any("cash index" in n for n in h.notes)


def gate_checks(hist: dict[str, BlockHistory], overlap: pd.DataFrame) -> pd.DataFrame:
    """Real-data checks of the 5.4a gate (the synthetic ones are unit tests)."""
    rows: list[tuple[str, bool, str]] = []
    for k, h in hist.items():
        s = h.series
        one = bool(s["layer"].notna().all() and not s.index.duplicated().any())
        jumps = join_jumps(h)
        rows.append((f"{k}: one layer per day", one, f"{len(s)} days"))
        rows.append(
            (f"{k}: no jump at a join", not jumps, "; ".join(jumps) or f"{len(h.joins)} joins")
        )
        for layer, (corr, _) in h.fit.items():
            if layer == "index" and _is_rate(h):
                continue  # a cash index against a money-market fund: tiny moves, no signal
            name = f"{k}: {layer} tracks the fund (weekly corr >= {MIN_PROXY_CORR})"
            rows.append((name, bool(corr >= MIN_PROXY_CORR), f"{corr:.3f}"))
        rows.append((f"{k}: starts by {HISTORY_START_BY.date()}", s.index[0] <= HISTORY_START_BY,
                     str(s.index[0].date())))  # fmt: skip
    if P0_FUND in overlap.index and P0_TWIN in overlap.index:
        v = float(overlap.loc[P0_FUND, P0_TWIN])
        rows.append(
            (f"overlap {P0_FUND} ~ {P0_TWIN} >= {P0_MIN_OVERLAP}", v >= P0_MIN_OVERLAP, f"{v:.3f}")
        )
    else:
        rows.append((f"overlap {P0_FUND} ~ {P0_TWIN}", False, "no common holdings snapshot"))
    return pd.DataFrame(rows, columns=["check", "result", "detail"])


def write_report(rep: UniverseReport, out: Path, as_of: pd.Timestamp, source: str) -> Path:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    rep.scores.to_csv(out / "scores.csv", index=False)
    rep.overlap.to_csv(out / "overlap.csv")
    rep.summary.to_csv(out / "block_histories_summary.csv", index=False)
    rep.levels().to_csv(out / "block_histories_levels.csv", index_label="date")
    odate = rep.overlap_date.date() if rep.overlap_date is not None else "none"
    failed = rep.gate[~rep.gate["result"]]
    md = [
        "# ETF universe report (step 5.4a)",
        "",
        f"**Gate: {'PASS' if rep.passed else 'FAIL'}** ({len(rep.gate) - len(failed)}/"
        f"{len(rep.gate)} real-data checks pass"
        + (f"; failing: {', '.join(failed['check'])}" if len(failed) else "")
        + ")",
        "",
        f"- Source: {source}",
        f"- Prices up to {as_of.date()}; data read point-in-time at report time.",
        "- Block history: the top-ranked eligible fund, else the block's first candidate; "
        "proxies adjusted to it (see block_histories_summary.csv).",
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
