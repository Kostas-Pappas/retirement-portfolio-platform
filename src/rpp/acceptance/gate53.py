"""Step 5.3 hard gate: the architecture §11 acceptance test, end to end.

``rpp gate53 <empty folder>`` runs, on the target PC with the locked dependencies:

1. Build the fixture test bundle through the real downloader and ingest it.
2. Run P0 and the fixed 80/20 portfolio through the daily ledger, as one published run.
3. Reconcile both against the independent spreadsheet, event by event (§3.1 tolerances).
4. Point-in-time: ingest a second bundle with a late dividend (declared after its ex and pay
   dates) and re-run. Every day before the record became known must be identical.
5. Interrupted run: a child process is killed before publication; readers must not see the
   run and the next start must clean it up.
6. Restore: snapshot the workspace, restore it into another folder, verify the hashes and
   retrieve the completed ledger report byte for byte.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from rpp.acceptance.fixture53 import Fixture
from rpp.acceptance.gate53_check import checks_frame, checks_markdown, reconcile
from rpp.backtest.ledger import Ledger, LedgerResult, MarketData
from rpp.config.models import Workspace
from rpp.data.ingest.pipeline import ingest_bundle
from rpp.data.pit import load_table
from rpp.storage.snapshot import create_snapshot, restore_snapshot
from rpp.storage.workspace import init_workspace, open_reader, open_writer

LEDGER_KIND = "ledger"
CRASH_ENV = "RPP_GATE53_CRASH_BEFORE_PUBLISH"


@dataclass
class Step:
    name: str
    ok: bool
    detail: str


@dataclass
class GateResult:
    steps: list[Step] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.steps) == 6 and all(s.ok for s in self.steps)

    def markdown(self) -> str:
        lines = [
            "# Step 5.3 gate (architecture §11)",
            "",
            f"**Verdict:** {'PASS' if self.passed else 'FAIL'}",
            "",
            "| # | Step | Result | Detail |",
            "|---|---|---|---|",
        ]
        for i, s in enumerate(self.steps, 1):
            lines.append(f"| {i} | {s.name} | {'pass' if s.ok else '**FAIL**'} | {s.detail} |")
        return "\n".join(lines) + "\n"


def market(ws: Workspace) -> MarketData:
    return MarketData(
        load_table(ws, "prices"), load_table(ws, "dividends"), load_table(ws, "splits")
    )


def run_ledgers(fx: Fixture, ws: Workspace) -> dict[str, LedgerResult]:
    md = market(ws)
    return {
        p: Ledger(fx.held_instruments(p), fx.costs(), md).run(fx.orders(p), fx.start, fx.end)
        for p in fx.portfolios()
    }


def publish_ledger_run(fx: Fixture, ws: Workspace, *, crash: bool = False) -> tuple[Path, str]:
    """Run both portfolios, reconcile, and publish one ``ledger`` run. Returns (dir, verdict)."""
    results = run_ledgers(fx, ws)
    checks = [c for p, r in results.items() for c in reconcile(fx, p, r, sheet_path(fx))]
    failed = sum(not c.ok for c in checks)
    report = (
        "# Ledger reconciliation vs the independent spreadsheet\n\n"
        f"Fixture: {fx.root.name}; spreadsheet sha256 "
        f"`{hashlib.sha256(sheet_path(fx).read_bytes()).hexdigest()}`\n\n" + checks_markdown(checks)
    )
    store, _, _ = open_writer(ws)
    with store, store.begin(LEDGER_KIND) as run:
        for p, r in results.items():
            for name, df in r.tables().items():
                df.to_parquet(run.file(f"{p}/{name}.parquet"), index=False)
        checks_frame(checks).to_csv(run.file("reconciliation.csv"), index=False)
        run.write_text("reconciliation.md", report)
        if crash:  # acceptance step 5: die hard, with files staged but nothing published
            os._exit(17)
        run_dir = run.publish(
            {"portfolios": list(results), "checks": len(checks), "failed": failed}
        )
    return run_dir, "pass" if failed == 0 and checks else "fail"


def sheet_path(fx: Fixture) -> Path:
    return fx.root / "ledger_fixture.xlsx"


def _step1(fx: Fixture, work: Path, ws: Workspace) -> Step:
    res = ingest_bundle(ws, fx.build_bundle(work / "bundles"))
    issues = ", ".join(f"{k} {v}" for k, v in res.counts.items())
    return Step("Import test bundle", res.accepted, f"{res.bundle_id} ({issues})")


def _step4(fx: Fixture, work: Path, ws: Workspace, before: LedgerResult) -> Step:
    late = fx.raw["late_dividends"][0]
    res = ingest_bundle(ws, fx.build_bundle(work / "bundles-late", late=True))
    if not res.accepted:
        return Step("Point-in-time late record", False, f"late bundle rejected: {res.counts}")
    after = run_ledgers(fx, ws)["P8020"]
    known = date.fromisoformat(str(late["declared_date"]))
    # Ingest rule: a dividend is known from its declaration date + 1 day (00:00 UTC); day d is
    # processed with what is known at d + 1 day, so it is first booked on the declaration date.
    first_day = min(d for d in after.daily["date"] if d >= known)
    pre_a = before.daily[before.daily["date"] < first_day].reset_index(drop=True)
    pre_b = after.daily[after.daily["date"] < first_day].reset_index(drop=True)
    same = pre_a.equals(pre_b)
    j = after.journal
    booked = j[
        (j["kind"] == "dividend_entitlement")
        & (j["ex_date"] == date.fromisoformat(str(late["ex_date"])))
    ]
    on_time = len(booked) == 1 and booked["date"].iloc[0] == first_day
    nav_moved = not after.daily.equals(before.daily)
    ok = same and on_time and nav_moved
    return Step(
        "Point-in-time late record",
        ok,
        f"late dividend ex {late['ex_date']} declared {late['declared_date']}: "
        f"{len(pre_a)} earlier days identical: {same}; booked on "
        f"{', '.join(str(d) for d in booked['date'])} (expected {first_day})",
    )


def _step5(ws: Workspace) -> Step:
    with open_reader(ws) as r:
        before = {x.run_id for x in r.completed_runs()}
    env = {**os.environ, CRASH_ENV: "1"}
    proc = subprocess.run(
        [sys.executable, "-m", "rpp.acceptance.gate53", "--crash-child", str(ws.root)],
        env=env,
        capture_output=True,
        text=True,
    )
    staged = [p.name for p in ws.staging_dir.iterdir()] if ws.staging_dir.is_dir() else []
    with open_reader(ws) as r:
        visible = {x.run_id for x in r.completed_runs()} - before
    store, _, report = open_writer(ws)  # the "next start": recovery runs here
    store.close()
    left = [p.name for p in ws.staging_dir.iterdir()]
    ok = proc.returncode == 17 and bool(staged) and not visible and bool(report.failed) and not left
    return Step(
        "Interrupted run",
        ok,
        f"child exit {proc.returncode}; staged before recovery {len(staged)}; visible to readers "
        f"{len(visible)}; recovery marked failed {report.failed}; staging left {len(left)}",
    )


def _step6(ws: Workspace, work: Path, run_dir: Path) -> Step:
    store, engine, _ = open_writer(ws)
    with store:
        archive = create_snapshot(ws, engine)
    target = work / "restored"
    ws2 = restore_snapshot(archive, target)
    with open_reader(ws2) as r:
        path = r.open_completed(run_dir.name)  # verifies every artifact hash
    a = (run_dir / "reconciliation.md").read_bytes()
    b = (path / "reconciliation.md").read_bytes()
    ok = a == b
    return Step(
        "Snapshot restore",
        ok,
        f"snapshot {archive.name} restored to {target.name}; report sha256 "
        f"{hashlib.sha256(b).hexdigest()[:16]} {'matches' if ok else 'DIFFERS'}",
    )


def run_gate(work: Path, fx: Fixture | None = None) -> GateResult:
    fx = fx or Fixture.load()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError(f"{work} must be an empty folder")
    ws = init_workspace(work / "ws")
    out = GateResult()
    out.steps.append(_step1(fx, work, ws))
    if not out.steps[0].ok:
        return out
    before = run_ledgers(fx, ws)
    days = {p: len(r.daily) for p, r in before.items()}
    out.steps.append(
        Step(
            "P0 and 80/20 through the daily ledger",
            set(days) == {"P0", "P8020"} and len(set(days.values())) == 1,
            f"days per portfolio {days}",
        )
    )
    run_dir, verdict = publish_ledger_run(fx, ws)
    rec = pd.read_csv(run_dir / "reconciliation.csv")
    out.steps.append(
        Step(
            "Reconcile with the spreadsheet",
            verdict == "pass",
            f"{len(rec)} checks, {int((~rec['ok']).sum())} outside tolerance "
            f"(largest gap: money {rec[rec['tolerance'] > 1e-6]['diff'].abs().max():.1e}, "
            f"units {rec[rec['tolerance'] <= 1e-6]['diff'].abs().max():.1e})",
        )
    )
    out.steps.append(_step4(fx, work, ws, before["P8020"]))
    out.steps.append(_step5(ws))
    out.steps.append(_step6(ws, work, run_dir))
    (work / "gate53_report.md").write_text(out.markdown(), encoding="utf-8")
    (work / "gate53_report.json").write_text(
        json.dumps({"passed": out.passed, "steps": [s.__dict__ for s in out.steps]}, indent=2),
        encoding="utf-8",
    )
    return out


def _crash_child(root: Path) -> int:
    """Child process for step 5: stage a ledger run and die before publishing it."""
    if os.environ.get(CRASH_ENV) != "1":
        return 2
    publish_ledger_run(Fixture.load(), Workspace(root=root), crash=True)
    return 3  # not reached


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 2 and args[0] == "--crash-child":
        return _crash_child(Path(args[1]))
    raise SystemExit("use: rpp gate53 <empty folder>")


if __name__ == "__main__":
    sys.exit(main())
