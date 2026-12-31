"""Command-line entry point: ``rpp init|recover|runs|snapshot|restore|ingest|bundles|gate53|
universe-report|backtest|study``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rpp.config.models import Workspace
from rpp.storage.snapshot import create_snapshot, restore_snapshot
from rpp.storage.workspace import init_workspace, open_reader, open_writer

if TYPE_CHECKING:
    from rpp.backtest.report import Inputs
    from rpp.storage.runs import StagedRun

# The repository folder when rpp runs from a checkout (``uv sync`` installs it editable).
REPO_ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rpp")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init", help="create a workspace")
    p.add_argument("root", type=Path)
    p = sub.add_parser("recover", help="resolve interrupted runs")
    p.add_argument("root", type=Path)
    p = sub.add_parser("runs", help="list completed runs")
    p.add_argument("root", type=Path)
    p = sub.add_parser("snapshot", help="create a consistent, hashed snapshot")
    p.add_argument("root", type=Path)
    p = sub.add_parser("restore", help="restore and verify a snapshot into an empty folder")
    p.add_argument("archive", type=Path)
    p.add_argument("target", type=Path)
    p = sub.add_parser("ingest", help="validate and ingest a BQuant bundle (.zip or folder)")
    p.add_argument("root", type=Path)
    p.add_argument(
        "bundle", type=Path, nargs="+", help="the zip or folder; for a split bundle, all its parts"
    )
    p = sub.add_parser("bundles", help="list ingested and rejected bundles")
    p.add_argument("root", type=Path)
    p = sub.add_parser("gate53", help="run the step 5.3 acceptance test in an empty folder")
    p.add_argument("folder", type=Path)
    p = sub.add_parser("universe-report", help="step 5.4a ETF scores, overlap and block histories")
    p.add_argument("root", type=Path, help="workspace with an ingested universe bundle")
    p.add_argument("out", type=Path, help="new or empty output folder")
    p.add_argument(
        "--blocks",
        type=Path,
        help="block file (default: config/universe/etf-blocks.yaml of this repository)",
    )
    p.add_argument(
        "--tax", type=Path, help="tax file (default: config/tax/greece.yaml of this repository)"
    )
    p.add_argument("--as-of", help="last price date to use (default: latest EURUSD close)")
    p = sub.add_parser("stock-report", help="step 5.4b stock universe and its checks")
    p.add_argument("root", type=Path, help="workspace with a stock bundle and an ETF bundle")
    p.add_argument("out", type=Path, help="new or empty output folder")
    p.add_argument(
        "--rules",
        type=Path,
        default=REPO_ROOT / "config" / "universe" / "stocks.yaml",
        help="rules file (default: config/universe/stocks.yaml of this repository)",
    )
    p = sub.add_parser("backtest", help="step 5.6 backtests of the portfolio file, saved as a run")
    p.add_argument("root", type=Path, help="workspace with an ingested universe bundle")
    p.add_argument(
        "--portfolios",
        type=Path,
        default=REPO_ROOT / "config" / "portfolios" / "reference.yaml",
        help="portfolio file (default: config/portfolios/reference.yaml of this repository)",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config",
        help="folder with universe/etf-blocks.yaml, tax/greece.yaml and costs/ibkr.yaml",
    )
    p.add_argument("--capital", type=float, help="EUR invested (default: the mandate's 400,000)")
    p = sub.add_parser("study", help="step 5.7 comparison of a study file, saved as a run")
    p.add_argument("root", type=Path, help="workspace with an ingested universe bundle")
    p.add_argument(
        "--study",
        type=Path,
        default=REPO_ROOT / "config" / "research" / "step-5.7a.yaml",
        help="study file (default: config/research/step-5.7a.yaml of this repository)",
    )
    p.add_argument("--config", type=Path, default=REPO_ROOT / "config", help="as for backtest")
    p.add_argument("--signals", type=Path, help="rpp-core-signals.zip, for a study with stress")
    p = sub.add_parser("long-history", help="the core signals on market history before 2001")
    p.add_argument("bloomberg", type=Path, help="rpp-core-signals.zip")
    p.add_argument("macro", type=Path, help="JSTdatasetR6.dta of macrohistory.net")
    p.add_argument("out", type=Path, help="new or empty output folder")
    long_plan = REPO_ROOT / "config" / "research" / "core-2-long-history.yaml"
    p.add_argument("--study", type=Path, default=long_plan)
    args = parser.parse_args(argv)

    if args.cmd == "init":
        ws = init_workspace(args.root)
        print(f"workspace ready: {ws.root}")
    elif args.cmd == "recover":
        store, _, report = open_writer(Workspace(root=args.root.resolve()))
        store.close()
        print(report)
    elif args.cmd == "runs":
        with open_reader(Workspace(root=args.root.resolve())) as reader:
            for r in reader.completed_runs():
                print(f"{r.run_id}\t{r.kind}\t{r.completed_at}\t{r.manifest_sha256}")
    elif args.cmd == "snapshot":
        ws = Workspace(root=args.root.resolve())
        store, engine, _ = open_writer(ws)
        with store:
            print(create_snapshot(ws, engine))
    elif args.cmd == "restore":
        ws = restore_snapshot(args.archive, args.target.resolve())
        print(f"restored and verified: {ws.root}")
    elif args.cmd == "ingest":
        from rpp.data.ingest.pipeline import AlreadyIngestedError, ingest_bundle

        try:
            res = ingest_bundle(
                Workspace(root=args.root.resolve()), *(b.resolve() for b in args.bundle)
            )
        except AlreadyIngestedError as e:
            print(f"not ingested: {e}", file=sys.stderr)
            return 2
        verdict = "ACCEPTED" if res.accepted else "REJECTED"
        print(f"{verdict} {res.bundle_id}: {res.counts}")
        print(f"report: {res.run_dir / 'dq_report.md'}")
        return 0 if res.accepted else 1
    elif args.cmd == "bundles":
        from rpp.data.ingest.pipeline import ingested_bundles

        for b in ingested_bundles(Workspace(root=args.root.resolve())):
            print(f"{b['bundle_id']}\t{b['kind']}\t{b['ingested_at']}\t{b['issue_counts']}")
    elif args.cmd == "gate53":
        from rpp.acceptance.gate53 import run_gate

        result = run_gate(args.folder.resolve())
        print(result.markdown())
        print(f"report: {args.folder.resolve() / 'gate53_report.md'}")
        return 0 if result.passed else 1
    elif args.cmd == "universe-report":
        import pandas as pd

        from rpp.tax.model import load_tax_config
        from rpp.universe.etf.registry import load_blocks, load_extras
        from rpp.universe.etf.report import build_report, load_universe_data, write_report

        blocks_path = args.blocks or REPO_ROOT / "config" / "universe" / "etf-blocks.yaml"
        if not blocks_path.is_file():
            print(f"block file not found: {blocks_path} (pass --blocks)", file=sys.stderr)
            return 2
        tax_path = args.tax or REPO_ROOT / "config" / "tax" / "greece.yaml"
        if not tax_path.is_file():
            print(f"tax file not found: {tax_path} (pass --tax)", file=sys.stderr)
            return 2
        root = args.root.resolve()
        data = load_universe_data(Workspace(root=root))
        fx = data.series("EURUSD Curncy", "px_last")
        if args.as_of:
            day = pd.Timestamp(args.as_of)
        elif len(fx):
            day = fx.index.max()
        else:
            print("no EURUSD prices in the workspace: pass --as-of", file=sys.stderr)
            return 2
        blocks, extras = load_blocks(blocks_path), load_extras(blocks_path)
        rep = build_report(blocks, data, day, load_tax_config(tax_path), extras)
        path = write_report(rep, args.out.resolve(), day, f"workspace {root}")
        print(path.read_text(encoding="utf-8"))
        return 0 if rep.passed else 1
    elif args.cmd == "stock-report":
        from rpp.universe.stocks.eligible import load_stock_rules
        from rpp.universe.stocks.report import build_stock_report, write_stock_report

        ws = Workspace(root=args.root.resolve())
        stock_rep = build_stock_report(ws, load_stock_rules(args.rules))
        print(write_stock_report(stock_rep, args.out.resolve()).read_text(encoding="utf-8"))
        return 0 if stock_rep.passed else 1
    elif args.cmd == "backtest":
        return _backtest(args)
    elif args.cmd == "study":
        return _study(args)
    elif args.cmd == "long-history":
        return _long_history(args)
    return 0


def _long_history(args: argparse.Namespace) -> int:
    import pandas as pd

    from rpp.research.long_history import load_long, markdown, read_zip, run_long
    from rpp.storage.hashing import sha256_file

    if args.out.exists() and any(args.out.iterdir()):
        print(f"{args.out} is not empty", file=sys.stderr)
        return 2
    study = load_long(args.study)
    macro = pd.read_stata(args.macro)
    tables = run_long(study, read_zip(args.bloomberg), macro)
    rules = args.study.parent / "core-1-signals.yaml"
    source = ", ".join(
        f"{f.name} SHA-256 {sha256_file(f)}"
        for f in (args.study, rules, args.bloomberg, args.macro)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, d in tables.items():
        d.to_csv(args.out / f"{name}.csv", index=False)
    text = markdown(study, tables, source)
    (args.out / "study_report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


def _config_files(folder: Path, **first: Path) -> dict[str, Path] | None:
    files = {
        **first,
        "blocks": folder / "universe" / "etf-blocks.yaml",
        "tax": folder / "tax" / "greece.yaml",
        "costs": folder / "costs" / "ibkr.yaml",
    }
    for name, f in files.items():
        if not f.is_file():
            print(f"{name} file not found: {f}", file=sys.stderr)
            return None
    return files


def _inputs(
    ws: Workspace, files: dict[str, Path], used: set[str], capital: float | None
) -> Inputs | None:
    """Everything a backtest of the blocks ``used`` needs, up to the last EURUSD price."""
    from rpp.backtest.report import Inputs
    from rpp.config.models import Mandate
    from rpp.costs.ibkr import CostSchedule
    from rpp.data.pit.access import load_table
    from rpp.tax.model import load_tax_config
    from rpp.universe.etf.registry import load_blocks
    from rpp.universe.etf.report import build_report, load_universe_data

    data = load_universe_data(ws)
    fx = data.series("EURUSD Curncy", "px_last")
    if fx.empty:
        print("no EURUSD prices in the workspace", file=sys.stderr)
        return None
    end = fx.index.max()
    blocks = [b for b in load_blocks(files["blocks"]) if b.id in used]
    tax = load_tax_config(files["tax"])
    universe = build_report(blocks, data, end, tax)
    return Inputs(
        data, blocks, universe.histories, universe.scores, tax,
        CostSchedule.from_yaml(files["costs"]), capital or Mandate().initial_capital_eur,
        end.date(), load_table(ws, "splits"),
    )  # fmt: skip


def _publish(
    ws: Workspace, kind: str, files: dict[str, Path], x: Inputs,
    write: Callable[[StagedRun, str], str], **extra: Any,
) -> str:  # fmt: skip
    """Save the report with its settings as one immutable run; returns the text to print."""
    from rpp.repro import environment_manifest
    from rpp.storage.hashing import sha256_file

    with open_reader(ws) as reader:
        ingests = [r.run_id for r in reader.completed_runs("ingest")]
    store, _, _ = open_writer(ws)
    with store, store.begin(kind) as run:
        for name, f in files.items():
            run.write_bytes(f"config/{name}.yaml", f.read_bytes())
        source = f"data to {x.end}, runs {', '.join(ingests)}"
        if "study" in files:  # shows which rules were in force, for a check against the history
            source += f", study file SHA-256 {sha256_file(files['study'])}"
        md = write(run, source)
        folder = run.publish(
            {
                "ingest_runs": ingests,
                "data_to": str(x.end),
                "capital_eur": x.capital_eur,
                "config_sha256": {k: sha256_file(f) for k, f in files.items()},
                "environment": environment_manifest(REPO_ROOT),
                **extra,
            }
        )
    return f"{md}\nsaved: {folder}"


def _backtest(args: argparse.Namespace) -> int:
    from rpp.backtest.report import build_backtest, load_plan, write_backtest

    files = _config_files(args.config, portfolios=args.portfolios)
    if files is None:
        return 2
    ws = Workspace(root=args.root.resolve())
    plan = load_plan(files["portfolios"])
    x = _inputs(ws, files, {b for p in plan.portfolios for b in p.weights}, args.capital)
    if x is None:
        return 2
    rep = build_backtest(plan, x)
    print(_publish(ws, "backtest", files, x, lambda run, src: write_backtest(rep, plan, run, src),
                   checks_passed=rep.passed))  # fmt: skip
    return 0 if rep.passed else 1


def _study(args: argparse.Namespace) -> int:
    from rpp.research.crises import load_crises, run_crises, write_crises
    from rpp.research.methods import load_methods, run_methods, write_methods
    from rpp.research.overlays import load_overlays, run_overlays, write_overlays
    from rpp.research.signals import load_signals, read_stress, run_signals, write_signals
    from rpp.research.simulation import load_simulation, run_simulation, write_simulation
    from rpp.research.sleeves import load_sleeves, run_sleeves, write_sleeves
    from rpp.research.study import load_study, run_study, study_kind, write_study
    from rpp.storage.hashing import sha256_file
    from rpp.universe.stocks.eligible import load_stock_rules, load_stock_tables

    files = _config_files(args.config, study=args.study)
    if files is None:
        return 2
    ws = Workspace(root=args.root.resolve())
    kind = study_kind(files["study"])
    methods = load_methods(files["study"]) if kind == "methods" else None
    overlays = load_overlays(files["study"]) if kind == "overlays" else None
    mixes = load_study(files["study"]) if kind == "mixes" else None
    sleeves = load_sleeves(files["study"]) if kind == "sleeves" else None
    crises = load_crises(files["study"]) if kind == "crises" else None
    simulation = load_simulation(files["study"]) if kind == "simulation" else None
    signals = load_signals(files["study"]) if kind == "signals" else None
    plan = methods or overlays or mixes or sleeves or crises or simulation or signals
    assert plan is not None
    blocks = plan.blocks
    x = _inputs(ws, files, blocks, None)
    if x is None:
        return 2
    # A trial is the same trial only on the same data, blocks, tax rules and costs.
    with open_reader(ws) as reader:
        data = [r.run_id for r in reader.completed_runs("ingest")]
    context = "|".join([*data, *(sha256_file(f) for k, f in files.items() if k != "study")])

    def say(m: str) -> None:
        print(m, file=sys.stderr)

    ok = True
    if methods:
        tables, starts = run_methods(methods, x, context, say)
        trials = len(tables["trials"])

        def write(run: StagedRun, src: str) -> str:
            return write_methods(methods, tables, starts, run, src)
    elif overlays:
        tables, starts = run_overlays(overlays, x, context, say)
        trials = len(tables["trials"])

        def write(run: StagedRun, src: str) -> str:
            return write_overlays(overlays, tables, starts, run, src)
    elif signals:
        stress = None
        if signals.stress:
            if args.signals is None:
                print("this study needs --signals rpp-core-signals.zip", file=sys.stderr)
                return 2
            stress = read_stress(args.signals, signals.stress)
            context += f"|{sha256_file(args.signals)}"
        tables, starts = run_signals(signals, x, context, say, stress)
        trials = len(tables["trials"])
        ok = bool(tables["same_volatility"]["passed"].all())

        def write(run: StagedRun, src: str) -> str:
            extra = f", stress series {sha256_file(args.signals)}" if args.signals else ""
            return write_signals(signals, tables, starts, run, src + extra)
    elif sleeves:
        files["stocks"] = args.config / "universe" / "stocks.yaml"
        rules, stock_data = load_stock_rules(files["stocks"]), load_stock_tables(ws)
        found = run_sleeves(sleeves, x, stock_data, rules, context, say)
        trials = len(found.tables["sleeves"]) + len(found.tables["sensitivities"])
        ok = found.passed
        bundle = ", ".join(sorted(stock_data["members"]["bundle_id"].unique()))

        def write(run: StagedRun, src: str) -> str:
            return write_sleeves(found, run, f"{src}, stocks {bundle}")
    elif crises:
        files["base"] = crises.base_file
        files["stocks"] = args.config / "universe" / "stocks.yaml"
        rules, stock_data = load_stock_rules(files["stocks"]), load_stock_tables(ws)
        result = run_crises(crises, x, stock_data, rules, say)
        trials = sum(len(result.tables[k]) for k in ("observed", "paths", "extra_return",
                                                     "robustness", "shocks"))  # fmt: skip
        ok = result.passed
        bundle = ", ".join(sorted(stock_data["members"]["bundle_id"].unique()))

        def write(run: StagedRun, src: str) -> str:
            return write_crises(result, run, f"{src}, stocks {bundle}")
    elif simulation:
        files["assumptions"] = simulation.assumptions
        ahead = run_simulation(simulation, x, say)
        trials = sum(len(ahead.tables[k]) for k in ("portfolios", "stocks", "taxes",
                                                    "sensitivities"))  # fmt: skip
        ok = ahead.passed

        def write(run: StagedRun, src: str) -> str:
            return write_simulation(ahead, run, src)
    else:
        assert mixes is not None
        rep = run_study(mixes, x, context, say)
        trials = len(rep.tables["trials"])

        def write(run: StagedRun, src: str) -> str:
            return write_study(rep, run, src)

    print(_publish(ws, "study", files, x, write, trials=trials, checks_passed=ok))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
