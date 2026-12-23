"""Command-line entry point: ``rpp init|recover|runs|snapshot|restore|ingest|bundles|gate53|
universe-report``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpp.config.models import Workspace
from rpp.storage.snapshot import create_snapshot, restore_snapshot
from rpp.storage.workspace import init_workspace, open_reader, open_writer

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
    p.add_argument("bundle", type=Path)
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
            res = ingest_bundle(Workspace(root=args.root.resolve()), args.bundle.resolve())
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
        from rpp.universe.etf.registry import load_blocks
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
        rep = build_report(load_blocks(blocks_path), data, day, load_tax_config(tax_path))
        path = write_report(rep, args.out.resolve(), day, f"workspace {root}")
        print(path.read_text(encoding="utf-8"))
        return 0 if rep.passed else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
