"""Command-line entry point: ``rpp init | recover | runs | snapshot | restore``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rpp.config.models import Workspace
from rpp.storage.snapshot import create_snapshot, restore_snapshot
from rpp.storage.workspace import init_workspace, open_reader, open_writer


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
    return 0


if __name__ == "__main__":
    sys.exit(main())
