# Retirement Portfolio Platform (`rpp`)

A private research platform for building, backtesting, optimising and stress-testing a EUR retirement portfolio. It compares an 80% ETF / 20% conviction-stock portfolio against a 100% ETF control, for a Greek tax resident investing through IBKR.

**Status:** Phase 5, step 5.6 (backtest, performance and risk figures). Each step has a note in `docs/`.
The controlling specification is the frozen baseline `2026-12-09-v1.0.1`, kept in the project files rather than in this repository.

## Setup (any PC: no database service, no Docker)
Supported: Python 3.11.4 or newer (3.11, 3.12, 3.13) and numpy 1.26 or newer. The 3.11 / numpy 1.26 floor matches Bloomberg BQuant, where numpy must not be upgraded, and CI tests it on Linux and Windows.
```bash
uv sync                    # install the locked dependencies
uv run rpp init ./workspace
```

## Storage model
- **`catalog.sqlite`** (SQLite, WAL mode) holds runs, artifact hashes and snapshots. Later steps add the domain tables.
- **`runs/<run_id>/`** holds immutable published outputs, each with a `manifest.json` of SHA-256 hashes.
- **`bundles/`** holds immutable BQuant data bundles, exactly as downloaded.
- **`snapshots/`** holds consistent, hashed archives of the workspace.

### Run publication protocol
1. Outputs are written to `runs/_staging/<id>/`.
2. They are hashed, and a manifest is written and re-verified.
3. The folder is renamed atomically to `runs/<id>/`.
4. One SQLite transaction marks the run `complete`.

Readers see completed runs only. `rpp recover`, which also runs on every writer start, finalises a run that crashed after step 3. It discards any run that crashed earlier.

### Moving a workspace between PCs
Use `rpp snapshot <root>`, then `rpp restore <archive> <empty-folder>`. Never copy a live `catalog.sqlite`. Restore verifies every hash, runs SQLite `integrity_check`, and re-verifies every completed run.

## Pulling Bloomberg data (step 5.2)
1. In BQuant, paste `notebooks/bquant_download.py` into one notebook cell, set `REPO_DIR`, and run it. It writes `bq-<time>-<id>.zip`.
2. Download that zip, then run `uv run rpp ingest ./workspace bq-<time>-<id>.zip`.
3. Read the data-quality report it prints. A critical issue rejects the bundle; nothing from it becomes readable data.

## The step 5.3 gate (run on the target PC)
```bash
uv sync --locked
uv run rpp gate53 C:\rpp-gate53     # any new, empty folder
```
It prints PASS or FAIL for the six checks of architecture §11 and writes `gate53_report.md` in that folder.

## Backtests (step 5.6)
```bash
uv run rpp backtest ./workspace
```
It runs the portfolios in `config/portfolios/reference.yaml` on the ingested universe bundle, prints the report and saves everything as one run. See `docs/step-5.6.md`. `rpp study` compares settings and methods under rules fixed beforehand: `docs/step-5.7a.md`, `docs/step-5.7b.md`, `docs/step-5.7c.md`.

## Development
```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest
```

## Not in scope
This platform does no live trading, reads no IBKR positions, places no orders, and gives no client-facing tax verdicts before the tax adviser's review.
