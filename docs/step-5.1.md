# Step 5.1: Repository skeleton and storage layer

Delivered against specification baseline `2026-12-09-v1.0.1`, §3 (step 5.1). The gate for this step is that unit tests and CI are green.

| Spec item | Where it is implemented |
|---|---|
| Module layout (architecture §2) | `src/rpp/*`. Each package's docstring names the step that fills it |
| Config, defaults, stable tax IDs (`TAX-CUSTOM`, `TAX-BASE`, `TAX-UCITS-DENIED`, `TAX-ART5B`) | `rpp/config/models.py` |
| SQLite catalog in WAL mode, with Alembic migrations | `rpp/storage/catalog.py`, `rpp/storage/migrations/` |
| Single writer, read-only readers | `RunStore(read_only=...)`, `open_writer` / `open_reader` |
| Publication protocol: staging, hashing, manifest, re-verify, atomic rename, catalog mark | `rpp/storage/runs.py` |
| Interrupted-run recovery, run on every writer start | `RunStore.recover`, `open_writer` |
| Consistent snapshot through the SQLite backup API, plus verified restore | `rpp/storage/snapshot.py` |
| Reproducibility: lockfile hash, git SHA, PCG64 with keyed streams | `rpp/repro.py` |
| CLI | `rpp init / recover / runs / snapshot / restore` |
| CI on Linux, Windows and macOS | `.github/workflows/ci.yml` |

**Tests:** 33 (unit plus Hypothesis property tests). They cover:
- publication
- reader isolation
- failure paths
- a crash before publication
- a crash after the rename, both clean and tampered
- orphan staging folders
- tamper detection
- the snapshot round trip, with an in-flight run excluded
- a tampered archive
- refusal to snapshot a corrupted run
- RNG determinism
- the CLI

**Deferred to later steps, as planned:**
- domain tables (5.2 onward)
- registering bundles in the catalog (5.2)
- recording solver versions in the manifest (5.7)
