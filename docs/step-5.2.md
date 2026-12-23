# Step 5.2: BQuant downloader, bundle format, validation and ingestion

Delivered against specification baseline `2026-12-09-v1.0.1`, §3 (step 5.2). The gate for this step: a test bundle ingests and a data-quality report is produced.

| Spec item | Where it is implemented |
|---|---|
| BQL downloader running inside BQuant (A3-02) | `rpp/data/bquant/downloader.py`, run from `notebooks/bquant_download.py` |
| Bundle: one Parquet per query, `manifest.json` with BQL text, timestamps, universe, row counts, SHA-256 | `rpp/data/bundle.py` (format v1) |
| `value_date` / `available_at` / `ingested_at` on every record (principle 2) | `rpp/data/ingest/normalize.py` |
| Validation, data-quality report, critical rules block ingestion (§3.2) | `rpp/data/validate/` |
| Ingestion through the run publication protocol, snapshot-safe | `rpp/data/ingest/pipeline.py` |
| Incremental refresh: nothing overwritten, revisions kept as vintages | `pipeline._revisions`, `pit.as_of` |
| Point-in-time accessor, strict mode excludes unknown availability | `rpp/data/pit/access.py` |
| CLI | `rpp ingest <workspace> <bundle.zip>`, `rpp bundles <workspace>` |

## How a data pull works
1. **In BQuant:** upload the repository, paste `notebooks/bquant_download.py` into one cell, set `REPO_DIR`, run it. It installs nothing. It writes `bq-<UTC time>-<id>.zip` to `/project/rpp-bundles/` and prints one line per query (`ok`, `failed`, or `ERROR` for a required one).
2. **Download** the zip from the BQuant file browser.
3. **On the PC:** `uv run rpp ingest ./workspace path/to/bq-....zip`. Exit code 0 = accepted, 1 = rejected (critical issues), 2 = already ingested. The report is printed as a path: `runs/<run_id>/dq_report.md`.

The bundle stores the raw BQL responses. All interpretation happens at ingest, in tested code, so a mapping can be fixed without downloading again.

## Design
- **One data item per query**, as a BQL string (`get(<item>(...)) for([...])`). The exact text is in the manifest. A failing optional query is recorded and the download continues; a failing **required** query (`crncy`, `id_isin`, `px_last`) makes ingestion reject the bundle.
- **Ingest = one published run.** Accepted: run kind `ingest` with `data/{reference,prices,dividends,splits,macro_release}.parquet`, the report and the bundle manifest; the raw bundle is kept in `bundles/<bundle_id>/`. Rejected: run kind `ingest-rejected` with the report only. Both are atomic, hashed and included in snapshots.
- **Vintages.** Re-ingesting the same bundle is refused. A later bundle that changes a price, a dividend (amount, pay date or currency; keyed by id, ex-date and dividend type, so a status change such as P to F is one dividend, not two) or a split ratio is stored alongside, reported as a `revision` warning, and stamped `available_at = max(rule time, bundle created_at)` (`revision:bundle_created_at`): nothing shows the correction was public earlier. `as_of` serves the latest vintage available at the decision time, so corrections flow in without look-ahead. Dates inside an earlier bundle's coverage that appear for the first time are stamped the same way (`backfill:bundle_created_at`, a `backfill` warning). A first download already holds Bloomberg's current (possibly revised) values; vintages start at the first bundle, not at first publication.

## Point-in-time rules (defaults, recorded in every ingest run; for PK's review)
| Data | `available_at` | Source label |
|---|---|---|
| Daily prices, TR index, bid/ask, volume, AUM | value date + 1 day, 00:00 UTC | `rule:close_plus_1d` |
| Rates (€STR: published T+1 ~08:00 CET) | value date + 36 hours | `rule:t_plus_36h` |
| Euro-area HICP index level | Bloomberg release date (`eco_release_dt`) + 1 day | `bloomberg:eco_release_dt` |
| HICP without a matched release date | period date + 45 days (fallback) | `rule:lag_45d` |
| HICP observation not dated at month end | none (excluded from strict runs) | `unknown` (+ warning) |
| Dividends | declared date + 1 day if Bloomberg returns one, else the ex date 00:00 UTC | `bloomberg:<column>` / `rule:ex_date` |
| Splits | effective date 00:00 UTC | `rule:effective_date` |
| A price, dividend or split changed by a later bundle | max(rule, that bundle's creation time) | `revision:bundle_created_at` |
| An old date first seen in a later bundle | max(rule, that bundle's creation time) | `backfill:bundle_created_at` |
| Reference data (ISIN, TER, UCITS flag, …) | the download time: current values are never back-dated | `download_time` |

In PK's first bundle `eco_release_dt` returned one row per month-end observation with its actual release date (e.g. 2026-09-30 released 2026-10-16), so it now sets HICP availability. The series used, `CPTFEMU Index`, is Bloomberg's *unrevised* euro-area HICP excluding tobacco; whether to deflate by that or by all-items HICP is PK's decision.

## Series purposes and the EUR cash rate (PK decisions, 2026-12-16)
- **Real returns** are deflated by monthly euro-area all-items HICP: `CPALEMU Index` ("HICP Eurozone", the series behind ECB key `HICP.M.U2.N.000000.4D0.INX`), `purpose: real_return_deflator`. Only one deflator is allowed per spec.
- **`CPTFEMU Index`** ("Euro-area HICP ex tobacco, unrevised") is kept for linker indexation only (`purpose: linker_indexation`).
- **EUR cash**: unadjusted EONIA through 2019-09-30, €STR from 2019-10-01, compounded ACT/360 (`cash_rate` in the spec; `rpp.data.pit.cash.splice` and `compound_act360`). Each segment is cut strictly by date: Bloomberg keeps printing EONIA after the switch (e.g. -0.464 on 2019-10-01), and it is never used, even when an €STR fixing is missing. Tested with PK's Bloomberg values.
- **No pre-€STR series** and no fallback (PK): a missing €STR day is listed by `missing_fixings`, never filled from EONIA. `compound_act360` refuses to accrue across a missing weekday where the series changes, or across any gap over 5 calendar days (the longest TARGET closure, Easter). If an allocation later hinges on a narrow Sharpe gap, an ECB-file comparison is run once outside the library, with the file saved and the ranking effect recorded.
- `expected_name_contains` makes a wrong ticker a critical `name_mismatch`. `required: false` turns a security's `no_data` and `name_mismatch` into warnings.
- **Cross-checked against the ECB Data Portal** (reviewer, 2026-12-16): `CPALEMU Index` is ECB `ICP.M.U2.N.000000.4.INX` (overall index, 2015=100) rebased: ECB/Bloomberg = 1.2875 constant within rounding for 2019-01/03/06/09, month-on-month changes agree to ≤4e-5, so it is on a ~2025=100 base. Use ratios, never levels across sources. `EONIA Index` equals ECB `EON.D.EONIA_TO.RATE` and `ESTRON Index` equals ECB `EST.B.EU000A2X2A25.WT` exactly on 2019-09-27 to 2019-10-04 (used as test fixtures). The ECB key `...4D0.INX` returns 404; the working key is `...4.INX`.

## Data quality rules
| Rule | Severity |
|---|---|
| `bundle_integrity` (format, checksums, unlisted files, unsafe paths) | critical |
| `query_failed` (required query) / (optional query) | critical / warning |
| `schema` (unexpected BQL column layout) | critical |
| `unknown_security`, `duplicate_key` (also two dividends on one id, ex-date and type, or two splits on one date), `bad_value` (non-finite value; non-positive price, except for rates, which can be negative) | critical |
| `partial_error` (BQL's "Partial Errors" column names an id) on a required / optional query | critical / warning |
| `isin_mismatch`, `currency_mismatch` (vs the spec and vs price currency), `no_data` | critical |
| `macro_date_convention` (HICP not dated at month end), `missing_observations` (gap > 5 business days), `stale_price` (5+ identical closes), `jump_without_corporate_action` (> 8 robust σ, no dividend/split within 2 days, and no other ETF or index moving the same way by at least half as much within a day), `bid_above_ask`, `tr_vs_price_unexplained` (TR and price return differ > 20bp with no dividend), `revision`, `backfill` | warning |
| `availability_unknown` | info |

Rates and macro series are excluded from the gap, stale and jump checks. **Not in 5.2** (their data comes later): exchange holiday calendars, proxy splice continuity, holdings-weight sums (step 5.4).

## BQL items used (each checked in the BQL data-item catalogue)
`name`, `crncy`, `security_typ`, `id_isin`, `exch_code`, `fund_expense_ratio`, `fund_euro_direct_ucits`, `fund_incept_dt`, `replication_strategy`, `fund_domicile_typ`, `cntry_of_domicile`; `px_last`, `px_bid`, `px_ask` (`dates`, `fill`, `ca_adj`), `px_volume`, `tot_return_index_gross_dvds` (`dates`, `fill`), `fund_total_assets` (`dates`, `per`, `fill`); `dividends(ex_date=range(...))`; `stock_splits(effective_date=range(...))`; `eco_release_dt(dates=...)`.

## Confirmed by PK's first real bundle (2026-12-16, `bq-20261216T101106Z-962d01c1`)
- All 20 queries returned data. Value columns are named after the full BQL item text, and the response name matches them.
- `dividends()` columns: `ID, EX_DATE, DATE, PAY_DATE, FREQUENCY, DECLARED_DATE, TYPE, CURRENCY, NET_GROSS, ACT_EST_DEC, STATUS, RECORD_DATE` + the amount column. `stock_splits()`: `ID, DATE, EFFECTIVE_DATE, ANNOUNCED_DATE` + the response column. Securities without events come back as one empty placeholder row, which ingest drops and counts.
- €STR was negative from October 2019 to mid-2022: rates are exempt from the positivity rule.
- €STR starts 2019-10-01, so the 2015–2019 window has no risk-free rate (a `series_starts_late` warning). An EONIA proxy for pre-€STR dates is a methodology decision for PK.
- HICP observations are dated at month end.
- BQuant runs pandas 1.5.3 and pyarrow 24.0.0: the downloader works there. The PC-side floor stays pandas 2.2.
- `reference__crncy` can carry a "Partial Errors" column: now surfaced per id.

## Still to verify
- The tickers in `config/bquant/test-universe.yaml` (ISIN and currency checks will catch a wrong listing).
- The `ca_adj` value `RAW`: the catalogue lists the parameter, not its allowed values. It is passed to prices and to `dividends()` (whose default is `FULL`), so dividend amounts are not split-adjusted against raw prices.
- That `ca_adj=RAW` is accepted by `dividends()` (it was added after the first bundle).
- The column layout of `dividends()` and `stock_splits()` responses: an unmatched layout with rows is a critical `schema` issue, never a guess.
- That `.df()` responses carry `ID` / `DATE` / `CURRENCY` columns as assumed; a mismatch is a critical `schema` issue.
- Which pandas / pyarrow / PyYAML versions BQuant has (the notebook checks and stops without installing anything).

## Dependencies added
`pandas>=2.2,<3.1`, `pyarrow>=14,<26`, `duckdb>=1.0`. The upper bounds exist because pandas 3.1 and pyarrow 26 require numpy 2 (A3-13 floor is numpy 1.26). The suite and mypy pass on the locked set and on the lowest versions (Python 3.11, numpy 1.26.4, pandas 2.2.3, pyarrow 14.0.2, duckdb 1.0.0); the two numpy-1.26 CI jobs now install exactly those floors. Since step 5.7b the lowest pyarrow on Windows is 19.0.1: older ones bring an old C++ runtime that crashes the optimiser library OSQP.

## Known gaps (later steps)
- Static attributes (ISIN, TER, UCITS flag) are only known from the download time, so a strict 2015 backtest cannot see them. Step 5.3/5.4 needs a documented route for static attributes.
- Revision checks cover prices only, not reference data or corporate actions.
