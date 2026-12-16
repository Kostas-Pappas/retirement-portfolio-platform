# Step 5.3: minimal ledger and the first hard gate

The gate is architecture §11 with the Phase 4 specification §3.1 fixture and tolerances. No later Phase 5 step starts until it passes on PK's PC.

## How to run it (PK, on the Windows PC)
```bash
uv sync --locked
uv run rpp gate53 C:\rpp-gate53      # a new, empty folder
```
It prints a table of the six steps and writes `gate53_report.md` / `.json`. Exit code 0 = PASS. It needs no Bloomberg access, no database service and no Docker.

| # | Check | How |
|---|---|---|
| 1 | Import a test bundle | The fixture market goes through the real downloader (a fixture BQL service answers in the real BQL layouts), then `ingest_bundle` |
| 2 | P0 and the fixed 80/20 portfolio through one daily ledger | `rpp.backtest.ledger.Ledger`, reading prices and corporate actions point-in-time from the ingested store |
| 3 | Reconcile with the independent spreadsheet, event by event | `src/rpp/acceptance/gate53/ledger_fixture.xlsx`; §3.1 tolerances on every event date |
| 4 | Late record does not change earlier results | A second bundle adds a dividend declared after its ex and pay dates; all earlier days are compared exactly |
| 5 | Interrupted run | A child process stages a ledger run and is killed before publication; readers never see it; the next writer start cleans it up |
| 6 | Restore | Snapshot, restore into another folder, verify the hashes, and compare the published reconciliation report byte for byte |

## Fixture (§3.1)
`src/rpp/acceptance/gate53/`: `fixture.yaml` (instruments, orders, corporate actions), `market.csv` (unadjusted closes, made by `tools/make_gate53_market.py`), `ibkr.yaml` (the fee schedule frozen for the fixture) and `ledger_fixture.xlsx`. The instruments are clearly fake (`FXW GY`, `FXB GY`, `FXS US`), so no Bloomberg data is in the repository.

| Event | 80/20 (P8020) | P0 |
|---|---|---|
| Contribution | €100,000 on 2025-01-02; €1,000 on 2025-02-14 | same |
| Buy, EUR listing (Xetra) | 390 FXW at €100.35 and 400 at €100.68 (two lots); 9 FXW at €101.43 (the €1.25 minimum) | same, plus 390 FXB at €50.40 |
| FX conversion | €20,000 → USD at the day's EURUSD 1.0357; commission $2 minimum, charged in EUR | none |
| Buy, USD listing | 100 FXS at $201.71 | none |
| Dividend entitlement | ex 2025-02-07: $0.80 × 100 units held at the prior close | none |
| Split | 2:1 on FXS, effective 2025-02-18 (between ex and pay date) | none |
| Dividend payment | 2025-02-21: $80 gross, $12 withheld (15%), recorded per lot | none |
| Rebalance | 2025-03-31: sell 500 FXW, FIFO across lots 1 (390) and 2 (110), gain per lot, tax 0 (TAX-BASE) | same |
| Valuation | daily EUR NAV at unadjusted closes and EURUSD; on the US holidays 2025-01-20 and 2025-02-17 (Xetra open) FXS is valued at its last close | same |

The spreadsheet is written by hand as Excel formulas (`tools/build_gate53_spreadsheet.py`), not generated from the ledger, and recalculated in LibreOffice so the committed file carries values. Open it in Excel to audit any number. The check also confirms that the spreadsheet's orders equal `fixture.yaml`.

## IBKR costs (verified 2026-12-16, `config/costs/ibkr.yaml`)
Interactive Brokers Ireland, Tiered, lowest volume tier:
- Xetra shares/ETFs: 0.05% of value, minimum €1.25, maximum €29. ([source](https://www.interactivebrokers.ie/en/pricing/commissions-stocks-europe.php?re=europe))
- US shares: $0.0035/share, minimum $0.35, cap 1% of value; plus NSCC/DTC $0.0002/share, FINRA CAT $0.000003/share; on sales SEC $0.0000206 × value and FINRA TAF (fee holiday to 2026-12-31). ([source](https://interactivebrokers.ie/en/pricing/commissions-stocks.php?region=americas))
- Spot FX: 0.20 bp of value, minimum $2, "converted and charged to the base currency" (EUR). ([source](https://www.interactivebrokers.ie/en/pricing/commissions-spot-currencies.php?region=europe))

## Conventions and assumptions (for PK's review)
Verified facts are the fee figures above. The rest are modelling choices:
1. **Assumption:** a US exchange fee of $0.0030/share (venue-dependent in reality) and no Xetra exchange/clearing fee. Both are config values.
2. **Assumption:** trades execute at the day's close; FX converts at the day's EURUSD close.
3. A USD lot's EUR cost uses the trade date's EURUSD; proceeds use the sale date's. Buy costs go into lot cost; sell costs reduce proceeds, shared across relieved lots by units.
4. FIFO is **provisional** (tax checklist item 16, T-NEW). Realised gains carry tax 0 under TAX-BASE; the four-scenario tax engine is step 5.5.
5. Withholding is accrued with the entitlement, so the receivable sits in NAV net of withholding from the ex-date; the payment moves it to cash and records the withholding per lot, in USD and in EUR at the pay date's EURUSD.
6. Day d is processed with what is known at d + 1 day 00:00 UTC (when the close of d is available under the ingest rules). A late record is booked on the first day it is known, never earlier. Within a day: splits → dividends → contributions → orders (in the order given) → valuation (architecture §4.1).
7. **Closed markets.** The ledger runs on every day any held listing trades. A listing whose market is shut (a US holiday on a Xetra day) is valued at its last close, at most 6 calendar days old, and cannot be traded that day; an older close stops the run. EURUSD for an FX order must be that day's close.
8. Bloomberg's `stock_splits` value is read as new units per old unit (2.0 for a 2:1 split). **To confirm** on the first real split in a bundle.
9. A `stock` role is added to the downloader (reference, prices and corporate actions) for the US stock; point-in-time stock universes remain step 5.4.

## Open points for PK (reviewer, 2026-12-16)
- The spreadsheet was written by the same author as the ledger, so it shares its conventions (cost in lot basis, withholding accrual, FX dates). Hand-audit a few cells in Excel: for example the 2025-03-31 gains per lot and the 2025-02-21 withholding.
- To decide before step 5.5: whether fees are rounded to the cent (IBKR bills to the cent; the ledger keeps full precision), whether dividend EUR amounts use the pay date's EURUSD (as now) or the ECB rate, and the $0.003/share US exchange fee.

## Not in 5.3
The four tax scenarios and tax-lot methods other than FIFO (5.5), bid-ask spread costs, withdrawals, hedged share classes, proxies, rebalancing rules (the fixture's orders are fixed).
