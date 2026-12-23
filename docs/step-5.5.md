# Step 5.5: tax engine (four scenarios, tax lots) and costs

**Not tax advice.** Rates and rules are working assumptions with a grade. No client-facing tax verdict before the tax adviser's review (B-06).

| Part | Where |
|---|---|
| Scenarios, withholding by country, grades, sources | `config/tax/greece.yaml` |
| Lots: FIFO, average cost, lowest gain first | `src/rpp/tax/lots.py` |
| Yearly tax: credits, losses, payment date | `src/rpp/tax/engine.py` |
| Ledger with tax; NAV before and after tax | `src/rpp/backtest/ledger.py` |
| Same orders under all four scenarios, summary table | `src/rpp/backtest/scenarios.py` |
| IBKR fees, share trading taxes, spreads | `config/costs/ibkr.yaml`, `src/rpp/costs/` |
| Withholding inside each fund (score input, 15%) | `src/rpp/universe/etf/withholding.py` |

## Scenarios
| | UCITS gains / distributions | Gold ETC | Shares: gains / dividends | Paid |
|---|---|---|---|---|
| `TAX-BASE` | 0% / 0% | 15% | 0% / 5% less tax withheld | end of July, next year |
| `TAX-UCITS-DENIED` | 15% / 5% | 15% | as base | end of July, next year |
| `TAX-ART5B` | 7% / 7% | 7% | 7% / 7% less tax withheld (Greek shares as base) | end of December, next year (item 21) |
| `TAX-CUSTOM` (default) | as base until edited | | | |

- Greek tax on a dividend is the rate less what was withheld at source, never below zero: excess withholding is lost.
- Losses count per year and per rate, only on EU/EEA instruments, and carry forward five years. Exempt losses are ignored. A recognised loss is set off against every gain at the same rate, also on non-EU instruments (CONFIRM with the adviser, item 20).
- NAV falls when tax arises, not when it is paid. `latent_tax_eur` shows the further tax if everything were sold.
- A tax bill is paid from EUR cash. If the orders leave too little, the run stops; selling to raise it belongs to step 5.6.

## Corrections to the December 9 research memo (checked 2026-12-23)
1. **US dividends: 30% is withheld from a Greek resident, not 15%.** The IRS treaty table shows 30% for Greece ([table 1](https://www.irs.gov/pub/irs-lbi/tax-treaty-table-1.pdf)), and the Swiss Bankers Association's list of US treaty rates agrees. It matters for directly held US shares only: Irish funds still suffer 15% inside the fund. The step 5.3 fixture keeps 15% as an invented test value.
2. **Cost basis: the circular says average price; the platform keeps FIFO** (PK, D5-14) until the tax adviser confirms (checklist item 16). [POL.1032/2015](https://www.forin.gr/articles/article/13794/pol-1032-2015) uses the average acquisition price for successive purchases (FIFO for shares bought both before and after 2009). After a long rise FIFO usually shows larger gains, so it is the cautious choice. Switching is one setting: `lot_method: average`.
3. **Art. 5B has new rules** ([A.1192/2026](https://aade.gr/sites/default/files/2026-09/a1192_2026.pdf), replacing A.1217/2020): 7% applies even to foreign income that would otherwise be exempt, foreign tax is credited up to the 7%, and it is paid by the end of December. So 5B can raise the tax on UCITS gains from 0% to 7%.

## Assumptions
1. Gold ETC gains at 15% in the base case: the cautious reading (checklist item 14).
2. The year's tax is paid once, at the end of the payment month of the next year.
3. Dividends and gains convert at the EURUSD of the payment or trade date.
4. No reclaim of foreign withholding is assumed, and no treaty rate for the smaller markets (Brazil, Saudi Arabia, Mexico and others). Country rates other than the US and Greece are mostly CONFIRM; they matter once shares are chosen (step 5.8).
5. Fees are rounded to the cent. The US exchange fee stays at $0.003 per share. Xetra's exchange and clearing fees are used for the other EUR venues.
6. Today's median bid-ask spread is used for the whole history, so early and crisis costs are understated (`SpreadModel.multiplier` is the sensitivity). Half is paid on each side.
7. Interest on uninvested IBKR cash is not modelled, nor its 15% tax.
8. The Greek top-up on a dividend is booked on the pay date, not the ex-date.
9. Not found: whether IBKR offers the Athens exchange. No Athens fee schedule is included.

## Withholding inside the funds
Weight by country × dividend yield (from US ETFs in the bundle) × rate for the fund's domicile, rounded to 0.05%. On bundle bq-20261223T084213Z-c4bf0b9f no block's fund changes: the synthetic S&P 500 fund (SPXS) scores best with 0%, the Irish S&P 500 funds lose about 0.20% a year. The tracking difference already includes this cost, so the score counts it twice; that is how M2-03 defines it.

## Tests
`tests/test_tax.py`: one portfolio under all four scenarios with every number worked by hand in the comments; loss carry-forward and expiry; credit cap; lot methods, including conservation on random cases; refused config mistakes. The same author wrote the numbers and the code, so a hand audit is still useful.
