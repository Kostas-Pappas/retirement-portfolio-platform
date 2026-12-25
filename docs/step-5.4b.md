# Step 5.4b: past index members and stock history

Phase 4 §3 row 5.4, stock half (D5-11), needed by step 5.8. Decisions used: D-03 (developed markets and Athens, no single stocks from emerging markets, EUR 2bn market value, traded value at least 500 times the position), D-06 (point-in-time members including delisted companies), D-02 (at least 10 companies).

## How to run it
1. **BQuant (read-only on Bloomberg):** `rpp.data.bquant.stocks.run_stock_download` with `config/bquant/stock-universe.yaml`. It took 37 minutes on 2026-12-24 (2,151 queries, 78 MB, handed over in 4 zip parts). An interrupted download continues when it is run again.
2. **Offline, on any Windows or Linux PC**, in a workspace that also holds an ETF bundle (its published indices are used to check the stocks):
```bash
uv run rpp ingest C:\rpp-ws part1of4.zip part2of4.zip part3of4.zip part4of4.zip
uv run rpp stock-report C:\rpp-ws C:\rpp-stocks     # a new, empty folder
```
`stock-report` writes `stock_report.md`, `companies.csv` (every company on every list, with the reason if it could not be held), `corrections.csv` and `rebuilds.csv`. Exit code 0 = every check passes.

## What is built
| Part | Module | Notes |
|---|---|---|
| Download | `rpp.data.bquant.stocks`, `.parts` | Members of six indices at 88 quarter ends; monthly market value of all 6,741 companies; history of the 4,732 that reached EUR 1bn on a list date (all Athens companies are kept) |
| Reduction in BQuant | `reduce_rows` | Daily returns and prices keep the last value of each week unchanged; traded value becomes a monthly average with its number of days. This departs from "store what Bloomberg returned": the daily series would be about five times bigger. The rule and the number of rows received are in the manifest |
| Ingest | `rpp.data.ingest.stocks` | Run kind `ingest-stocks`, separate from the ETF tables. The newest bundle is used on its own |
| Who could be held | `rpp.universe.stocks.eligible`, `config/universe/stocks.yaml` | One row per list date and company, with a reason |
| Weekly EUR returns | `rpp.universe.stocks.returns` | Three correction rules, below; stored data are never changed |
| Report | `rpp.universe.stocks.report` | Rebuilt indices, companies per year, corrections |

## Result on bundle bq-20261224T094953Z-9a1a2359
Accepted: 0 critical, 9 warnings. Rebuilt indices (all members by size, renewed each quarter) against the published ones, weekly, 2005 to 2026, in EUR:

| Check | Rebuilt | Published | Gap | Tracking error | Correlation |
|---|---:|---:|---:|---:|---:|
| S&P 500 | 11.89% | 11.16% | +0.73% | 0.42% | 0.9997 |
| STOXX Europe 600 against MSCI Europe | 7.87% | 7.09% | +0.78% | 1.15% | 0.9979 |
| Topix against MSCI Japan | 7.27% | 6.62% | +0.65% | 3.27% | 0.9833 |
| All that could be held, against MSCI World | 10.09% | 9.67% | +0.42% | 1.31% | 0.9968 |

The published indices are after dividend tax and weight only freely traded shares; the rebuilt ones are before tax and weight all shares. That explains a positive gap; its size was not split into causes. The limits in the report were set after seeing these numbers, so for this bundle they are a description, not a test passed blind.

**What leaving out companies that disappeared would do:** equal amounts in every company that could be held return 9.37% a year with the lists of the time, and 11.38% with only the companies on the latest list.

## Correction rules
1. **Split error** (5 weeks in companies that could be held): the total return cannot be right given the price return. The price return is used. Example: SCOR, 2007-01-05, -90% although the price rose 1%.
2. **Reversal** (8): a move by more than a factor of 2.7 that is undone the next week. Both weeks get half of what remains. Mostly wrong prices around Greek and Italian bank recapitalisations. At least one is real (GameStop, January 2021), when the company was in none of the indices.
3. **Worthless** (23): prices that end during a collapse while the share is an index member. Bloomberg's last exchange price is from before the total loss (Lehman Brothers USD 3.65). The next week is -100%. Bear Stearns is excepted in the rules file, because JPMorgan paid USD 10 a share.

## Assumptions, for PK to confirm or change
- **Six regional lists instead of MSCI World** (S&P 500, S&P/TSX, STOXX Europe 600, Topix, S&P/ASX 200, Athens General): PK's Bloomberg access does not return members of MSCI World, the Hang Seng or the Straits Times index. Hong Kong, Singapore, Israel and New Zealand are missing.
- **Traded value floor EUR 4m a day:** 500 times EUR 8,000, which is 20% of EUR 400,000 spread over 10 companies.
- **One share class per company**, the most traded.
- **Worthless rule:** no recovery value is counted, and suspended shares such as Evraz (2022) count as lost.
- **Country and sector are today's values.** They exclude nobody at present, because the only country rule is for Hong Kong's index.
- A company listed in a developed market with business elsewhere (for example Antofagasta in London) counts as developed.

## Not covered
- Company accounts (quality and dividend-growth reference sleeves of step 5.8) need another, smaller download. A probe showed that Bloomberg's `as_of_date` gives the figure and revision known on that date.
- Dividends are not stored one by one; total return minus price return gives them, which is enough to estimate dividend tax.
- 776 of the list entries have no market value (0.3%), so those companies cannot be chosen.
