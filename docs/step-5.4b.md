# Step 5.4b: past index members and stock history

Phase 4 §3 row 5.4, stock half (D5-11), needed by step 5.8. Decisions used: D-03 (developed markets and Athens, no single stocks from emerging markets, EUR 2bn market value, traded value at least 500 times the position), D-06 (point-in-time members including delisted companies), D-02 (at least 10 companies).

## How to run it
1. **BQuant (read-only on Bloomberg):** `rpp.data.bquant.stocks.run_stock_download` with `config/bquant/stock-universe.yaml`. It took 37 minutes on 2026-12-24 (2,151 queries, 78 MB, handed over in 4 zip parts). An interrupted download continues when it is run again.
2. **Offline, on any Windows or Linux PC**, in a workspace that also holds an ETF bundle (its published indices are used to check the stocks):
```bash
uv run rpp ingest C:\rpp-ws part1of4.zip part2of4.zip part3of4.zip part4of4.zip
uv run rpp stock-report C:\rpp-ws C:\rpp-stocks     # a new, empty folder
```
`stock-report` writes `stock_report.md`, `companies.csv` (every company on every list, with the reason if it could not be held), `corrections.csv`, `rebuilds.csv` and `ended.csv` (every company whose prices end while it is an index member, and whether it counts as paid out or lost). Exit code 0 = every check passes.

## What is built
| Part | Module | Notes |
|---|---|---|
| Download | `rpp.data.bquant.stocks`, `.parts` | Members of six indices at 88 quarter ends; monthly market value of all 6,741 companies; history of the 4,732 that reached EUR 1bn on a list date (all Athens companies are kept) |
| Reduction in BQuant | `reduce_rows` | Daily returns and prices keep the last value of each week unchanged; traded value becomes a monthly average with its number of days. This departs from "store what Bloomberg returned": the daily series would be about five times bigger. The rule and the number of rows received are in the manifest |
| Ingest | `rpp.data.ingest.stocks` | Run kind `ingest-stocks`, separate from the ETF tables. The bundle downloaded last is used on its own. It is blocked when more than 1% of the companies the downloader asked for have no return, no price or no market value at all, or when a list has less than 90% of its companies with a price near its date |
| Who could be held | `rpp.universe.stocks.eligible`, `config/universe/stocks.yaml` | One row per list date and company, with a reason |
| Weekly EUR returns | `rpp.universe.stocks.returns` | Three correction rules, below; stored data are never changed |
| Report | `rpp.universe.stocks.report` | Rebuilt indices, companies per year, corrections |

## Result on bundle bq-20261224T094953Z-9a1a2359
Accepted: 0 critical, 9 warnings. Rebuilt indices (all members by size, renewed each quarter) against the published ones, weekly, 2005 to 2026, in EUR:

| Check | Rebuilt | Published | Gap | Tracking error | Correlation |
|---|---:|---:|---:|---:|---:|
| S&P 500 | 11.89% | 11.16% | +0.73% | 0.42% | 0.9997 |
| STOXX Europe 600 against MSCI Europe | 7.82% | 7.09% | +0.73% | 1.15% | 0.9979 |
| Topix against MSCI Japan | 7.27% | 6.62% | +0.65% | 3.27% | 0.9833 |
| All that could be held, against MSCI World | 10.06% | 9.67% | +0.39% | 1.29% | 0.9970 |

The published indices are after dividend tax and weight only freely traded shares; the rebuilt ones are before tax and weight all shares. That explains a positive gap; its size was not split into causes. The limits in the report were set after seeing these numbers, so for this bundle they are a description, not a test passed blind.

**What leaving out companies that disappeared would do:** equal amounts in every company that could be held return 9.34% a year with the lists of the time, and 11.36% with only the companies on the latest list. Of these 2.0 points, 1.3 come from companies whose prices ended (10.66% without them) and 0.7 from living companies that are no longer on the list.

## Correction rules
1. **Split error** (5 weeks in companies that could be held): the total return cannot be right given the price return. The price return is used. Example: SCOR, 2007-01-05, -90% although the price rose 1%.
2. **Reversal** (8): a move by more than a factor of 2.7 that is undone the next week. Both weeks get half of what remains. Mostly wrong prices around Greek and Italian bank recapitalisations. Some look real: GameStop in January 2021 (then in none of the indices), GGP and Fannie Mae in November 2008, Petroplus in January 2012. The effect is small. The rule looks one week ahead, so corrected returns must not feed a signal on that date.
3. **Worthless** (29 in companies that could be held at some time): prices that end during a collapse while the share is an index member. Bloomberg's last exchange price is from before the total loss (Lehman Brothers USD 3.65). The next week is -100%. Three are excepted in the rules file, because holders were paid (Bear Stearns, Gloucester Coal, Nichi-Iko).
   Six more are listed there as `total_loss`, because trading stopped before the price had halved: Kaupthing, Landsbanki, Northern Rock, Sino-Forest, AVZ Minerals and Signature Bank. A lower limit is no substitute: Raytheon fell 49% in a merger. They were found by reading all shares whose prices ended (review of PR 16), so read `ended.csv` again after every download.

A ticker used again after more than a year is a new listing: no return is taken across the gap (16 cases, for example Sony Financial in 2025).

## Assumptions, for PK to confirm or change
- **Six regional lists instead of MSCI World** (S&P 500, S&P/TSX, STOXX Europe 600, Topix, S&P/ASX 200, Athens General): PK's Bloomberg access does not return members of MSCI World, the Hang Seng or the Straits Times index. Hong Kong, Singapore, Israel and New Zealand are missing.
- **Traded value floor EUR 4m a day:** 500 times EUR 8,000, which is 20% of EUR 400,000 spread over 10 companies.
- **One share class per company**, the most traded. Two companies that are one business count once as well (`same_company` in the rules file: Rio Tinto, BHP, Unilever, RELX, Carnival, Royal Dutch and Shell, Telstra's partly paid shares, Thomson Reuters from April 2008), because Bloomberg gives both lines the size of the whole group. Holding companies with other owners stay separate (Heineken Holding, Christian Dior, Porsche SE, Power Financial). Coca-Cola Amatil also stays separate until it was bought in 2021: Bloomberg shows it under its buyer's name today.
- **Worthless rule:** no recovery value is counted, and suspended shares such as Evraz (2022) count as lost.
- **Country and sector are today's values.** They exclude nobody at present, because the only country rule is for Hong Kong's index.
- A company listed in a developed market with business elsewhere (for example Antofagasta in London) counts as developed.

## Not covered
- Company accounts (quality and dividend-growth reference sleeves of step 5.8) need another, smaller download. A probe showed that Bloomberg's `as_of_date` gives the figure and revision known on that date.
- Dividends are not stored one by one; total return minus price return gives them, which is enough to estimate dividend tax. It also contains spin-offs and capital paid back (Melrose, January 2016: 88%), which are not taxed as dividends, so the estimate is a little too high: weeks above 10% are 5% of all payouts.
- 776 of the list entries have no market value (0.3%), so those companies cannot be chosen.
- Traded value of US shares appears to cover the home exchange only, so the floor is stricter there than it looks.
