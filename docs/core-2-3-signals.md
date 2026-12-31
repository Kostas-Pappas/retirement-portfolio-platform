# Core signals, parts 2 and 3: history before 2001, and risk-on/risk-off

```bash
uv run rpp long-history rpp-core-signals.zip JSTdatasetR6.dta <new folder>
uv run rpp study ./workspace --study config/research/core-3-stress.yaml --signals rpp-core-signals.zip
```

| Part | Where |
|---|---|
| Plans, **fixed before the results** | `config/research/core-2-long-history.yaml`, `core-3-stress.yaml` |
| Monthly model without a ledger, for 1971-2000 and 1929-1970 | `src/rpp/research/long_history.py` |
| Stress signal, first cut in each fall | `src/rpp/research/signals.py` |

The market data is licensed and not in the repository. Reports record the hashes of the files used.
`JSTdatasetR6.dta` is the Jordà-Schularick-Taylor database (macrohistory.net, non-commercial licence).

## Result
Both plans were cleared by the review thread before their single run (code 113f26f); the reviewer's own runs gave
the same tables. By the fixed rules P0 stays for every rule. This selects nothing.

- **Before 2001:** no rule gets a label in both periods. Trend and "Protect, then buy the dip" protect better
  in 1971-2000 only: not settled, not disproved. Buying the dip earns nothing in either period.
- **Risk-on/risk-off:** no label in any period. From 2015 both stress rules grow less than P0, with the whole
  90% interval below zero.

## Limits
- Each early period is mostly one long fall (1929-45, 1973-80).
- 62 months of German bond prices are filled in evenly, so bonds look calmer than they were before 1988.
- The dividend of a year is spread over its months, so the US signal knows a little of the current year. With
  last year's dividend one month of 504 changes for the dip rules and none for Trend (checked by the reviewer).
- In the fall of 2000-03 Trend has no signal before October 2000, because the share history starts in December 1999.
- The macrohistory.net licence is for non-commercial use.
