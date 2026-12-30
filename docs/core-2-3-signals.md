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
