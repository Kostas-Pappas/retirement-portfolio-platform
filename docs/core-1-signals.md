# Core signals, part 1: trend and buying the dip

```bash
uv run rpp study ./workspace --study config/research/core-1-signals.yaml     # about 4 minutes
```

| Part | Where |
|---|---|
| Rules, periods and how they are judged, **fixed before the results** | `config/research/core-1-signals.yaml` |
| Rules, limit of five adjustments a year, comparisons, report | `src/rpp/research/signals.py` |
| Trades only when new target weights become known (`Check.SCHEDULE`) | `src/rpp/backtest/policy.py` |
| Average of the worst 12-month returns, on paired blocks | `src/rpp/research/bootstrap.py` |

The plan (version 2, SHA-256 `5c3421b1`) was checked by the review thread before the first run, which
used bundle `d23eb98b`. The reviewer repeated the run with the same tables.

## Result
By the fixed rules P0 stays for all four. This selects nothing and rules nothing out for good.

- **Trend** fails from 2015. From 2001 its worst fall was 27% against 39% for P0.
- **Buy the dip** mostly adds risk: ahead from 2015, behind the same average weights from 2005 and 2001.

## Chosen after the results
The fixed mix "same average weights" has the rule's average weights as its January target and then
drifts to more shares, so it is a little too hard on the rules. The report has a second mix that holds
these weights on average. With it "Buy the dip" passes from 2015, but not from 2005 or 2001, so no
outcome changes.

## Limits
- Sizes, months and falls are assumptions from the scope proposal, not approved by PK.
- Since 2001 there were only three large falls and one fast one. The periods overlap.
- Between August 2000 and March 2013 shares made no new month-end high: that is one long dip.
- Before the funds existed, indices with a fitted yearly drag stand in.
