# Step 5.7, part 1: bond share, bond mix and rebalancing rule

```bash
uv run rpp study ./workspace      # about 5 minutes; saves one immutable run, prints the report
```

| Part | Where |
|---|---|
| Candidates and how they are judged, **fixed before the results** | `config/research/step-5.7a.yaml` |
| Runs, trial log, tables, report | `src/rpp/research/study.py` |
| Paired block bootstrap and the M2-07 reading | `src/rpp/research/bootstrap.py` |
| Checks in another month (`offset_months`) | `src/rpp/portfolio/definitions.py`, `backtest/policy.py` |

## What it compares
- **Bond share:** 0 to 50%, split 20/8 as in P0. No verdict: this is the client's risk decision (M2-01).
- **Bond mix:** twelve mixes for the 28 points of bonds, shares unchanged.
- **Rebalancing:** the grid of Phase 2 §4.4 on P0's weights, under all four tax scenarios, plus four rules with money paid in or taken out each month.
- **Choice of month:** the calendar rules started in every possible month, to see how much is luck.

Both periods (2015 and 2005 onward), one common start per period, same costs and tax as step 5.6.

## How a candidate is judged
Monthly real returns of candidate and control are drawn in the same blocks (12 months on average, 5,000 draws; 6 and 24 as a check). Growth and volatility give the real wealth after 20 years: its median and 5th percentile. The full rules are at the top of the study file. In short, the control stays unless a candidate gains at least EUR 20,000 in the median, beyond the noise, without a worse 5th percentile, from 2015, and 2005 does not contradict it.

This is a preview. The binding test uses the simulated paths of step 5.10.

## Checks
- **By hand:** year-20 figures, block lengths, all verdicts and decisions (`tests/test_study.py`).
- **Coverage:** over 200 made-up histories without a real difference, the 90% interval holds the truth 86% of the time. It is slightly too narrow, so a result close to its edge is not evidence.
- **Trial log:** every setting is run once and has an id made from its settings, the data and the configuration (`tables/trials.csv`).

## Assumptions
1. Year-20 wealth is read as lognormal with independent months. Blocks are used only for the interval.
2. The returns of the single bond types were known before the mixes were chosen. The mixes had not been run.
3. Cash flows are fixed amounts, not indexed: EUR 1,000 in, or EUR 1,333 out (4% a year of the first EUR 400,000).
4. The euro corporate bond fund (EUN5) pays out. As in step 5.6 it is treated as reinvesting, so the tax on its income is not in the scenarios.
5. Costs, spreads and proxies as in step 5.6. The hedged US corporate fund is real only from 2021 and the hedged Treasury fund from 2020; before that they are indices.

## Not covered
- Rebalancing one sleeve only, or only the ETF/share split: needs the share sleeve (step 5.8).
- Tax-aware choice of lots. The optimisers and the overfitting diagnostics are in `docs/step-5.7b.md`.
- How often withdrawals fall short of the floor (M2-07): needs the paths of step 5.10.
