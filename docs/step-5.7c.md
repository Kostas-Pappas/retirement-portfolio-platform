# Step 5.7, part 3: spreading methods, volatility target, currency hedging

```bash
uv run rpp study ./workspace --study config/research/step-5.7c-methods.yaml     # about 3 minutes
uv run rpp study ./workspace --study config/research/step-5.7c-overlays.yaml    # about 1 minute
```

| Part | Where |
|---|---|
| Plans and how they are judged, **fixed before the results** | `config/research/step-5.7c-methods.yaml`, `step-5.7c-overlays.yaml` |
| Risk parity, maximum diversification, hierarchical risk parity (HRP) | `src/rpp/construction/methods/spread.py` |
| Lowest semivariance | `src/rpp/construction/methods/optimise.py` |
| Volatility target, synthetic dollar hedge, their report | `src/rpp/research/overlays.py` |
| A rebalancing threshold looks at the newest scheduled targets | `src/rpp/backtest/policy.py` |

The SHA-256 of both plans was sent to the review thread before the first run. The overlays plan was changed once before that run, after the reviewer questioned the hedge cost and the shortlist rule. The reports show the hashes.

## How each part is judged
- **Spreading methods and semivariance:** against static minimum variance and against P0, as in part 2.
- **Volatility target:** against two fixed mixes of P0 and money market, one with the same average share of P0 and one with the same volatility. Only the timing counts, not the lower risk.
- **Hedging:** against P0. The hedge is synthetic: rolled daily at overnight rates, less 0.45% a year of the hedged amount. The hedging policy is a decision for PK (C-05).

## Checks
- **By hand:** maximum diversification, HRP, semivariance, the move to the limits. Risk parity: equal parts of the variance.
- **Hedge:** a fully hedged dollar cash account earns exactly the euro rate.
- **No look-ahead:** volatility uses weeks before the month; the dollar share uses only fund holdings already published.
- **Second calculation outside the package's code** (no ledger, no costs): 440 optimised sets of weights agree within 0.003 percentage points; the share in P0 of the volatility target is identical. Yearly returns differ by up to 0.09 points, also with the hedge rolled monthly instead of daily.

## Assumptions
1. The volatility target (10%), its half-life (13 weeks) and threshold (3 points) were set beforehand and not tuned.
2. Before the first holdings known (January 2016) the dollar part of the MSCI World fund is taken as 50%.
3. The hedge ratio is held constant every day. Prices of the fund and of EUR/USD are taken at different times of the day.
4. The hedge cost covers what overnight rates leave out of forward prices, measured on US Treasuries.
5. P0 starts on 2 January 2015 in the overlays report and on 5 January in the methods report, because the funds involved trade on different days.

## Not covered
Methods that need return forecasts (Black-Litterman, forward-looking mean-variance) wait for the forecasts of step 5.10. Hedging of other currencies and of the emerging-market fund is not tested.
