# Step 5.7, part 2: weights chosen by risk

```bash
uv run rpp study ./workspace --study config/research/step-5.7b.yaml      # about 4 minutes
```

| Part | Where |
|---|---|
| Methods and how they are judged, **fixed before the results** | `config/research/step-5.7b.yaml` |
| Risk estimates and scenarios | `src/rpp/construction/risk_models/estimates.py` |
| Optimiser, limits, fallbacks | `src/rpp/construction/methods/optimise.py` |
| Runs, tables, report | `src/rpp/research/methods.py` |
| Deflated Sharpe Ratio, Probability of Backtest Overfitting | `src/rpp/research/overfit.py` |
| New targets at each check (`schedule`) | `src/rpp/backtest/engine.py`, `policy.py` |

## What it compares
Two choices, crossed: a static or a conditional risk estimate, and the lowest variance or the lowest expected shortfall (ES). Equal weights and P0 are the yardsticks. Every method holds 72% shares and 28% bonds, in the same funds, with 2 to 40% per fund.

At the start and every quarter a method sees only the weeks that ended before that quarter. The ledger trades at the quarter's first common trading day, with the costs and tax of step 5.6.

## Checks
- **By hand:** a two-fund minimum variance and the shortfall. No point of a grid beats the optimiser.
- **Same inputs for both goals:** the ES scenarios have exactly the covariance the variance goal uses.
- **No look-ahead:** halving all prices from 2024 leaves every earlier weight unchanged.
- **Limits:** the order in which they are relaxed, and a solver answer that breaks a limit is refused.
- **Diagnostics:** on made-up returns without skill the best trial is called luck, and real skill is recognised.
- **Second calculation outside the package's code:** own estimators, other solvers (SLSQP, HiGHS), no ledger or costs. All 352 optimised sets of weights agree within 0.004 percentage points. Returns are 0.03 to 0.11 points a year above the platform's; the ones that trade more differ more, as costs should.

## Assumptions
1. The funds left out, the half-lives, three factors and the half-and-half average are in the study file with their reasons. They were not tuned.
2. Weeks run from Friday to Friday, at closing prices from different time zones.
3. The Deflated Sharpe Ratio counts similar trials as separate ones. The review checked this on made-up trials as alike as these: 5 to 6% false alarms where 5% are expected. It is reported for P0, which was not chosen from the trials.
4. Year-20 wealth is read as in part 1. Its 90% interval holds the truth about 86% of the time.
5. The order "plan first, results later" is stated by the author: both were local commits. The report shows the SHA-256 of the study file.

6. **Funds are chosen with today's scores**, not with those of the past. The review tried data cut at April 2012: another Europe fund came first and one weight moved by 0.8 points.

## Not covered
Risk parity, maximum diversification, hierarchical risk parity, a volatility target and the hedging study come in part 3 (`docs/step-5.7c.md`). Return forecasts are not used anywhere.
