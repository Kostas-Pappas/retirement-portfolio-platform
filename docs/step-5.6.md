# Step 5.6: backtest, performance and risk figures, attribution

```bash
uv run rpp backtest ./workspace      # about 30 seconds; saves one immutable run, prints the report
```

| Part | Where |
|---|---|
| Portfolios, periods, rebalancing rule | `config/portfolios/reference.yaml` |
| Target weights, cash flows, cash for tax bills | `src/rpp/backtest/policy.py` |
| Running a portfolio on the block histories | `src/rpp/backtest/engine.py` |
| Returns, drawdowns, rolling and real returns | `src/rpp/analytics/performance.py` |
| Volatility, Sharpe, Sortino, VaR, expected shortfall | `src/rpp/analytics/risk.py` |
| Contributions to return and risk; E-10 figures | `src/rpp/analytics/attribution.py` |
| Look-through: names, countries, currencies | `src/rpp/analytics/exposure.py` |
| Report and checks | `src/rpp/backtest/report.py` |

## Portfolios
| | Weights | Role |
|---|---|---|
| P0 | 64% MSCI World (20 of them in place of the shares), 8% emerging, 20% euro government bonds, 8% US Treasuries hedged to EUR | Primary control. **The weights inside the ETF book are provisional** (D5-15); step 5.7 studies them |
| R1 | 100% MSCI World | Reference |
| R2 | 60% MSCI World, 40% global bonds hedged to EUR | Reference |

All start with EUR 400,000 and rebalance quarterly. Periods: 2015 onward (primary) and 2005 onward (robustness, partly on proxies).

## How it works
- Each block is held through its chosen fund, priced with the block history of step 5.4a. Before the fund existed that is an index or US ETF adjusted to it; `proxy_share` says how much.
- Trade sizes come from the previous close and are filled at the day's close plus half the spread. Fees are IBKR's.
- Between rebalances new cash goes to what is furthest below target. Withdrawals and tax bills are raised from what is furthest above.
- Every portfolio runs under all four tax scenarios. `after_sale_eur` also takes off the tax due if everything were sold.
- P0's MSCI World fund is one position with one set of tax lots. For reporting it is split between the two sleeves by target weight.

## Checks
- **By hand:** three funds over two years, with rebalancing, a tax bill paid by selling, and the tax on that sale (`tests/test_backtest.py`).
- **Independent libraries:** QuantStats (volatility, Sharpe, Sortino, drawdowns, normal VaR, monthly returns) and SciPy (shortfall, Cornish-Fisher, internal rate of return) in `tests/test_analytics.py`. They are test-only dependencies.
- **In every run:** return parts add up to the total; no unexplained gain; cash never negative; the model stays within 0.25% a year of the funds' real closes over the years they trade.

## Assumptions
1. Fractional units; trades under EUR 500 are skipped; settlement on the trade day.
2. Funds that pay out are treated as reinvesting (none of the funds in P0, R1 and R2 pays out).
3. Today's spreads for the whole history. The report repeats the 2005 runs with spreads 5 and 10 times wider in every year; even then the return falls by 0.04% a year or less. No interest on uninvested cash, which stays below EUR 500.
4. Volatility, Sharpe and Sortino use complete monthly returns, because the blocks' prices are struck at different hours. Cash is EONIA, then EUR STR.
5. Real values use the last published euro-area HICP.
6. The proxies' yearly adjustment was fitted on the funds' first years, so it uses later information.
7. Cornish-Fisher figures are left empty where the formula is not valid (often for daily returns).
8. Listed property counts as equity in the E-10 figures.

## Not covered
- **2000-02 replay:** some block indices have only monthly prices in 2000. It belongs to the stress scenarios (step 5.9).
- **P0-RM** (risk-matched control) needs an alternative portfolio with shares to match (step 5.8).
- **Rebalancing only one sleeve, or only the ETF/share split:** needs the share sleeve (step 5.8). The rebalancing comparison itself is in step 5.7.
- **Athens excess and sector exposure:** no Athens shares are held yet, and sectors are not in the downloaded data.
