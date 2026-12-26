# Step 5.8: random stock portfolios

Phase 2 §3.2 to 3.4, Phase 4 §3 row 5.8. The question: how much risk does a 20% stock part of 10, 15, 20 or 30 companies add when the picks have no skill? It cannot show whether the client's own picks will do better or worse than chance.

## How to run it
In a workspace that holds an ETF bundle and the stock bundle of step 5.4b (about 7 minutes, 3 GB of memory):
```bash
uv run rpp study C:\rpp-ws --study config/research/step-5.8-random-stocks.yaml
```
Exit code 1 means that a check failed and the results must not be used.

The study file was written before any run and registered with the review thread. Version 2 (SHA-256 `5e97a2d3…1000e`) has the reviewer's changes to version 1; no setting or limit changed.

## What is built
| Part | Module | Notes |
|---|---|---|
| Weekly program | `rpp.backtest.sleeves` | Follows 10,000 portfolios at once: draws, holding and replacement rule, quarterly rebalancing, IBKR fees, share taxes, dividend tax |
| Study and report | `rpp.research.sleeves` | Zero alpha and as happened, P0-RM, E-10, hurdle alpha for intuition, sensitivities, largest companies as a yardstick |
| Dividends | `weekly_payouts` in `rpp.universe.stocks.returns` | Total less price return |

Tests: one sleeve is worked out step by step with the ledger's own fee functions and must agree; later prices must not change earlier draws or values; the average of many draws must earn its expected return.

## Result (bundles d23eb98b and 9a1a2359, all 24 checks pass)
Zero alpha, equal amounts, after costs and dividend tax. Bands are the 10th to 90th percentile of 10,000 draws. Real wealth at the end, from EUR 400,000:

| 2015-01 to 2026-12 | P0 | 10 companies | 15 | 20 | 30 |
|---|---:|---:|---:|---:|---:|
| Middle result, EUR | 767,000 | 761,000 | 762,000 | 762,000 | 762,000 |
| Range, EUR thousand | | 707 to 821 | 717 to 811 | 723 to 804 | 730 to 796 |
| Volatility (middle) | 10.5% | 10.6% | 10.6% | 10.6% | 10.5% |
| Sleeve's share of equity risk (27.8% of equity capital) | | 30% | 30% | 29% | 29% |
| Tracking error of the sleeve against the index | | 8.8% | 7.2% | 6.2% | 5.1% |
| Ends more than EUR 50,000 behind P0 | | 15% | 10% | 7% | 4% |

From 2005 (P0: EUR 1,270,000) the picture is the same; the ranges are 1,133 to 1,392 thousand with 10 companies and 1,186 to 1,337 with 30.

* **Portfolio risk hardly changes.** Volatility, worst fall and monthly shortfall of the middle portfolio are within 0.1 to 0.2 points of P0. Phase 2 expected the sleeve's share of equity risk to be well above its share of capital; it is about 1 to 2 points above.
* **What the number of companies changes is luck.** From 10 to 30 the range of results narrows by about 40%. The middle result does not move.
* **Weights by market value undo part of the spreading.** One or two giants dominate: 30 companies weighted by size have about the tracking error of 10 to 15 in equal amounts.
* **As happened, random picks lagged.** The middle portfolio ended about EUR 33,000 behind P0 from 2015 and EUR 31,000 to 34,000 from 2005. The likely reason: equal picks hold fewer of the very large US companies that led the index; the ten largest companies, as a yardstick, ended ahead. This is a tilt of the period, not skill.
* **Hurdle alpha, for intuition only:** with the tracking error as happened, equal amounts, from 2015: 0.9% a year for 10 companies, 0.8% for 15, 0.7% for 20, 0.6% for 30. The hurdle that counts is the one on the shortfall measure (step 5.11).
* Costs of trading the shares: about 0.13% of the sleeve a year. Holding rule, drift, larger companies and double costs change little.

The study was repeated on 2026-12-26 after the corrections of step 5.4b (shares that became worthless, companies with two listings, returns across gaps). Same plan. The middle results moved by up to: equal amounts, zero alpha EUR 300 from 2015 and 1,000 from 2005; equal amounts, as happened 1,600; weights by size 2,700; the other settings tested 3,000. No conclusion changed. The figures above are those of the repeat.

## Assumptions and limits
- One past. The percentages count draws, they are not chances for the future.
- Half the bid-ask spread 5 basis points and conversion 3 basis points per trade: ASSUMPTIONS. European fees are used for Canada, Japan and Australia.
- Fractions of shares. With 30 companies (about EUR 2,700 each) Tokyo's lots of 100 would rule out some.
- "Removed from the universe" is read as leaving the index. On average 3% (from 2005: 4%) of the companies held are below the size floor, at worst 8% (21%).
- P0-RM is matched on realised volatility per draw, in this study only; M2-02's match on expected volatility stays for steps 5.10 and 5.11.
- Countries for dividend tax are today's.
- Spin-offs and capital repayments are taxed like dividends (about 0.01 points a year here). This must not be carried over to the client's own list, where each event has to be looked at.

## Not covered
Sleeves matched to the client's list (D-08, not received); quality and dividend-growth sleeves (company accounts not downloaded); the shortfall measure (steps 5.10 and 5.11).
