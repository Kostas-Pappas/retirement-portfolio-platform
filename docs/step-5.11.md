# Step 5.11: spending from the portfolio

How long does the money last, how much can be spent, which spending rule and portfolio suit that, and does a part in individual shares help? E-09, M2-07, D5-27, D5-33. Plan: `config/research/step-5.11-spending.yaml`.

## How to run it
```bash
uv run rpp study C:\rpp-ws --study config/research/step-5.11-spending.yaml     # about 50 minutes on 4 cores, 4 GB of memory
```
The workspace needs an ETF bundle. Market paths, charges and assumptions are those of step 5.10, 35 years long.

## What is built
| Part | Module |
|---|---|
| Rules (fixed, percentage, guardrails), the need, payments month by month, cash reserve, gains tax | `rpp.simulation.spending` |
| Target calculator: largest amount, earliest start, amount to pay in, constant return needed; the portfolio with the smallest shortfall is worked out in the study | `rpp.simulation.spending` |
| Study and report | `rpp.research.spending` |

Two ways to follow the money: one growth series when nothing is taxed and there is no cash reserve (exact, because payments in proportion leave the mix alone), and every holding on its own otherwise. A test compares them. For a fixed amount the largest spending is worked out directly on each path; a test pays it out and sees that it just lasts.

## Result
Run on 2026-12-26 on plan version 2, SHA-256 `7431465e…3c20`, assumptions `a2e0beff…274c`, paths of the step 5.10 file `e19f1579…6dc8`: 886 of 886 checks pass. A second calculation with other code and other random numbers agrees (P0, fixed, 30 years: 29.4 and 28.5% against 28.9%). The reviewer's own run of the same program gives identical tables, and their own code gives the same verdicts.

**Nothing is selected, and this is not the client's plan.** The requirements plan 20 years of growth first and spending only after that, as an option. Here spending starts today from EUR 400,000, as a test of what the money can carry.

The figures below are the middle regional case with fat tails, EUR 16,000 a year (4%), need 70%, unless something else is said. Amount, need and horizon are assumed, not agreed with the client.

Chance of not being able to pay the need, P0 (in brackets: blocks of our own history):

| Rule | 20 years | 25 years | 30 years | 35 years |
|---|---:|---:|---:|---:|
| Fixed real amount | 7% (10%) | 18% (20%) | 29% (29%) | 38% (38%) |
| Guardrails | 1% (2%) | 4% (7%) | 10% (13%) | 17% (20%) |

| 30 years | Fixed amount: miss | Guardrails: miss | Fixed: left in the middle, EUR | Largest fixed amount, 90% / 95% |
|---|---:|---:|---:|---:|
| 40% shares | 26.5% | 3.4% | 108,000 | 13,700 / 12,500 |
| 50% shares | 27.1% | 5.7% | 137,000 | 13,200 / 11,800 |
| 60% shares | 27.9% | 8.0% | 163,000 | 12,600 / 11,200 |
| P0, 72% shares | 28.9% | 10.4% | 190,000 | 11,900 / 10,300 |
| 90% shares | 30.7% | 14.5% | 221,000 | 10,700 / 8,800 |
| 50% rising to 72% | 27.6% | 7.7% | 167,000 | 12,700 / 11,300 |
| 40% rising to 80% | 27.3% | 7.6% | 160,000 | 12,800 / 11,300 |

* **The spending rule matters more than the portfolio.** Guardrails bring P0 from 29% to 10%. The price: spending under the start in half of all years, in the middle path down to the need of EUR 11,200 at some point, EUR 14,300 a year on average.
* **A percentage of the balance never runs out but misses the need on 66% of the paths**: a positive balance is not success.
* **M2-07 at 30 years.** Fixed amount: only 40% shares pass in all three regional cases; 50% shares and 40% rising to 80% pass in one. The 5th percentile of wealth is zero for both sides there, so that condition does not bind and the pass rests on misses and missed euros. At 20 and 25 years also 50% shares and both rising glide paths pass in all three, at 25 years 60% shares as well. Guardrails, 30 years: 40, 50 and 60% shares, both rising paths and 72% falling to 40% pass in all three. Guardrails at 20 years: not attainable, P0 misses on fewer than 2% of the paths.
* **Fewer shares are safer only up to about 30 years.** At 35 years 40% shares fail more often than P0 (43% against 38%, fixed amount), and in the financial-repression scenario already at 30 years (64% against 52%).
* **A cash bucket did not help**: 10% cash spent first gives 29.3% against 28.9%.
* **The first ten years decide.** In the worst fifth of the paths by return of the first ten years the fixed amount fails on 87%, in the best fifth on 0.5%. That return alone goes with 75% of the differences in the largest amount.
* **Individual shares without skill never pass**, in no regional case, horizon, number of companies or method. A 20% part raises the chance of a miss by 0.7 to 1.2 points at 30 years. To pass, a 20% part needs about 1.2 to 1.4% a year of extra return before costs with a fixed amount (tested: +1% fails, +2% passes; only 20 companies are confirmed with blocks of our own history, 10, 15 and 30 were not tested that way) and 1.7 to 2.3% with guardrails; a 5% part passes at none of the returns tested.
* **The tax case matters** (30 years, fixed amount). If UCITS funds are taxed on gains (`TAX-UCITS-DENIED`), 50% shares miss more often than P0 (34.6% against 34.1%) and a 20% stock part no longer misses more often (33.9%, a difference within the noise). It still fails the hurdle. The tax adviser has confirmed neither case.

## Hurdle for a stock share (binding, M2-07)
Extra return a year before costs with a fixed amount, three regional cases, 10 to 30 companies:

| Share | as many misses as P0, 30 years | hurdle reached, 25 years | hurdle reached, 30 years |
|---:|---:|---:|---:|
| 5% | 0.2 to 0.3% | not reached | not reached |
| 10% | 0.2 to 0.4% | 2.3 to 2.6% or not reached | 1.8 to 2.3% |
| 15% | 0.3 to 0.5% | 1.7 to 2.3% | 1.4 to 1.7% |
| 20% | 0.3 to 0.5% | 1.4 to 1.9% | 1.2 to 1.4% |

## Assumptions and limits
- The client's needs are not known. EUR 16,000 a year, a need of 70% and 30 years are ASSUMED, not agreed. The verdict follows the frozen wording of M2-07; it is given for 20 and 25 years too.
- The price level of a month is known on the day of the payment; in reality it is published about two weeks after the month ends.
- Costs are a share of the traded amount and gains tax uses the average cost; the ledger is not used.
- The limits of step 5.10 hold here too: the paths know nothing worse than the assumptions, the blocks only our own months since 2000.
