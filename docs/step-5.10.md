# Step 5.10, part 2: 20 years ahead

How do portfolios with 40 to 90% shares, cash reserves and glide paths do, and does a part in individual shares add enough? Assumptions: `docs/step-5.10-assumptions.md`. Plan, registered before the run: `config/research/step-5.10-simulation.yaml`, version 2. Decisions: D5-19 (b), D5-24, D5-27 to D5-29.

## How to run it
```bash
uv run rpp study C:\rpp-ws --study config/research/step-5.10-simulation.yaml     # about 12 minutes
```
The workspace needs an ETF bundle. The run stops unless the assumptions file is frozen.

## What is built
| Part | Module |
|---|---|
| Assumptions and all conversions | `rpp.simulation.assumptions` |
| Monthly market paths: normal, fat tails, own history in blocks, stressed correlations | `rpp.simulation.generator` |
| Portfolios on the paths: quarterly rebalancing, glide paths, charges, taxes, figures | `rpp.simulation.policies` |
| Study and report | `rpp.research.simulation` |

Common random numbers: every portfolio and case sees the same surprises. The averages are drawn once per path. Checks compare the paths with the assumptions (542, all pass).

## Result (assumptions a2e0beff, plan e19f1579, bundle d23eb98b)
Euros of today after 20 years, from EUR 400,000, no payments in or out, after fund costs, dividend tax and trading. Middle regional case; it is not the expected result.

| Portfolio | Median | 5th percentile, fat tails / blocks | Real loss, fat tails / blocks |
|---|---:|---:|---:|
| 40% shares | 648,000 | 361,000 / 338,000 | 9% / 10% |
| 50% shares | 678,000 | 336,000 / 307,000 | 11% / 13% |
| 60% shares | 704,000 | 310,000 / 276,000 | 13% / 15% |
| P0, 72% shares | 734,000 | 280,000 / 239,000 | 15% / 17% |
| 80% shares | 751,000 | 260,000 / 216,000 | 16% / 19% |
| 90% shares | 772,000 | 235,000 / 189,000 | 18% / 21% |

* **The part in shares decides.** Bond mix, cash taken from bonds and 10% gold change much less. The three bond mixes with more US Treasuries move the median by EUR 3,000 to 7,000 and the 5th percentile by about 1,000; they were given the same return as P0's bonds, so this is partly an input.
* **Individual shares without extra return fail in all 48 combinations.** 20% in 20 companies ends EUR 6,000 behind P0 in the middle and 5,500 at the 5th percentile. +1% a year never passes; +2% passes from a share of 10%, in all three regional cases. The blocks confirm it for 20 companies; other numbers of companies have no second method.
* **The harder cases ask for more.** For the median alone to gain EUR 20,000, 20% in 20 companies needs about 1.1% a year (repression), 1.2% (low returns), 1.3% (stagflation) or 1.75% (lost decade). With a 10% part even +3% is not enough in a lost decade.
* **A lost decade hurts more than anything else here:** 63% of P0's paths end with a real loss (stagflation 43%, repression 33%, low returns 36%).
* If the tax exemption of funds is denied, P0's median falls to EUR 661,000. Then 20% in 20 companies at zero extra return is EUR 7,700 ahead in the middle (interval 3,700 to 11,500) and 5,000 behind at the 5th percentile: still a fail, but with another sign.

## Limits
- P0 lost 28% in real terms in 2008. With fat tails almost no simulated year is as bad; with blocks 1 in 100 is. One such year fell in the 21 we have. Read the risk with the blocks, and even those may be too mild.
- Over a whole year fat tails are no harsher than the normal method: P0's worst year on the median path is -22% in both, -30% with blocks.
- The check of median growth does not cover the blocks (21 of 28 sets of paths). A check of their average growth is to be added.
- The blocks repeat our own months from 2000. They cannot show anything that did not happen since then.
- Medians differ between methods (762,000 with blocks) because history's monthly losses are larger than its gains: with the same average the middle path is then higher.
- Shares do not make up for lasting inflation in any case. This is harsh over 20 years.
- The intervals cover the randomness of the paths, not doubt about the assumptions.
- Spending is not in here. Cash reserves and glide paths can only be judged with it (step 5.11).
- The fourth bond mix of step 5.7, with 1-3 year euro bonds, was not tested (D5-29).
- Costs are a share of the traded amount and gains tax uses the average cost; the ledger is not used.

A second, separately written calculation with its own random numbers gives the same figures for P0, 50%, 90% and the part in individual shares. The independent reviewer ran the study on 953c72b and got identical tables.
