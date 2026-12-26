# Step 5.11: spending from the portfolio

How long does the money last, how much can be spent, which spending rule and portfolio suit that, and does a part in individual shares help? E-09, M2-07, D5-27, D5-33. Plan: `config/research/step-5.11-spending.yaml`.

## How to run it
```bash
uv run rpp study C:\rpp-ws --study config/research/step-5.11-spending.yaml     # about 30 minutes, 4 GB of memory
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
Not run yet: the plan is with the independent reviewer.

## Assumptions and limits
- The client's needs are not known. EUR 16,000 a year, a need of 70% and 30 years are ASSUMED, not agreed. The verdict follows the frozen wording of M2-07; it is given for 20 and 25 years too.
- The price level of a month is known on the day of the payment; in reality it is published about two weeks after the month ends.
- Costs are a share of the traded amount and gains tax uses the average cost; the ledger is not used.
- The limits of step 5.10 hold here too: the paths know nothing worse than the assumptions, the blocks only our own months since 2000.
