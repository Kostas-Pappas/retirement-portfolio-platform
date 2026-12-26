# Step 5.9: crises and what-if shocks

E7, E-06, E-07, E-10, M2-02, D5-24. The question: what does a stock share of 5, 10, 15 or 20% in 10, 15, 20 or 30 companies do to the portfolio when things go wrong, against P0 (0%) and P0-RM? The companies are drawn at random, so this step cannot say whether the client's own picks are better than chance. It says what better picks would have to deliver.

**Nothing is selected.** No stock share and no number of companies before steps 5.10 and 5.11.

## How to run it
In a workspace that holds an ETF bundle and the stock bundle of step 5.4b (about 8 minutes on 4 cores, 5 GB of memory):
```bash
uv run rpp study C:\rpp-ws --study config/research/step-5.9-crises.yaml
```
Exit code 1 means that a check failed and the results must not be used.

The study file was written before any run on real data and registered with the review thread: version 2, SHA-256 `66f3c415…3256`. Version 2 has the reviewer's changes to version 1, among them the opposite of each case that can only flatter the stock share.

## What is built
| Part | Module | Notes |
|---|---|---|
| Hypothetical paths | `rpp.scenarios.paths` | The history with one thing changed: path tests |
| Shocks to today's portfolio | `rpp.scenarios.shocks` | End-point tests; full revaluation, single effects and the remainder; every input with its source |
| Study and report | `rpp.research.crises` | Observed and hypothetical results in separate tables; P0-RM matched on expected volatility at the start |
| Loss by source | `rpp.backtest.sleeves` | Each fund, the market part of the companies, the picks, costs; adds up exactly |

## Observed (2005-01 to 2026-12, as happened, all 46 checks pass)
Loss of the whole portfolio in EUR, middle of 10,000 random portfolios, 15 companies:

| | P0 | 5% | 10% | 15% | 20% | 20% in 10 companies, 10th to 90th percentile |
|---|---:|---:|---:|---:|---:|---:|
| Financial crisis 2007-09 | -37.3% | -37.4% | -37.5% | -37.6% | -37.6% | -40.5% to -34.9% |
| Euro debt crisis 2011 | -5.1% | -5.2% | -5.2% | -5.3% | -5.3% | -6.6% to -4.0% |
| Covid 2020 | -22.3% | -22.4% | -22.6% | -22.7% | -22.8% | -24.1% to -21.5% |
| Inflation 2022 | -14.3% | -14.0% | -13.7% | -13.5% | -13.2% | -15.2% to -11.1% |

| 10 companies | P0 | 5% | 10% | 15% | 20% |
|---|---:|---:|---:|---:|---:|
| Largest real fall | -39.6% | -39.6% | -39.8% | -40.0% | -40.2% |
| Average of the worst 5% of months | 6.7% | 6.7% | 6.7% | 6.8% | 6.8% |
| Worst 10 years, real, a year | 2.9% | 2.8% | 2.7% | 2.5% | 2.4% |
| Largest fall behind P0 | | -3.0% | -5.8% | -8.7% | -11.4% |
| Ends ahead of P0, real EUR thousand | | -7 | -15 | -24 | -33 |
| ... 10th to 90th percentile | | -40 to 25 | -80 to 50 | -119 to 75 | -157 to 99 |
| Ends behind P0 | | 62% | 62% | 62% | 63% |

* **A stock share hardly changes what a crisis costs**, because shares replace shares: the 72% in shares and the 28% in bonds decide. The real value of October 2007 was back after 4.8 years with and without companies.
* **What it changes is the distance from P0.** That grows in proportion to the stock share and shrinks with the number of companies (20%: 10th to 90th percentile EUR 256,000 wide with 10 companies, 145,000 with 30).
* **As happened, random companies lagged**: at 20% by about EUR 32,000 from 2005 and EUR 34,000 from 2015, at 5% by about EUR 8,000 and 9,000. From 2005 to 2012 they were ahead, since 2013 behind: the largest US companies led the index. At zero alpha the lag is EUR 9,000 to 12,000 at 20%, which is mostly costs and dividend tax.
* **Against P0-RM the stock share does no better.** P0-RM holds 72 to 75% in shares. From 2005 a 20% stock share ends about EUR 34,000 to 40,000 behind it; from 2015 EUR 43,000 to 63,000, because P0-RM then held more shares in a good market.
* **Risk attribution:** a 20% stock share is 27.8% of the money in shares and 28 to 29% of their risk; it causes 28 to 29% of the portfolio's volatility and of its worst weeks.
* The technology crash cannot be tested with companies (no stock lists before 2004-12). P0 lost 35% from March 2000 to March 2003, 39% in real terms.

## Hypothetical (assumptions without a probability)
Real end wealth against P0 with a 20% stock share, picks without skill, EUR thousand, middle portfolio with 10 and 30 companies:

| Changed history from 2005 | P0 itself ends at | 10 | 30 |
|---|---:|---:|---:|
| No change | 1,270 | -16 | -9 |
| Ten largest companies lead by 10 points a year, last ten years | 1,421 | -65 | -57 |
| Ten largest companies lag by 10 points a year, last ten years | 1,122 | +29 | +35 |
| Dollar gains 3% a year, last ten years | 1,459 | -49 | -40 |
| Dollar loses 3% a year, last ten years | 1,101 | +12 | +17 |
| 2007-09 half as deep again (as happened) | 959 | -32 | -30 |
| Lost decades: shares only keep up with prices | 427 | -5 | -3 |
| Ten years of high inflation | 788 | -9 | -6 |
| Bonds stop protecting | 1,242 | -15 | -9 |
| Companies move together | 1,270 | +2 | +3 |

* **Equal amounts in random companies are a bet against the giants and the dollar.** They hold fewer of both than the world fund. This works in both directions.
* **When companies move together, more companies help little:** the 10th to 90th percentile is about EUR -260,000 to +315,000 with 10 companies and -233,000 to +291,000 with 30. A severe assumption, not a forecast: one path can by chance add or take about 3.5 points a year from the stock share. The outer ends rest on about 5 of 50 paths, so they are rough.
* Lost decades, high inflation and bonds that stop protecting test the whole portfolio, not the stock share. Worst for P0 are the lost decades: almost no real growth in 22 years, 15 years under water.
* **Shocks to today's portfolio:** P0 loses 32% in a new financial crisis, 23% (29% real) in an inflation shock, 29% when shares and bonds fall together, 12.5% when the dollar loses a quarter, 9% when the ten largest companies halve. With 20% in companies the middle loss is 1 to 3 points smaller in each of these, for the reason above and because the average company moved less than the index in the last five years. If the dollar or the giants rise, the companies miss 2 to 3 points.
* **One company of 10 that goes to zero** costs a 20% stock share 2% of the portfolio, one of 30 costs 0.7%. From 2005, 10% of the portfolios with 10 companies held one that became worthless, 27% of those with 30.

## What the companies would have to earn
Extra return a year before costs, from 2005 (20% / 5% stock share):

| Companies | Middle portfolio level with P0 | Middle portfolio EUR 20,000 ahead | 9 in 10 portfolios level with P0 |
|---|---:|---:|---:|
| 10 | 0.3% / 0.2% | 0.6% / 1.6% | 2.6% / 2.6% |
| 15 | 0.2% / 0.1% | 0.5% / 1.6% | 2.2% / 2.2% |
| 20 | 0.2% / 0.1% | 0.5% / 1.6% | 1.9% / 1.8% |
| 30 | 0.2% / 0.2% | 0.5% / 1.6% | 1.6% / 1.5% |

A smaller stock share limits the damage, but it needs more skill to be worth EUR 20,000. If the companies earn 2 points a year less than the market, a 20% share ends about EUR 116,000 to 122,000 behind.

## Liquidity and complexity
* Selling the whole stock share costs 0.1 to 0.3% of it in normal times and 0.6 to 0.8% with spreads ten times as wide. Trading volume is no limit for the companies as bought. The worst position of all draws was 56% of an average day's trading, in a company that had shrunk since the purchase; at a tenth of the volume it takes 6 days to sell.
* The bonds covered 4 years of an assumed need of EUR 20,000 a year at the 2009 low, and 6 to 12 years in the later crises. This does not depend on the stock share.
* 20% in 10 companies: about 32 orders a year; in 30: about 62. On average 5 and 7 currencies, 6 and 10 countries that may tax dividends.

## Robustness
Weights by market value: at 20% the middle portfolio ends EUR 22,000 to 26,000 behind (zero alpha), with a wider range. Double costs: 16,000 to 22,000 behind. Neither changes the picture. From 2015, 78 to 95% of the portfolios ended behind P0 as happened; from 2005, 62 to 73%.

## What this step can and cannot tell
Without skill, owning individual shares added no economic value in this data: it cost a little, spread the outcomes and did not protect in a crisis. It also did no serious harm to the portfolio's risk. So the case for a stock share rests on the picks earning more than the market, by roughly the numbers above. No test of random companies can show that they will. Steps 5.10 (simulations) and 5.11 (withdrawals, binding hurdle) come before any choice.

## Assumptions and limits
- One past. Percentages count draws, they are not chances for the future.
- All sizes of the hypothetical cases, DBXN's duration (7.0) and both convexities are ASSUMPTIONS. IBB1's duration is 6.88 on 2026-12-24 (ishares.com).
- Shocks: single companies move by their region's shock times beta (5 years, half-way to 1). No shock of their own, so the spread between companies is too small there.
- The weight of the ten largest companies in the world fund is taken from the stock lists: approximate. The dollar part of the fund is 50% before its first known holdings.
- P0-RM from 2005 rests on 17 weeks of the companies' own risk.
- With a 5% stock share many orders are under EUR 500 and are skipped. The stock share still stayed near its target (largest: 5.6 to 6.2%).
- Assumptions of step 5.8 (spreads, fractions of shares, today's tax countries) hold here too.
