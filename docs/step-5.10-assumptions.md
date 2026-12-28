# Step 5.10, part 1: the assumptions, checked and reconciled

PK decided the values on 2026-12-26 (D5-27) and asked for two things before any simulation: reconcile the mathematics, and verify the published forecasts independently. Files: `config/assumptions/capital-markets.yaml` (values), `capital-markets-sources.yaml` (published figures), `rpp.simulation.assumptions` (all conversions, once), `tests/test_assumptions.py`.

## What the checks changed
| # | Found | Correction |
|---|---|---|
| 1 | MSCI World 5.7% and P0 5.1% (2.9% real) were weighted averages of COMPOUND returns. That is not allowed: averages add up, compound returns do not. | World 5.8%, P0 5.5% (3.2% real), at fixed weights and before costs and tax. No decided value changes. |
| 2 | The split of regional returns had dividends + buybacks + "growth per share". Growth per share already contains the buybacks, so they were counted twice. | Growth is now that of total profits in money terms, about the growth of the economy (4.5% US; J.P. Morgan expects 4.2% for the G7). The valuation part changes to match: US -1.1 instead of -2.1 points a year. Regional totals are unchanged. |
| 3 | J.P. Morgan's euro bond figure (5.0% for 10-year government bonds) had been left out as unreadable. A second J.P. Morgan document confirms it. | Added to the sources, then marked as not comparable (version 2, point 6). |
| 4 | J.P. Morgan's 7.7% for developed shares outside the US was second-hand. | Found in J.P. Morgan's own presentation, in a chart; the reviewer could not match its label. |
| 5 | Vanguard's euro table is from March, its label is unclear, and it does not fit its own dollar table. | Kept with a caution. No newer euro table was found; the dollar figure for US shares rose from 4.2-6.2% to 5-7% by October. |
| 6 | Volatility of US shares and gold was given in dollars in the draft. PK's 17% are in EUR. | Dollar volatilities are solved from the EUR ones: 17.4% for US shares, 18.5% for gold. |

## Version 2: what the independent review changed
The review (https://claude.ai/artifact/Pgq6ZHcTpMJYGc61Kxcspe) kept every decided value and asked for six changes. All are made.

| # | Found | Change |
|---|---|---|
| 1 | Volatility is defined by months, but one function converted it as a yearly figure. | One conversion, by months, tested on simulated months. Average returns rise by 0.2 to 0.3 points (table below); World is 5.85%, P0 5.55%. The simulation already converted by months. |
| 2 | Bond returns were given twice after year 10: a figure, and the path of yields. | The path of yields decides. The long-run 3.25% is the level yields are drawn to. In years 16-20 the funds earn 3.3% in the regional cases, 6.5% after stagflation, 1.5% after the lost decade, 2.8% after repression and 2.3% after low returns. |
| 3 | The link between inflation and rates could be read as applied twice. | Inflation surprises move only the level that rates are drawn to, slowly. Tested: volatility 6.1% and 7.1%, correlation with inflation surprises -0.31, spread of the yearly change in cash rates 1.0 point. |
| 4 | The three regional cases had no stated weight. | They are separate sets without weights. The middle one is not the expected result. |
| 5 | It was not stated how long a draw of the unknown averages lasts. | Drawn once per path, kept for all 20 years. |
| 6 | J.P. Morgan's 5.0% for euro bonds starts from a yield of 4.90%; the ECB's 10-year yield for all euro governments was 4.06% that day. | Marked as not comparable. It is no sign that 3.5% is low. |

From its cautions: the lost decade is now as bad after inflation as 2000-2009 (World -5.7% a year; the first draft had -4.0%). The study also runs a half-life of 5 months, a correlation of 0.6 between shares and bonds, and share returns twice as unsure.

Compound returns a year before costs and tax, first ten years, at fixed weights:

| Case | World | P0 | Inflation | P0 after inflation |
|---|---:|---:|---:|---:|
| US keeps leading | 6.9% | 6.1% | 2.2% | 3.8% |
| The gap narrows (middle case) | 5.8% | 5.5% | 2.2% | 3.2% |
| Reversal | 4.4% | 4.7% | 2.2% | 2.4% |
| Low returns | 2.4% | 3.1% | 2.1% | 1.0% |
| Stagflation | 3.1% | 3.6% | 5.2% | -1.6% |
| Lost decade | -4.2% | -1.5% | 1.5% | -3.0% |
| Financial repression | 5.3% | 5.1% | 4.4% | 0.7% |

## Simple and compound returns
Every decided return is compound: what the middle path earns a year. The simulation draws log returns with average ln(1 + g). With volatility s, the average simple return is higher by about half the variance.

| Years 1-10, middle case | Compound | Volatility | Average simple |
|---|---:|---:|---:|
| US shares | 5.5% | 17.0% | 7.0% |
| Developed outside the US | 6.3% | 16.5% | 7.7% |
| Emerging | 6.0% | 20.0% | 8.1% |
| Euro government bonds | 3.5% | 6.0% | 3.7% |
| US Treasuries hedged | 3.5% | 7.0% | 3.8% |
| Gold | 3.0% | 17.0% | 4.5% |

A yearly compound return is never divided by 12: the monthly log drift is ln(1 + g) / 12. The first ten years use the ten-year forecast, years 11 to 15 move to the long run, so no forecast is used twice.

A mix is worked out in average simple returns and turned back: World 5.8% (fixed weights) and long run 5.9%; P0 5.5%, long run 5.5%. The gap to the weighted compound returns is the gain from spreading and rebalancing, 0.1 points for World and 0.4 for P0. It relies on the correlations.

Real return = (1 + nominal) / (1 + inflation) - 1, not a subtraction.

## Currency
eurusd is dollars per euro. EUR return = (1 + dollar return) / (1 + rise of the euro) - 1. In logs the two add up exactly, so a middle path in dollars converts to a middle path in EUR. For averages this does not hold: with 9% volatility the average of EUR per dollar is 0.8 points a year higher than minus the average of dollars per EUR. Only logs are therefore used for drifts.

* US shares: 5.5% in EUR = 6.6% in dollars, with the euro up 1.0% a year. Gold: 3.0% = 4.0%.
* Interest-rate parity would give about +1.7% a year (US 10-year 5.0%, euro AAA 3.3%). It is the currency of the "reversal" case; the middle case follows J.P. Morgan's 1.21 from today's 1.07.
* The hedged bond fund has no currency drift. Its return is the US yield less the gap between the overnight rates.

## Inflation
* The 2.0% volatility is the spread of 12-month rates. Our data: 2.0% since 2005, 1.7% since 1991.
* Inflation starts at 3.7% (November), is drawn to 2.0%, and half of any gap is left after 12 months. This gives 2.24% on average over ten years (decided: 2.2%) and 2.0% after that. No separate first-decade figure is needed; using both would count the start twice.
* History shows faster fading (the 12-month rate has a correlation of 0.38 with the rate a year earlier, which fits a half-life of about 5 months). Slower fading is chosen on purpose: PK asked for persistent inflation, and short samples make fading look too fast. The spread of ten-year average inflation is then about 1.1 points, against 0.44 since 1997. Inflation is 3.2% in the first year; the ECB survey expects 2.6%.
* Part of surprising inflation reaches the level that cash rates (half) and bond yields (a quarter) are drawn to. ASSUMPTION.
* Shares do not make up for lasting inflation: their return before inflation is fixed. This is harsh over 20 years and favours cash.

## Covariance matrix
* Correlations are set between the simulated factors: US shares and gold in dollars, the rest in EUR. The matrix in EUR follows and is not entered separately.
* Smallest eigenvalue 0.152 (factors; 0.145 to 0.152 over the seven cases) and 0.158 (EUR): valid, with a margin. The loader refuses an invalid matrix, also for each scenario with its own stock-bond correlation.
* It fits history where it was not set: US shares in EUR against the euro -0.22 (data -0.22), US against other developed shares 0.79 (data 0.79 to 0.80).
* MSCI World follows from the regions: 16.1% (published: Invesco 16.4%; J.P. Morgan 17.9% for world shares with emerging, in dollars). P0: 11.9% (9.6% since 2005, 10.0% since 2015).

## Bonds
A fund with a duration of 7 earns about its starting yield over ten years, wherever yields go: the price loss and the higher income nearly cancel. Return = yield - duration x rise + half the convexity x rise squared. This is why bonds return 3.5% even in stagflation; the damage there comes through inflation.

## Sources
The status of every figure is in the sources file: read twice at the publisher, confirmed by a second document or by arithmetic, or second-hand. Checks by arithmetic: Invesco's average returns equal compound plus half the variance; its euro and dollar editions differ by the currency part it states (1.6 points for US shares).

Not found: Vanguard's 2027 euro figures, J.P. Morgan's full euro matrix (volatilities and correlations), and whether each J.P. Morgan line is compound (stated for the balanced portfolio).

## Assumptions by Claude, open to change
Correlations; the split into parts; half-lives and pass-through; duration of DBXN and both convexities; all four extra scenarios; the uncertainty of the averages.
