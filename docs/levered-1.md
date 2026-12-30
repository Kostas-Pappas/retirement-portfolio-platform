# Three levered strategies on futures

PK's rules of 30 December 2026. Code: `src/rpp/research/levered.py`. Equal weight is read as a third of
the levered part of the portfolio each, put back to equal every quarter.

## How the rules were read

| Point | Reading |
|---|---|
| Signal and trade | Signal at the close, trade at that day's settlement price, earn from the next day. Lag 0 is refused. |
| Volatility + MA, QS RSI | Signal on the index, 3x the sleeve in Nasdaq-100 futures, put back to 3x daily. Long or cash only. |
| Stop (off by default) | 5% of the levered position = 1.67% of the index. Counted from the entry; from the previous close is an option. |
| QS RSI | RSI(3) is Wilder's. In below 20, out above 60 or after 10 closes. No new entry on the exit day. |
| Volatility edge | All four variants; `dynamic` is the one in the equal-weight mix. Volatility: 10 daily SPY returns. VIX equal to VIX3M counts as contango. |
| Short-volatility leg | Short the first two VIX futures, rolled a little daily like the S&P 500 VIX Short-Term Futures index: -1x, not SVXY's -0.5x. Band 2 points. |
| Account | Euros. Only gains and losses are exposed to the dollar. The account earns the euro overnight rate. |

Long/Short and Short/Cash, `allow_flip` and `calibrate()` are not built.

## Results on real futures

Bloomberg futures, contract by contract, 3 January 2007 to 29 December 2026, in euros, before tax. The start was
fixed before any result was seen: VIX contracts have gaps before September 2006. Costs, assumed: 0.02% of
each Nasdaq trade, 0.25% of each VIX futures trade (the paper uses 0.05%), rolls included. No rule was tuned.

| | Growth a year | Volatility | Sharpe | Worst fall | Worst day |
|---|---|---|---|---|---|
| 1 Vol+MA 3x | 22.3% | 38% | 0.70 | -57% | -15% |
| 2 QS RSI 3x | 28.6% | 41% | 0.79 | -56% | -21% |
| 3 Vol edge dynamic | 12.6% | 16% | 0.78 | -31% | -13% |
| Equal-weight mix | 23.1% | 23% | 0.99 | -32% | -9% |
| NQ held 1x | 13.9% | 22% | 0.65 | -53% | -11% |
| NQ held 3x | 24.0% | 67% | 0.65 | -95% | -32% |
| Mix, a day later | 15.0% | 23% | 0.69 | -29% | -14% |
| 1, a day later | 17.2% | 38% | 0.59 | -59% | -19% |
| 2, a day later | 7.8% | 40% | 0.36 | -69% | -33% |
| 3, a day later | 11.0% | 16% | 0.66 | -32% | -15% |
| 1, at the next open (index) | 21.8% | 38% | 0.69 | -59% | -15% |
| 2, at the next open (index) | 22.9% | 40% | 0.69 | -55% | -19% |
| 1: same average exposure held | 20.4% | 39% | 0.65 | -77% | -19% |
| 2: same average exposure held | 9.7% | 14% | 0.65 | -36% | -7% |
| mix without 3 | 27.7% | 31% | 0.92 | -49% | -12% |
| 3 passive | 5.3% | 15% | 0.36 | -37% | -19% |
| 3 evrp | 5.8% | 13% | 0.42 | -26% | -19% |
| 3 dual | 7.9% | 12% | 0.61 | -21% | -8% |
| mix with passive | 20.5% | 24% | 0.87 | -39% | -11% |
| mix with evrp | 20.6% | 23% | 0.88 | -37% | -11% |
| mix with dual | 21.3% | 23% | 0.93 | -34% | -9% |
| mix with dynamic | 23.1% | 23% | 0.99 | -32% | -9% |

"Same average exposure" holds that strategy's average exposure all the time. "1" and "2" are at 3x.

### Changes in how it is traded

| | Growth a year | Volatility | Sharpe | Worst fall | Worst day |
|---|---|---|---|---|---|
| 1 a day later | 17.2% | 38% | 0.59 | -59% | -19% |
| 2 a day later | 7.8% | 40% | 0.36 | -69% | -33% |
| 3 a day later | 11.0% | 16% | 0.66 | -32% | -15% |
| 1 costs x3 | 20.4% | 38% | 0.66 | -58% | -15% |
| 2 costs x3 | 23.7% | 41% | 0.70 | -58% | -21% |
| 3 costs x2 | 9.9% | 16% | 0.62 | -31% | -13% |
| 3 costs 0.05% | 14.8% | 16% | 0.90 | -31% | -13% |
| 2 with 200-day filter | 20.0% | 26% | 0.79 | -44% | -21% |
| 1 at 2x | 16.6% | 25% | 0.70 | -41% | -10% |
| 2 at 2x | 20.8% | 27% | 0.79 | -39% | -14% |
| 1 at 1x | 9.4% | 13% | 0.70 | -21% | -5% |
| 2 at 1x | 11.4% | 14% | 0.79 | -19% | -7% |
| mix a day later | 15.0% | 23% | 0.69 | -29% | -14% |
| 1 stop from entry, fresh signal | 5.8% | 27% | 0.31 | -57% | -15% |
| 1 stop from entry, next bar | 22.1% | 37% | 0.70 | -60% | -15% |
| 1 stop from previous close, fresh signal | 3.3% | 12% | 0.25 | -44% | -12% |
| 1 stop from previous close, next bar | 22.2% | 36% | 0.71 | -56% | -13% |
| 1 whole E-nano, 13,333 EUR | 19.8% | 38% | 0.64 | -60% | -15% |
| 2 whole E-nano, 13,333 EUR | 19.9% | 41% | 0.62 | -64% | -21% |
| 3 whole Mini VIX, 13,333 EUR | 12.1% | 16% | 0.74 | -31% | -13% |
| 3 whole Mini VIX, 133,333 EUR | 12.5% | 16% | 0.77 | -31% | -13% |

The whole-contract rows start with EUR 13,333 in 2007, when an E-nano-sized contract would have been worth about $350,
so the fixed fee per contract weighs far more than today (about $5,600).

### From 3 January 2000 (strategies 1 and 2 only)

| | Growth a year | Volatility | Sharpe | Worst fall | Worst day |
|---|---|---|---|---|---|
| 1 Vol+MA 3x | 10.7% | 39% | 0.42 | -87% | -22% |
| 2 QS RSI 3x | 22.1% | 51% | 0.61 | -65% | -30% |
| NQ held 1x | 7.1% | 27% | 0.34 | -83% | -11% |
| NQ held 3x | -4.2% | 80% | 0.33 | -100% | -32% |

### Trading at the next open, and strategy 3 on VSTOXX futures

| | Growth a year | Volatility | Sharpe | Worst fall | Worst day |
|---|---|---|---|---|---|
| 1 index, trade at signal close | 22.5% | 38% | 0.70 | -58% | -16% |
| 1 index, trade at next open | 21.8% | 38% | 0.69 | -59% | -15% |
| 2 index, trade at signal close | 33.7% | 41% | 0.88 | -46% | -19% |
| 2 index, trade at next open | 22.9% | 40% | 0.69 | -55% | -19% |
| 2 signal on QQQ | 26.7% | 41% | 0.75 | -70% | -21% |
| 3 on VSTOXX futures | 4.0% | 13% | 0.31 | -32% | -14% |
| 3 on VSTOXX, a day later | 0.9% | 13% | 0.08 | -43% | -15% |
| 3 on VIX futures, same period | 9.9% | 15% | 0.66 | -31% | -13% |

The first four rows use the index less the overnight rate, because futures opens were not downloaded.
VSTOXX and "same period" rows start on 1 June 2010.

### A tenth of a portfolio

Core: 72% MSCI World (net), 28% euro government bonds, no costs. Put back to the weights each January.

| | Growth a year | Volatility | Sharpe | Worst fall | Worst day |
|---|---|---|---|---|---|
| core | 7.5% | 12% | 0.61 | -38% | -7% |
| 90 core/10 mix | 9.3% | 12% | 0.74 | -34% | -5% |
| 90 core/10 mix without 3 | 9.9% | 12% | 0.75 | -37% | -6% |
| 90 core/10 NQ 1x | 8.3% | 12% | 0.64 | -39% | -8% |
| 90 core/10 world | 7.7% | 12% | 0.60 | -39% | -8% |

### Checks

- Two VIX futures rolled daily against the S&P 500 VIX Short-Term Futures index: the same to within rounding on every day (split by number of contracts).
- 3x in Nasdaq-100 futures against TQQQ from 2010, in dollars: correlation 0.99, 40.8% against 39.0% a year before futures costs.
- QS RSI on QQQ since 1999, unlevered: 437 trades, 71% with a gain, 10.5% a year. The article's figures (214 trades, 78%,
  8.8%) are NOT reproduced, so the entry and exit levels are not the author's.
- February 2018: the VIX rose above VIX3M at the close of Friday 2 February (17.31 against 17.03), so strategy 3 was in cash
  when the inverse index lost 96% on Monday. A day late, it loses 15% of its capital that day.

### Limits

- The paper on strategy 3 covers 2008 to 2025 and QS RSI was published after most of this period: this is not an unseen test.
- Strategy 3 earned most in 2007 to 2012 (25.7% a year) and little in 2013 to 2019 (1.9%).
- **The headline prices cannot be had exactly.** Since 26 October 2020 Nasdaq-100 futures settle at 16:00 New York (23:00 in
  Athens, as a rule), the moment the share market closes; VIX futures likewise since about then, and the VIX itself closes
  later. A real order goes in minutes before, on an estimate, or minutes after, at another price. The "next open" and
  "a day later" rows show what waiting longer costs; the truth lies between them and the headline.
- PK's quoted SVXY and SVIX figures could not be reproduced (own run on the notes: 7.7% and 6.3% a year); period and variant
  are not known.

## What an EU retail client can trade (checked 30 December 2026)

| Strategy | Instrument | Key information document (KID) | Size today |
|---|---|---|---|
| 1, 2 | CME E-nano Nasdaq-100 (NNQ, $0.20 a point); Micro (MNQ, $2) | Yes, in English and Greek | about $5,550 and $55,500 a contract |
| 3 | Cboe Mini VIX (VXM, $100 a point) | None found; IBKR Ireland's site offers the contract | about $1,600 a contract at a VIX of 15.55 (the future itself was not checked) |
| 3, stand-in | Eurex VSTOXX mini futures (EUR 100 a point) | Yes (Eurex, 1 December 2026) | EUR 100 times the future's price (not checked) |
| 3, long leg only | WisdomTree VIX 2.25x (XS2819843736) | Yes | an ordinary listed product |

- IBKR rejects opening orders from EEA retail clients in a product without a KID. An English one is enough.
- No inverse-volatility product listed in Europe was found; the search was not exhaustive.
- On EUR 13,333 the dynamic variant wants about EUR 2,070 at VIX 15.55: about one Mini VIX contract. In whole contracts it
  made 12.1% a year against 12.6%, so the size is workable.
- A short future has no floor on its loss. XIV, the -1x note, lost over 90% in February 2018 and was closed.

Sources: [CME KIDs](https://www.cmegroup.com/market-regulation/european-regulation/priips-futures-products.html),
[E-nano FAQ](https://www.cmegroup.com/articles/faqs/faq-e-nano-equity-index-futures.html),
[IBKR on KIDs](https://www.interactivebrokers.ie/support/faq/content/priips-regulation-1136192471),
[IBKR VIX page](https://www.interactivebrokers.ie/en/trading/lp-cboe-vix-index.php),
[Eurex KID](https://www.eurexchange.com/static/dav/KIDs/en/VOLATILITY_INDEX_FUTURES_LONG_EN.pdf),
[VSTOXX futures](https://eurex.com/resource/blob/41236/6d908532e6e8d7982a2c7b4336090884/data/factsheet-vstoxx-derivatives.pdf),
[WisdomTree](https://www.wisdomtree.com/gb/products/alternatives/wisdomtree-sp-500-vix-short-term-futures-225x-daily-leveraged),
[XIV](https://www.nasdaq.com/articles/volatility-spike-triggers-inverse-etf-xiv-closure-2018-02-07),
[the paper](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5316487).
