# Three levered strategies on futures

PK's rules of 30 December 2026. Code: `src/rpp/research/levered.py`. Equal weight is read as a third of
the levered part of the portfolio each, put back to equal every quarter.

## How the rules were read

| Point | Reading |
|---|---|
| Signal and trade | Signal at the close, trade in the futures after that close, earn from the next day. Lag 0 is refused. |
| Volatility + MA, QS RSI | Signal on the index, 3x the sleeve in Nasdaq-100 futures, put back to 3x daily. Long or cash only. |
| Stop (off by default) | 5% of the levered position = 1.67% of the index. Counted from the entry; from the previous close is an option. |
| QS RSI | RSI(3) is Wilder's. In below 20, out above 60 or after 10 closes. No new entry on the exit day. |
| Volatility edge | All four variants; `dynamic` is the one in the equal-weight mix. Volatility: 10 daily SPY returns. VIX equal to VIX3M counts as contango. |
| Short-volatility leg | Short the first two VIX futures, rolled a little daily like the S&P 500 VIX Short-Term Futures index: -1x, not SVXY's -0.5x. Band 2 points. |
| Account | Euros. Only gains and losses are exposed to the dollar. The account earns the euro overnight rate. |

Long/Short and Short/Cash, `allow_flip` and `calibrate()` are not built.

## Trial run: NOT the test

Bloomberg futures are not here yet. Strategies 1 and 2 ran on the **Nasdaq Composite**, 5 January 2000
to 31 December 2018 (public daily data shipped with the Python package `arch`), as a made-up future:
index price return less the US overnight rate, no dividends, 0.02% per trade, quarterly rolls. It is a
different index from the Nasdaq-100. No rule was tuned. Strategy 3 could not be run at all.

| | Growth a year | Volatility | Sharpe | Worst fall | Average exposure | Cost a year |
|---|---|---|---|---|---|---|
| 1 Vol+MA 3x | 9.5% | 33% | 0.39 | -67% | 1.49x | 0.7% |
| 2 QS RSI 3x | 11.6% | 49% | 0.43 | -79% | 0.82x | 2.3% |
| 3x held | -14.3% | 76% | 0.15 | -100% | 3.00x | 0.8% |
| 1x held | 2.4% | 25% | 0.16 | -77% | 1.00x | 0.2% |
| 1 same avg exposure (1.49x) | 0.4% | 38% | 0.16 | -92% | 1.49x | 0.3% |
| 2 same avg exposure (0.82x) | 2.7% | 21% | 0.16 | -69% | 0.82x | 0.2% |
| 1 a day later | 11.7% | 33% | 0.45 | -61% | 1.49x | 0.7% |
| 2 a day later | 2.6% | 48% | 0.26 | -81% | 0.82x | 2.4% |
| 2 with 200d filter | 10.8% | 28% | 0.46 | -47% | 0.45x | 1.4% |
| 1 1x | 5.5% | 11% | 0.39 | -24% | 0.50x | 0.2% |
| 2 1x | 7.7% | 16% | 0.43 | -25% | 0.27x | 0.8% |
| 1 cost x3 | 8.0% | 33% | 0.35 | -67% | 1.49x | 2.0% |
| 2 cost x3 | 6.5% | 49% | 0.34 | -82% | 0.82x | 7.0% |
| 1 no fx | 9.7% | 33% | 0.40 | -67% | 1.49x | 0.7% |
| 1 stop since entry | -1.9% | 19% | -0.09 | -51% | 0.66x | 0.4% |
| 1 stop since previous close | -0.5% | 13% | -0.09 | -51% | 0.38x | 0.4% |
| 1+2 half each | 12.8% | 32% | 0.49 | -69% |  |  |

QS RSI made 349 finished trades, 70% with a gain (before costs, unlevered). Volatility + MA made 49, 49% with a gain.

## What an EU retail client can trade (checked 30 December 2026)

| Strategy | Instrument | Key information document (KID) | Size today |
|---|---|---|---|
| 1, 2 | CME E-nano Nasdaq-100 (NNQ, $0.20 a point); Micro (MNQ, $2) | Yes, in English and Greek | about $5,550 and $55,500 a contract |
| 3 | Cboe Mini VIX (VXM, $100 a point) | None found; IBKR Ireland's site offers the contract | about $1,600 a contract at a VIX of 15.55 (the future itself was not checked) |
| 3, stand-in | Eurex VSTOXX mini futures (EUR 100 a point) | Yes (Eurex, 1 December 2026) | EUR 100 times the future's price (not checked) |
| 3, long leg only | WisdomTree VIX 2.25x (XS2819843736) | Yes | an ordinary listed product |

- IBKR rejects opening orders from EEA retail clients in a product without a KID. An English one is enough.
- No inverse-volatility product listed in Europe was found; the search was not exhaustive.
- On EUR 13,333 the dynamic variant wants about EUR 2,070 at VIX 15.55: one Mini VIX contract, so
  sizes in between, the daily roll and the half size cannot be followed.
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
