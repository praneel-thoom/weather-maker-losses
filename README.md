# When weather market makers lose money

A market maker posts prices and waits for others to trade. The danger is someone with fresher news trading first. This project measures that cost in Kalshi's daily high temperature markets, predicts when it will strike, and tests whether pulling quotes at those moments helps.

**Finding:** losses come in short, predictable bursts, and stepping aside helps. On 334 days in 2026 that the model never trained on:

| Policy | Volume given up | Gain per contract kept (95% interval) | Total gain |
|---|---|---|---|
| Always quote | 0% | 0.17¢ | $124,000 |
| Pull quotes for 3 minutes after each scheduled weather release | 12% | 0.41¢ (0.32 to 0.50) | $263,000 |
| LightGBM, planned 20% setting | 24% | 0.61¢ (0.50 to 0.71) | $337,000 |

These are gains for all resting quotes combined, 72.9 million contracts in New York, Chicago, Miami and Austin. They are before fees and are not what one trader would have earned.

**Contents:** [Question](#question) · [Data](#data) · [Method](#method) · [Results](#results) · [Checks](#checks) · [Limits](#limits) · [Run it](#run-it) · [Files](#files)

## Question

Kalshi lists contracts such as "Will New York's high be 70 to 71°F today?" Each pays $1 if the answer is yes, so a price of 40¢ implies roughly a 40% chance.

Suppose a maker offers YES at 40¢, and a reading comes in warm enough to make it worth 48¢. Whoever sees the reading first buys at 40¢, and the maker is down 8¢. This is adverse selection.

Weather markets suit this question because the news arrives on a schedule and its size can be measured against a forecast. The question is: **at the start of each minute, which resting quotes are about to lose money, and does pulling them help?**

## Data

| Source | What it provides | Used for |
|---|---|---|
| Kalshi public API | 11.66 million trades, December 2022 to November 2026 | Fills, volume, one-sided trading |
| Kalshi public API | Bid and ask by minute, July 2024 to November 2026 | Fair price before and after each fill |
| Iowa Environmental Mesonet | Hourly and 5-minute station readings | Temperature news |
| Iowa Environmental Mesonet | LAMP forecasts, archived every 6 hours | Size of each surprise |
| Iowa Environmental Mesonet | Daily summary bulletins with issue times | The official high so far |

Quotes cover the busiest markets making up 98% of each city-month's volume. Trades before July 2024 were downloaded but are not in the analysis, because quotes were not collected for that period.

## Method

**Decision.** Every minute from 8 AM to 8 PM local time, each bid and each offer gets its own decision: keep it or pull it. A maker cannot choose which trades to accept after seeing them, so nothing about the incoming trade is an input.

**Outcome.** Maker gain per contract is the difference between the fill price and the average bid/ask midpoint 5 to 10 minutes later. Using the midpoint keeps bounces between bid and ask from looking like profit. Contracts priced between 5¢ and 95¢ are included, and block trades are not.

**Inputs.** Everything must be known before the minute starts. Station readings count as public 3 minutes after they are taken, bulletins 2 minutes after issue, and forecasts 60 minutes after the model run. Those delays are assumptions, tested below.

- *Clock:* minutes since the last scheduled reading and bulletin, time of day
- *Market:* price, spread, recent price moves, volume, one-sided trading, age of the quote
- *Weather:* surprise against the forecast, high so far, distance from the contract's range, a simple estimate of fair value

**Surprise.** Reading minus forecast, less the miss already visible an hour earlier.

**Model.** LightGBM predicts the gain on each quote, and the lowest predictions are pulled. It is compared with simple rules and a linear model.

**Periods.**

| Period | Dates | Role |
|---|---|---|
| Train | July 2024 to August 2025 | Fit the models |
| Validate | September to December 2025 | Choose tree counts and every threshold |
| Test | January to November 2026 | Scored after those choices were fixed |

**Uncertainty.** Trades on the same day move together, so intervals resample whole days, with all four cities together.

## Results

### Losses cluster right after scheduled news

![Maker gain by minute around the hourly reading](figures/gain_by_minute.png)

*2026. Blue bars are minutes whose whole 95% interval is below zero.*

New York's station takes its reading at 51 minutes past the hour. Trading rises about 70 seconds later and jumps to nearly five times normal at two minutes. Makers lose about 2.5¢ per contract in each of the first two minutes after the reading, then return to normal.

The other three stations also report every 5 minutes, so less of their hourly reading is news, and the pattern is weaker. Makers lose 1.2¢ in the second minute after the reading, but some minutes away from it lose money too.

Bigger surprises cost more. This is maker gain per contract in the five minutes after a reading:

| Surprise | New York | Other three cities |
|---|---|---|
| Under 1°F | -0.69¢ | -0.31¢ |
| 1 to 1.7°F | -0.84¢ | -0.52¢ |
| Over 1.7°F | -1.99¢ | -0.73¢ |

Each station's daily summary is a second hazard. It comes out at fixed times each afternoon and states the official high so far. Makers lose 2.0¢ and 2.4¢ per contract in the first two minutes after one.

### Pulling quotes helps, and the model goes further than the rule

![Gain per contract against volume given up](figures/gain_vs_volume.png)

*2026, with thresholds fixed on 2025 data. Vertical lines are 95% intervals.*

At about 12% of volume, the simple rule nearly matches the model. Past that point the rule runs out of bad minutes, while the model keeps finding them.

Every policy at its planned 20% setting:

| Policy | Volume given up | Gain per contract | Improvement (95% interval) |
|---|---|---|---|
| Avoid one-sided trading | 17% | 0.18¢ | 0.01¢ (-0.03 to 0.04) |
| Avoid outdated quotes | 19% | 0.22¢ | 0.05¢ (0.01 to 0.09) |
| Avoid minutes after a reading | 21% | 0.31¢ | 0.14¢ (0.10 to 0.19) |
| Avoid narrow spreads | 38% | 0.38¢ | 0.21¢ (0.16 to 0.26) |
| Linear model | 19% | 0.38¢ | 0.21¢ (0.17 to 0.25) |
| Avoid minutes after a reading or bulletin | 21% | 0.42¢ | 0.25¢ (0.18 to 0.31) |
| LightGBM, clock and market inputs | 20% | 0.51¢ | 0.34¢ (0.29 to 0.40) |
| **LightGBM, all inputs** | 24% | 0.61¢ | 0.44¢ (0.37 to 0.51) |

LightGBM beat the best rule by 0.19¢ per contract (0.11 to 0.27). Avoiding one-sided trading, a common intuition, did not help. The linear model did no better than the best rule.

### The model matters most where news is continuous

| City | Always quote | Best rule | LightGBM |
|---|---|---|---|
| New York | 0.48¢ | 1.00¢ | 0.99¢ |
| Austin | 0.14¢ | 0.28¢ | 0.46¢ |
| Chicago | -0.03¢ | 0.05¢ | 0.42¢ |
| Miami | -0.14¢ | -0.02¢ | 0.20¢ |

In New York, where news arrives once an hour, a clock is all you need. In the other cities, the model finds risk that a clock misses.

## Checks

![Improvement by month](figures/improvement_by_month.png)

Improvement from LightGBM at its 20% setting:

| Check | Improvement per contract (95% interval) |
|---|---|
| Main result | 0.44¢ (0.37 to 0.51) |
| Market data one minute old | 0.41¢ (0.34 to 0.48) |
| Readings public after 2 minutes | 0.50¢ (0.43 to 0.58) |
| Readings public after 5 minutes | 0.41¢ (0.34 to 0.48) |
| Before the August 14, 2026 change of settlement source | 0.46¢ (0.38 to 0.55) |
| After that change | 0.36¢ (0.23 to 0.49) |
| Gain measured after 1 minute | 0.29¢ (0.24 to 0.33) |
| Gain measured after 30 minutes | 0.57¢ (0.46 to 0.69) |
| Held to settlement | 0.75¢ (0.36 to 1.13) |

Held to settlement, the simple rule's improvement of 0.05¢ (-0.27 to 0.29) cannot be told apart from zero.

## Limits

- **Small quotes benefit little.** On fills under 50 contracts, the model raised gain per contract but cut total gain by 3%. The savings come from large trades, which a small trader might never face.
- **The edge is thin and shrinking.** Average gain fell from 1.14¢ per contract in late 2025 to 0.17¢ in 2026.
- **Fees could erase it.** Kalshi's July 2026 schedule lists no maker fee for weather. Its standard maker rate elsewhere would cost up to 0.44¢ per contract.
- **Some choices followed the data.** The bulletins and the combined rule were added after studying 2025. November 2026 in New York was seen early while debugging. Without that month, the improvement is still 0.44¢. [PLAN.md](PLAN.md) records what was decided when.
- **This is a replay.** It assumes pulling a quote changes nothing else, and it ignores the lost place in the queue. A real maker could also move a quote instead of pulling it.

A live test would come next: randomly assign city-days to "pull" or "always quote" with small orders, and compare gain per contract.

## Run it

```
pip install -r requirements.txt

# Download. Takes hours because of rate limits, and can be stopped and restarted.
python src/get_markets.py && python src/get_trades.py && python src/get_quotes.py
python src/get_weather.py obs && python src/get_weather.py lamp && python src/get_bulletins.py

# Build and score
python src/calibrate.py && python src/build.py
python src/model.py            # validation dates only
python src/model.py --test     # the 2026 test

# Tables and charts
cp data/scores_test.parquet data/scores_test_main.parquet && python src/summary.py
python src/robust.py && python src/events.py --test && python src/bulletins_event.py --test
python src/charts.py
```

No API key is needed. The quote download works from 2025 back to July 2024, then 2026, then earlier months. The results here stopped before those earlier months.

To test a different reporting delay:

```
OBS_LAG=5 PANEL=data/panel_lag5 python src/build.py
QUICK=1 TAG=_lag5 PANEL=data/panel_lag5 python src/model.py --test
```

Building with `LATE=1` makes the market data one minute old.

## Files

| Path | Contents |
|---|---|
| `PLAN.md` | What was decided before the 2026 test, and what was added after looking at 2025 |
| `src/get_*.py`, `src/kalshi.py` | Downloads |
| `src/weather.py`, `src/calibrate.py` | Readings, forecasts, surprises and the expected high |
| `src/build.py` | One row per market, minute and side, using only what was known before that minute |
| `src/model.py` | Rules, models, thresholds and intervals |
| `src/events.py`, `src/bulletins_event.py`, `src/robust.py`, `src/summary.py` | Event studies and checks |
| `src/charts.py`, `figures/` | Charts on this page |
| `results/` | Saved result tables |
