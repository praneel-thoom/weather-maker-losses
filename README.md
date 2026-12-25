# When weather market makers lose money

Predicts when a resting quote in Kalshi's daily high temperature markets is about to lose money, and tests whether pulling it helps. Cities: New York, Chicago, Miami, Austin.

**2026 result (334 unseen days):** always quoting made 0.17 cents per contract. Pulling quotes for three minutes after each scheduled weather release made 0.41 cents while giving up 12% of volume. LightGBM at its planned setting made 0.61 cents while giving up 24%. All before fees, measured against the bid/ask midpoint 5 to 10 minutes after each fill.

## Run it
```
pip install -r requirements.txt
python src/get_markets.py && python src/get_trades.py && python src/get_quotes.py   # hours, because of rate limits
python src/get_weather.py obs && python src/get_weather.py lamp && python src/get_bulletins.py
python src/calibrate.py && python src/build.py
python src/model.py            # validation dates only
python src/model.py --test     # the 2026 test
cp data/scores_test.parquet data/scores_test_main.parquet && python src/summary.py
python src/robust.py && python src/events.py --test && python src/bulletins_event.py --test
```
Checks: `OBS_LAG=5 PANEL=data/panel_lag5 python src/build.py`, then `QUICK=1 TAG=_lag5 PANEL=data/panel_lag5 python src/model.py --test`. `LATE=1` makes market data one minute old.

`get_quotes.py` works from 2025 backward to July 2024, then 2026, then earlier months. The published run stopped before the earlier months, so training starts in July 2024.

## Files
- `PLAN.md`: what was decided before the 2026 test, and what was added after looking at 2025 data
- `src/build.py`: one row per market, minute and side, with inputs known before that minute
- `src/model.py`: rules, model, thresholds and day-level intervals
- `results/`: every table behind the numbers above

## Limits
A replay cannot show how traders would react to pulled quotes. Savings come mostly from large trades: on fills under 50 contracts, the model cut total gain by 3%. A maker fee at Kalshi's standard rate could erase the edge.
