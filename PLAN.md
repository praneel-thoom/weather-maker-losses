# Analysis plan (written before any 2026 test result was computed)

Question: at the start of each minute, can a market maker tell which resting quotes are about to lose money, and does pulling them help?

- Unit: one resting quote = market x minute x side. Inputs use only information available before the minute starts.
- Outcome: maker gain per contract, measured from fill price to the average bid/ask midpoint 5 to 10 minutes later. Secondary: 1, 5, 10 and 30 minutes, and settlement.
- Universe: 8 AM to 8 PM local, midpoint between 5 and 95 cents at decision time. Block trades excluded.
- Periods: train to 2025-08, validate 2025-09 to 2025-12, test 2026-01 to 2026-11. Model settings and all skip thresholds are fixed on validation.
- Policies: LightGBM, and three rules (minutes after a reading, one-sided flow, outdated quotes), each skipping about 10 to 50% of volume.
- Report: total gain, gain per contract, volume given up. Intervals resample whole calendar days, all cities together.
- Main comparison: LightGBM against the best simple rule (best on validation) with a 20% skip.
- Checks: 2-minute and 5-minute reporting delay, before and after the August 14, 2026 settlement source change, each city, longer horizons.

Already seen: November 2026 for New York was used to debug the builder, including average gain by minute of the hour. That month is inside the test period, so results are also reported without it.

Added after looking at late 2025 (development) data only: the station's daily summary bulletin (DSM), issued at fixed afternoon times with the official running high, because several of the largest losses clustered there. Its clock and its value became inputs, and it became a fourth simple rule: avoid the 5 minutes after a scheduled bulletin or reading. Quotes cover the busiest markets making up 98% of volume in each city-month.

Fixed on 2025 data before running 2026: two extra baselines (minutes after a reading or bulletin; narrow spreads), a ridge regression, and the LightGBM settings in `src/model.py`. The best rule on validation was "minutes after a reading or bulletin", so that is the rule the model must beat. On validation at a 20% skip, the model was ahead of it by 0.22 cents per contract kept (95% interval 0.09 to 0.35). Validation also chose the number of trees, so expect a smaller edge on 2026. Quote history covers July 2024 onward for this run.
