"""Bias and spread of the simple expected-high estimate by city and hour, from days before September 2025 only."""
import numpy as np
import pandas as pd

import weather as W
from build import weather_grid

rows = []
for city in W.TZ:
    obs, lamp, dsm = W.load_obs(city), W.load_lamp(city), W.load_dsm(city)
    sur = W.surprises(city, obs, lamp)
    t = pd.date_range("2022-12-02", "2025-08-31", freq="h", tz=W.TZ[city]) + pd.Timedelta(minutes=30)
    t = pd.Series(t.tz_convert("UTC"))
    t = t[t.dt.tz_convert(W.TZ[city]).dt.hour.between(7, 20)].reset_index(drop=True)
    g = weather_grid(city, t, obs, lamp, sur, dsm, calib=None)
    exact = obs[~obs.five]
    truth = np.maximum(exact.groupby("climate_day").temp.max(), exact.groupby("climate_day").max6.max().fillna(-99))
    g["err"] = g.climate_day.map(np.floor(truth + .5)) - g.mu
    g["hour"] = g.hour_local.astype(int)
    a = g.groupby("hour").err.agg(bias="median", sd=lambda e: max(.45, (e.quantile(.9) - e.quantile(.1)) / 2.563), n="count").reset_index()
    rows.append(a.assign(city=city))
c = pd.concat(rows)
c.to_csv("results/calibration.csv", index=False)
print(c.pivot(index="hour", columns="city", values="bias").round(2)); print(c.pivot(index="hour", columns="city", values="sd").round(2))
