"""Build one row per market, minute and maker side: what a resting quote earned if it was hit.

The decision is made at the start of each minute T. Inputs use only quotes, trades and
readings available before T. The outcome covers fills between T and T+1 minute.

Maker gain per contract over h minutes: side * (mid at h minutes later - fill price),
where side is +1 when the maker bought YES and -1 when the maker sold YES. The mid comes
from Kalshi's one-minute bid/ask history, so bid/ask bounce does not count as profit.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import weather as W

LATE = int(os.environ.get("LATE", 0))
DAY = (8, 20)          # local hours covered
HORIZONS = [1, 5, 10, 30]
OUT = Path(os.environ.get("PANEL", "data/panel"))


def strikes(m):
    """Lower and upper edges, in whole-degree settlement terms, of each contract's YES range."""
    lo = np.where(m.strike_type == "greater", m.floor_strike + .5, np.where(m.strike_type == "between", m.floor_strike - .5, -np.inf))
    hi = np.where(m.strike_type == "less", m.cap_strike - .5, np.where(m.strike_type == "between", m.cap_strike + .5, np.inf))
    return lo, hi


def fair(lo, hi, mu, sd, floor):
    """Chance the final high lands in [lo, hi) if it is max(high so far, Normal(mu, sd))."""
    up = np.where(floor < hi, norm.cdf((hi - mu) / sd), 0)
    dn = np.where(floor < lo, norm.cdf((lo - mu) / sd), 0)
    return up - dn


def weather_grid(city, times, obs, lamp, sur, dsm, calib="results/calibration.csv"):
    """What was known about the weather at each minute."""
    g = pd.DataFrame({"T": times})
    local = g["T"].dt.tz_convert(W.TZ[city])
    g["climate_day"] = (g["T"] + pd.Timedelta(hours=W.STD[city])).dt.date
    g["hour_local"] = local.dt.hour + local.dt.minute / 60
    g["since_obs"] = (g["T"].dt.minute - W.SCHEDULED_MINUTE[city]) % 60  # the schedule is known in advance
    o = obs[["known", "temp", "max6", "climate_day", "valid"]].copy()
    # The five-minute feed is rounded to whole Celsius, so a reading only proves the high is at least 0.9°F below it.
    o["exact"] = np.where(obs.five, obs.temp - .9, obs.temp)
    o["hi"] = o[["exact", "max6"]].max(axis=1)
    o["high_so_far"] = o.groupby("climate_day").hi.cummax()
    o["high_so_far"] = o.groupby("climate_day").high_so_far.ffill()
    g = pd.merge_asof(g, o[["known", "temp", "high_so_far", "climate_day"]].rename(columns={"climate_day": "oday"}).sort_values("known"),
                      left_on="T", right_on="known", direction="backward").drop(columns="known")
    g.loc[g.oday != g.climate_day, "high_so_far"] = np.nan
    clock = g["T"].dt.tz_localize(None) + pd.Timedelta(hours=W.STD[city]) if city != "AUS" else local.dt.tz_localize(None)
    minute = clock.dt.hour * 60 + clock.dt.minute
    a, b = W.DSM_SCHEDULE[city]
    g["since_dsm"] = np.where(minute >= b, minute - b, minute - a).clip(-240, 120)  # negative: minutes until the first one
    k = dsm.rename(columns={"high": "dsm_high", "known": "dk", "climate_day": "dday"}).drop(columns="issued")
    g = pd.merge_asof(g, k, left_on="T", right_on="dk", direction="backward")
    g.loc[g.dday != g.climate_day, "dsm_high"] = np.nan
    g["high_so_far"] = np.fmax(g.high_so_far, g.dsm_high)
    g = g.drop(columns=["dk", "dday"])
    s = sur[["known", "valid", "surprise", "miss"] + (["left_over"] if "left_over" in sur else [])].rename(columns={"valid": "last_valid"})
    g = pd.merge_asof(g, s.sort_values("known"), left_on="T", right_on="known", direction="backward", tolerance=pd.Timedelta(minutes=90)).rename(columns={"known": "news_at"})
    if "left_over" not in g:
        g["left_over"] = np.nan
    # Highest temperature still forecast for the rest of the climate day, from the newest usable run.
    l = lamp.copy()
    l["climate_day"] = (l.ftime + pd.Timedelta(hours=W.STD[city])).dt.date
    runs = l[["runtime", "known"]].drop_duplicates().sort_values("known")
    g = pd.merge_asof(g, runs.rename(columns={"known": "rk"}), left_on="T", right_on="rk", direction="backward", tolerance=pd.Timedelta(hours=14)).drop(columns="rk")
    l = l.sort_values("ftime", ascending=False)
    l["rest_max"] = l.groupby(["runtime", "climate_day"]).tmp.cummax()
    g["next_hour"] = g["T"].dt.ceil("h")
    g = g.merge(l[["runtime", "ftime", "rest_max"]], left_on=["runtime", "next_hour"], right_on=["runtime", "ftime"], how="left").drop(columns="ftime")
    g["run_age"] = (g["T"] - g.runtime).dt.total_seconds() / 3600
    # The current miss fades toward zero as the day goes on; half carries over.
    g["mu"] = np.fmax(g.rest_max + .5 * g.miss.fillna(0), g.high_so_far)
    if calib:
        c = pd.read_csv(calib)
        c = c[c.city == city].set_index("hour")
        h = g.hour_local.astype(int).clip(7, 20)
        g["mu"], g["sd"] = g.mu + h.map(c.bias), h.map(c.sd)
    return g


def one(job):
    city, month = job
    out = OUT / f"{city}_{month}.parquet"
    m = pd.read_parquet("data/markets.parquet")
    m = m[(m.city == city) & (m.date.dt.strftime("%Y-%m") == month)].copy()
    m["lo"], m["hi"] = strikes(m)
    q = pd.read_parquet(f"data/quotes/{city}_{month}.parquet")
    t = pd.read_parquet(f"data/trades/{city}_{month}.parquet")
    t = t[~t.block.fillna(False).astype(bool)].copy()
    obs, lamp, dsm = W.load_obs(city), W.load_lamp(city), W.load_dsm(city)
    a, b = pd.Timestamp(month + "-01", tz="UTC") - pd.Timedelta(days=2), pd.Timestamp(month + "-01", tz="UTC") + pd.Timedelta(days=34)
    obs, lamp = obs[obs.valid.between(a, b)], lamp[lamp.runtime.between(a, b)]
    sur = W.surprises(city, obs, lamp)
    q["T"] = pd.to_datetime(q.end_ts, unit="s", utc=True)
    t["T"] = t.ts.dt.floor("min")
    t["buy"] = (t.taker == "yes").astype(float)
    parts = []
    for date, md in m.groupby("date"):
        start, end = ((pd.Timestamp(date) + pd.Timedelta(hours=h)).tz_localize(W.TZ[city]).tz_convert("UTC") for h in DAY)
        grid = pd.date_range(start - pd.Timedelta(minutes=60), end + pd.Timedelta(minutes=35), freq="min")
        tk = md.ticker.tolist()
        qd = q[q.ticker.isin(tk)]
        if qd.empty:
            continue
        full = pd.date_range(min(qd["T"].min(), grid[0]), grid[-1], freq="min")
        raw_b = qd.pivot_table(index="T", columns="ticker", values="bid", aggfunc="last").reindex(full)
        raw_a = qd.pivot_table(index="T", columns="ticker", values="ask", aggfunc="last").reindex(full)
        bid, ask = raw_b.ffill().loc[grid], raw_a.ffill().loc[grid]
        bid, ask = bid.reindex(columns=tk), ask.reindex(columns=tk)
        ok = (ask > bid) & ~((bid <= 0) & (ask >= 1))
        mid = ((bid + ask) / 2).where(ok)
        spread = (ask - bid).where(ok)
        td = t[t.ticker.isin(tk) & (t["T"] >= grid[0]) & (t["T"] <= grid[-1])]
        def flow(x, col):
            return x.pivot_table(index="T", columns="ticker", values=col, aggfunc="sum").reindex(index=grid, columns=tk).fillna(0)
        td = td.assign(signed=td["size"] * (2 * td.buy - 1), n=1)
        # shift(1): the row for minute T sees trades from minutes before T only
        vol, sgn, cnt = (flow(td, k).shift(1).fillna(0) for k in ("size", "signed", "n"))
        # A quote stamped T is the last one at or before T, so it needs no shift.
        moved = (mid != mid.shift(1)) & mid.notna()
        idx = pd.Series(np.arange(len(grid)), index=grid)
        stale = pd.DataFrame({k: idx - idx.where(moved[k]).ffill() for k in tk})
        F = {"mid": mid, "spread": spread, "stale": stale,
             "chg1": mid - mid.shift(1), "chg5": mid - mid.shift(5), "chg15": mid - mid.shift(15), "chg60": mid - mid.shift(60),
             "vol5": vol.rolling(5, min_periods=1).sum(), "vol30": vol.rolling(30, min_periods=1).sum(),
             "sgn5": sgn.rolling(5, min_periods=1).sum(), "sgn30": sgn.rolling(30, min_periods=1).sum(),
             "cnt5": cnt.rolling(5, min_periods=1).sum(), "cnt30": cnt.rolling(30, min_periods=1).sum(),
             "vola": mid.diff().abs().rolling(30, min_periods=5).mean()}
        if LATE:  # check: the maker acts on market data that is LATE minutes old
            F = {k: v.shift(LATE) for k, v in F.items()}
        ev = F["vol5"].sum(axis=1), F["vol30"].sum(axis=1)
        future = {f"mid_{h}": mid.shift(-(h + 1)) for h in HORIZONS}      # h to h+1 minutes after a fill in [T, T+1)
        future["mid_5_10"] = sum(mid.shift(-k) for k in range(6, 12)) / 6  # average over minutes 5 to 10
        d = pd.concat({k: v.stack(future_stack=True) for k, v in {**F, **future}.items()}, axis=1)
        d.index.names = ["T", "ticker"]
        d = d.reset_index()
        d["ev_vol5"], d["ev_vol30"] = d["T"].map(ev[0]), d["T"].map(ev[1])
        w = weather_grid(city, grid, obs, lamp, sur, dsm)
        d = d.merge(w, on="T").merge(md[["ticker", "lo", "hi", "result", "volume_fp"]], on="ticker")
        ref = d.last_valid - pd.Timedelta(minutes=1)  # price just before the station took the reading
        look = mid.stack(future_stack=True)
        look.index.names = ["r", "ticker"]
        d["r"] = ref
        d = d.merge(look.rename("mid_pre").reset_index(), on=["r", "ticker"], how="left").drop(columns="r")
        d = d[(d["T"] >= start) & (d["T"] < end)]
        hs = d.high_so_far.fillna(-99)
        d["fair"] = fair(d.lo, d.hi, d.mu, d.sd, hs)
        old_mu = np.fmax(d.mu - .5 * d.surprise.fillna(0), hs)
        d["fair_shift"] = d.fair - fair(d.lo, d.hi, old_mu, d.sd, hs)
        d["unpriced"] = d.fair_shift - (d.mid - d.mid_pre)
        f = td.assign(notional=td["size"] * td.yes).groupby(["T", "ticker", "buy"], as_index=False).agg(size=("size", "sum"), notional=("notional", "sum"), fills=("n", "sum"))
        f["price"] = f.notional / f["size"]
        f["side"] = np.where(f.buy == 1, -1, 1)
        d = d.merge(f.drop(columns=["buy", "notional"]), on=["T", "ticker"], how="inner")
        d["date"], d["city"] = date, city
        parts.append(d)
    if not parts:
        return f"{out.name} empty"
    d = pd.concat(parts, ignore_index=True)
    for h in HORIZONS + ["5_10"]:
        d[f"gain_{h}"] = d.side * (d[f"mid_{h}"] - d.price)
    d["gain_settle"] = d.side * (d.result.map({"yes": 1.0, "no": 0.0}) - d.price)
    OUT.mkdir(parents=True, exist_ok=True)
    d.drop(columns=["climate_day", "oday", "next_hour", "rest_max", "lo", "hi"]).assign(dist_lo=d.lo - d.mu, dist_hi=d.hi - d.mu).to_parquet(out)
    return f"{out.name} rows={len(d)} contracts={d['size'].sum():.0f} nofuture={d.gain_5_10.isna().mean():.3f} gain5_10={np.nansum(d.gain_5_10*d['size'])/d['size'].sum():.4f}"


if __name__ == "__main__":
    have = {f.stem for f in Path("data/quotes").glob("*.parquet")} & {f.stem for f in Path("data/trades").glob("*.parquet")}
    todo = sorted(have if "all" in sys.argv else have - {f.stem for f in OUT.glob("*.parquet")})
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, [k.split("_") for k in todo]):
            print(r, flush=True)
