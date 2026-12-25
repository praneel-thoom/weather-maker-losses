"""Download one-minute bid/ask history for every listed market. Safe to stop and restart."""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from kalshi import Client

c = Client(rate=float(sys.argv[1]) if len(sys.argv) > 1 else 5)
m = pd.read_parquet("data/markets.parquet")
m = m[(m.date >= "2022-12-01") & (m.date <= "2026-11-30") & ~(m.volume_fp == 0)]
# Quotes are the slow download, so take the busiest markets that make up 98% of each city-month's volume.
m = m.sort_values("volume_fp", ascending=False)
g = m.groupby([m.date.dt.strftime("%Y-%m"), "city"]).volume_fp
m = m[(g.cumsum() - m.volume_fp) / g.transform("sum") < 0.98]
OUT = Path("data/quotes")
OUT.mkdir(parents=True, exist_ok=True)


def num(x):
    return float(x) if x is not None else None


def pull(r):
    end = int(pd.Timestamp(r.close_time).timestamp())
    q = dict(start_ts=end - 42 * 3600, end_ts=end, period_interval=1)
    try:
        d = c.get(f"historical/markets/{r.ticker}/candlesticks", **q)
    except requests.HTTPError:  # not archived yet, so it is on the live endpoint
        try:
            d = c.get(f"series/{r.series}/markets/{r.ticker}/candlesticks", **q)
        except requests.HTTPError:
            return []
    out = []
    for k in d.get("candlesticks") or []:
        b, a = k["yes_bid"], k["yes_ask"]
        out.append((r.ticker, k["end_period_ts"], num(b.get("close", b.get("close_dollars"))),
                    num(a.get("close", a.get("close_dollars")))))
    return out


# 2025 first, then late 2024, then the 2026 test period, then the thin early markets.
def order(g):
    month = g[0][0]
    return (0 if month[:4] == "2025" else 1 if "2024-07" <= month < "2025" else 2 if month >= "2026" else 3, -int(month.replace("-", "")), g[0][1])


t0 = time.time()
groups = sorted(m.groupby([m.date.dt.strftime("%Y-%m"), "city"]), key=order)
with ThreadPoolExecutor(10) as ex:
    for (month, city), g in groups:
        f = OUT / f"{city}_{month}.parquet"
        if f.exists():
            continue
        got = list(ex.map(pull, g.itertuples()))
        d = pd.DataFrame([r for x in got for r in x], columns=["ticker", "end_ts", "bid", "ask"])
        d.to_parquet(f)
        print(f"{f.name} markets={len(g)} empty={sum(not x for x in got)} rows={len(d)} nulls={d.bid.isna().sum()} throttled={c.throttled} {time.time()-t0:.0f}s", flush=True)
