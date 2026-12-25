"""Download every trade in the listed markets. Safe to stop and restart: one file per city-month."""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from kalshi import Client

c = Client(rate=16)
m = pd.read_parquet("data/markets.parquet")
m = m[(m.date >= "2022-12-01") & (m.date <= "2026-11-30") & ~(m.volume_fp == 0)]
OUT = Path("data/trades")
OUT.mkdir(parents=True, exist_ok=True)


def pull(job):
    ticker, close = job
    # Trades are split at the archive cutoff, so markets near it need both endpoints.
    paths = ["historical/trades"] if close < "2026-11-07" else ["markets/trades"] if close > "2026-11-11" else ["historical/trades", "markets/trades"]
    rows = []
    for p in paths:
        try:
            rows += [(t["trade_id"], ticker, t["created_time"], t["yes_price_dollars"], t["count_fp"],
                      t["taker_side"], t.get("is_block_trade")) for t in c.pages(p, "trades", ticker=ticker, limit=1000)]
        except requests.HTTPError as e:
            if e.response.status_code != 404:
                raise
    return rows


# Training and validation years first, the 2026 test period next, thin early markets last.
def order(g):
    month = g[0][0]
    return ({"2025": 0, "2024": 1, "2026": 2}.get(month[:4], 3), -int(month.replace("-", "")), g[0][1])


t0, total = time.time(), 0
groups = sorted(m.groupby([m.date.dt.strftime("%Y-%m"), "city"]), key=order)
with ThreadPoolExecutor(12) as ex:
    for (month, city), g in groups:
        f = OUT / f"{city}_{month}.parquet"
        if f.exists():
            continue
        rows = [r for x in ex.map(pull, zip(g.ticker, g.close_time)) for r in x]
        d = pd.DataFrame(rows, columns=["trade_id", "ticker", "ts", "yes", "size", "taker", "block"]).drop_duplicates("trade_id")
        d["ts"] = pd.to_datetime(d.ts, utc=True, format="ISO8601")
        d["yes"], d["size"] = d.yes.astype(float), d["size"].astype(float)
        # Compare against the volume Kalshi reports, to catch missing trades.
        want, got = g.volume_fp.sum(), d["size"].sum()
        d.to_parquet(f)
        total += len(d)
        print(f"{f.name} markets={len(g)} trades={len(d)} volume={got:.0f}/{want:.0f} throttled={c.throttled} {time.time()-t0:.0f}s", flush=True)
