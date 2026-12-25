"""List every daily-high market in the four cities, past and recent.

Markets from before the KX prefix (HIGHNY and so on) are filed under the KX series."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from kalshi import Client

SERIES = {"KXHIGHNY": "NYC", "KXHIGHCHI": "CHI", "KXHIGHMIA": "MIA", "KXHIGHAUS": "AUS"}
KEEP = ["ticker", "event_ticker", "open_time", "close_time", "strike_type", "floor_strike",
        "cap_strike", "expiration_value", "result", "volume_fp", "rules_primary"]
c = Client(rate=1.5)


def pull(job):
    path, series = job
    cache = Path(f"data/markets/{path.replace('/', '_')}_{series}.json")
    if cache.exists():
        return json.loads(cache.read_text())
    out = [{**{k: m.get(k) for k in KEEP}, "series": series, "src": path}
            for m in c.pages(path, "markets", series_ticker=series, limit=1000)]
    print(path, series, len(out), flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


jobs = [(p, s) for p in ("historical/markets", "markets") for k in SERIES for s in [k]]
with ThreadPoolExecutor(3) as ex:
    rows = [r for x in ex.map(pull, jobs) for r in x]
df = pd.DataFrame(rows).drop_duplicates("ticker")
df["city"] = df.series.map(lambda s: SERIES.get(s) or SERIES["KX" + s])
df["date"] = pd.to_datetime(df.event_ticker.str.extract(r"-(\d\d[A-Z]{3}\d\d)")[0], format="%y%b%d", errors="coerce")
for k in ("volume_fp", "floor_strike", "cap_strike"):
    df[k] = pd.to_numeric(df[k], errors="coerce")
df["source"] = df.rules_primary.str.extract(r"according to (?:the )?(.*?)(?:,| then|$)", flags=re.I)[0]
df.to_parquet("data/markets.parquet")
print(len(df), "throttled", c.throttled)
print(df.groupby(["city", "series", "src"]).agg(n=("ticker", "size"), first=("date", "min"), last=("date", "max"), vol=("volume_fp", "sum")))
print(df.groupby(df.date.dt.to_period("Q")).agg(n=("ticker", "size"), vol=("volume_fp", "sum")))
print(df.groupby("source").date.agg(["size", "min", "max"]))
print(df.strike_type.value_counts(), df.isna().sum())
