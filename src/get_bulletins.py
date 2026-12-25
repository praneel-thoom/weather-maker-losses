"""Download daily summary messages (DSM). They carry the station's official running high, and the
archive's link for each one holds its issue time."""
import re
import time
from pathlib import Path

import pandas as pd
import requests

URL = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
RAW = Path("data/bulletins")
RAW.mkdir(parents=True, exist_ok=True)
CITY = {"NYC": "NYC", "MDW": "CHI", "MIA": "MIA", "AUS": "AUS"}
ITEM = re.compile(r"&e=(\d{12})\".*?<pre>(.*?)</pre>", re.S)
BODY = re.compile(r"K\w{3} DS (?:(\d{4}) )?(\d\d)/(\d\d) (M|-?\d+?)(\d{4})?/")


def fetch(st, a, b, f):
    for k in range(8):
        try:
            r = requests.get(URL, params=dict(pil="DSM" + st, fmt="html", limit=9999, sdate=a, edate=b), timeout=100)
            if r.ok:
                f.write_text(r.text)
                print(f.name, len(r.text), flush=True)
                return
        except requests.RequestException:
            pass
        time.sleep(3 * (k + 1))
    raise RuntimeError(f.name)


rows = []
for st, city in CITY.items():
    for q in pd.period_range("2022Q4", "2026Q4", freq="Q"):
        f = RAW / f"DSM{st}_{q}.html"
        if not f.exists():
            fetch(st, f"{q.start_time:%Y-%m-%d}", f"{q.end_time + pd.Timedelta(days=1):%Y-%m-%d}", f)
            time.sleep(1.2)
        for when, text in ITEM.findall(f.read_text()):
            m = BODY.search(text)
            if m and m[4] != "M":
                rows.append((city, pd.Timestamp(when, tz="UTC"), int(m[2]), int(m[3]), float(m[4]), m[1]))
d = pd.DataFrame(rows, columns=["city", "issued", "day", "month", "high", "stamp"]).drop_duplicates()
d.to_parquet("data/dsm.parquet")
print(len(d))
for c, g in d.groupby("city"):
    g = g[g.issued.dt.hour.between(12, 23)]
    print(c, g.issued.dt.strftime("%H:%M").value_counts().head(10).to_dict())
