"""Download station reports and archived LAMP forecasts from the Iowa Environmental Mesonet.

One request at a time with a pause, because the service limits each address to one per second.
"""
import sys
import time
from pathlib import Path

import requests

STATIONS = {"NYC": "NYC", "CHI": "MDW", "MIA": "MIA", "AUS": "AUS"}
IEM = "https://mesonet.agron.iastate.edu/cgi-bin/request"


def fetch(url, params, out: Path):
    if out.exists():
        return
    for attempt in range(8):
        r = requests.get(url, params=params, timeout=300)
        if r.ok and r.text.startswith(("station", "runtime")):
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(r.text)
            print(out, len(r.text) // 1000, "kB", flush=True)
            time.sleep(1.5)
            return
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"{out}: {r.status_code} {r.text[:200]}")


what = sys.argv[1]
for year in range(2022, 2027):
    for half in (1, 2):
        a = f"{year}-{'01-01' if half == 1 else '07-01'}T00:00Z"
        b = f"{year}-07-01T00:00Z" if half == 1 else f"{year + 1}-01-01T00:00Z"
        if a < "2022-07" or a > "2026-12":
            continue
        for city, st in STATIONS.items():
            if what == "obs":
                fetch(f"{IEM}/asos.py", {"station": st, "data": ["tmpf", "metar"], "sts": a, "ets": b, "tz": "UTC",
                      "format": "onlycomma", "report_type": ["1", "3", "4"]}, Path(f"data/obs/{city}_{year}_{half}.csv"))
            else:
                fetch(f"{IEM}/mos.py", {"station": "K" + st, "model": "LAV", "sts": a, "ets": b, "format": "csv"},
                      Path(f"data/lamp/{city}_{year}_{half}.csv"))
