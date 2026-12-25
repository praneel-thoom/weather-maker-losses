"""Turn raw station reports and LAMP runs into a table of readings and surprises.

Every row carries `known`, the time we assume the public could have it. Nothing downstream
may use a row before `known`.
"""
import os
import re

import numpy as np
import pandas as pd

TZ = {"NYC": "America/New_York", "CHI": "America/Chicago", "MIA": "America/New_York", "AUS": "America/Chicago"}
STD = {"NYC": -5, "CHI": -6, "MIA": -5, "AUS": -6}  # the climate day runs on standard time all year
SCHEDULED_MINUTE = {"NYC": 51, "CHI": 53, "MIA": 53, "AUS": 53}
OBS_LAG = pd.Timedelta(minutes=int(os.environ.get("OBS_LAG", 3)))    # assumed delay from observation to public report. In New York, trading
                                     # picks up about 70 seconds after the reading and peaks at 2 minutes.
LAMP_LAG = pd.Timedelta(minutes=60)  # assumed delay from model run to public bulletin
DSM_LAG = pd.Timedelta(minutes=2)    # the archive's issue time is to the minute; allow one more for delivery
# Afternoon issue times, minutes after midnight standard time, read off bulletins from before September 2025.
# Austin's follows the local clock instead, so its two entries are local clock time.
DSM_SCHEDULE = {"NYC": [15 * 60 + 15, 16 * 60 + 15], "CHI": [15 * 60 + 16, 16 * 60 + 16],
                "MIA": [15 * 60 + 11, 16 * 60 + 11], "AUS": [16 * 60 + 16, 17 * 60 + 16]}
T_GROUP = re.compile(r"\bT([01])(\d{3})[01]\d{3}\b")
MAX6 = re.compile(r"\b1([01])(\d{3})\b")


def c2f(c):
    return c * 9 / 5 + 32


def load_obs(city, root="data/obs"):
    import glob
    d = pd.concat([pd.read_csv(f, na_values="M", low_memory=False) for f in sorted(glob.glob(f"{root}/{city}_*.csv"))])
    d["valid"] = pd.to_datetime(d.valid, utc=True)
    d = d.drop_duplicates(["valid", "metar"]).sort_values("valid")
    d["five"] = d.metar.str.contains("MADISHF", na=False)
    g = d.metar.str.extract(T_GROUP)
    t = c2f(np.where(g[0] == "1", -1, 1) * pd.to_numeric(g[1]) / 10)
    d["temp"] = np.where(d.five | d.tmpf.isna(), t, d.tmpf)
    rmk = d.metar.str.extract(r"RMK(.*)$")[0].where(~d.five, "")
    g = rmk.str.extract(MAX6)
    d["max6"] = np.where(d.valid.dt.hour.isin([5, 11, 17, 23]), c2f(np.where(g[0] == "1", -1, 1) * pd.to_numeric(g[1]) / 10), np.nan)
    d = d[d.temp.between(-40, 125)]
    d["hourly"] = ~d.five & (d.valid.dt.minute == SCHEDULED_MINUTE[city])
    d["known"] = d.valid + OBS_LAG
    d["climate_day"] = (d.valid + pd.Timedelta(hours=STD[city])).dt.date
    return d[["valid", "known", "temp", "max6", "five", "hourly", "climate_day"]].reset_index(drop=True)


def load_lamp(city, root="data/lamp"):
    import glob
    d = pd.concat([pd.read_csv(f, usecols=["runtime", "ftime", "tmp"]) for f in sorted(glob.glob(f"{root}/{city}_*.csv"))])
    d["runtime"] = pd.to_datetime(d.runtime, utc=True, format="ISO8601")
    d["ftime"] = pd.to_datetime(d.ftime, utc=True, format="ISO8601")
    d["tmp"] = pd.to_numeric(d.tmp, errors="coerce")
    d = d.dropna().drop_duplicates(["runtime", "ftime"])
    d["known"] = d.runtime + LAMP_LAG
    return d.sort_values(["known", "ftime"]).reset_index(drop=True)


def load_dsm(city, path="data/dsm.parquet"):
    """Official running highs. A bulletin's high belongs to the climate day named in its text."""
    d = pd.read_parquet(path)
    d = d[d.city == city].copy()
    d["known"] = d.issued + DSM_LAG
    local = d.issued + pd.Timedelta(hours=STD[city])
    d["climate_day"] = local.dt.date
    d = d[(local.dt.day == d.day) & (local.dt.month == d.month)]  # drop after-midnight reports about yesterday
    return d.sort_values("known")[["issued", "known", "high", "climate_day"]].reset_index(drop=True)


def surprises(city, obs, lamp):
    """Hourly reading minus the newest forecast available before it, less last hour's miss."""
    h = obs[obs.hourly].drop_duplicates("valid").copy()
    h["ftime"] = h.valid.dt.ceil("h")
    x = h.merge(lamp[["ftime", "tmp", "known"]].rename(columns={"known": "fknown"}), on="ftime")
    x = x[x.fknown <= x.valid].sort_values("fknown").groupby("valid").tail(1).sort_values("valid")
    x["miss"] = x.temp - x.tmp
    prev = x.set_index("valid").miss
    x["prev_miss"] = prev.reindex(x.valid - pd.Timedelta(hours=1)).to_numpy()
    x["surprise"] = x.miss - x.prev_miss
    x = x[x.valid - x.fknown < pd.Timedelta(hours=13)]
    five = obs[obs.five][["valid", "temp"]].rename(columns={"temp": "last_five", "valid": "five_valid"})
    if len(five):  # what the five-minute feed already showed before this reading
        x = pd.merge_asof(x, five, left_on="valid", right_on="five_valid", allow_exact_matches=False, tolerance=pd.Timedelta(minutes=12))
        x["left_over"] = x.temp - x.last_five
    return x.reset_index(drop=True)


if __name__ == "__main__":
    for c in TZ:
        o, l = load_obs(c), load_lamp(c)
        s = surprises(c, o, l)
        print(c, "reports", len(o), "hourly", o.hourly.sum(), "five-min", o.five.sum(), "max6", o.max6.notna().sum(),
              "| runs", l.runtime.nunique(), "| surprises", len(s), "coverage", round(s.valid.dt.date.nunique() / o.valid.dt.date.nunique(), 3))
        print("   miss sd %.2f  surprise sd %.2f  bias %.2f  missing surprise %.3f" % (s.miss.std(), s.surprise.std(), s.surprise.mean(), s.surprise.isna().mean()))
        if "left_over" in s:
            print("   left-over sd %.2f, corr(surprise, temp change since 5-min) %.2f" % (s.left_over.std(), s[["surprise", "left_over"]].corr().iloc[0, 1]))
