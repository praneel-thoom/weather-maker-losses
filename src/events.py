"""Event study: maker gain around each hourly reading, by station type and size of surprise."""
import sys

import numpy as np
import pandas as pd

import weather as W
from model import ci, load, VAL_END, TEST_END


end = TEST_END if "--test" in sys.argv else VAL_END
d = load(end=end)
if "--test" in sys.argv:
    d = d[d.date > VAL_END]
d["station"] = np.where(d.city == "NYC", "New York (hourly only)", "Airports (5-minute feed)")
# Attach the surprise of the reading being released around this minute, even before it was public: this
# is for describing what happened, never a model input.
sur = pd.concat([W.surprises(c, W.load_obs(c), W.load_lamp(c)).assign(city=c)[["city", "valid", "surprise"]] for c in W.TZ]).rename(columns={"surprise": "event_surprise"})
near = d.since_obs.where(d.since_obs < 45, d.since_obs - 60)  # -15 .. 44
d["rel"] = near
d["valid"] = d["T"] - pd.to_timedelta(near, unit="m")
d = d.merge(sur, on=["city", "valid"], how="left")
d["bucket"] = pd.cut(d.event_surprise.abs(), [-.1, .75, 1.75, 99], labels=["under 1°F", "1 to 1.7°F", "over 1.7°F"])
tag = "test" if "--test" in sys.argv else "dev"
a = d.groupby(["station", "rel"]).apply(ci, include_groups=False).reset_index()
a.to_csv(f"results/event_minute_{tag}.csv", index=False)
d["window"] = pd.cut(d.rel, [-16, -1, 0, 5, 14, 44], labels=["15 min before", "reading minute", "1-5 min after", "6-14 after", "15-44 after"])
b = d.groupby(["station", "window", "bucket"], observed=True).apply(ci, include_groups=False).reset_index()
b.to_csv(f"results/event_surprise_{tag}.csv", index=False)
print(a[a.rel.between(-6, 12)].round(2).to_string()); print(b.round(2).to_string())
