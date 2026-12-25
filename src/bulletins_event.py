"""Maker gain and volume by minute around the scheduled daily summary bulletin, and around hourly readings."""
import sys
import pandas as pd
from model import ci, load, VAL_END, TEST_END

test = "--test" in sys.argv
d = load(end=TEST_END if test else VAL_END)
if test:
    d = d[d.date > VAL_END]
x = d[d.since_dsm.between(-15, 20)]
r = x.groupby("since_dsm").apply(ci, include_groups=False).reset_index()
r.to_csv(f"results/event_bulletin_{'test' if test else 'dev'}.csv", index=False)
print(r.round(2).to_string())
