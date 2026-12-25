"""Headline numbers for the write-up, in dollars and at matched volume."""
import numpy as np
import pandas as pd
from model import cut, daily, load, VAL_END

d = load()
d = d[d.date > VAL_END].reset_index(drop=True)
s = pd.read_parquet("data/scores_test_main.parquet")
assert len(d) == len(s)
n = d["size"].to_numpy()
p = pd.read_csv("results/policies_test.csv")
print("contracts", n.sum(), "minutes x quotes", len(d), "days", d.date.nunique(), "base $", (d.gain_5_10 * n).sum())
for k in ("LightGBM, all", "minutes after a reading or bulletin", "minutes after a reading"):
    thr = p[(p.policy == k) & (p.target_skip == .2)].threshold.iloc[0]
    keep = (s[k] < thr).to_numpy()
    print(k, "skipped", round(1 - n[keep].sum() / n.sum(), 3), "kept $", round((d.gain_5_10 * n)[keep].sum()), "skipped $", round((d.gain_5_10 * n)[~keep].sum()))
print("matched volume (threshold set on test volume only, descriptive)")
rows = []
for f in np.arange(.05, .75, .05):
    r = {"skip": round(f, 2)}
    for k in ("LightGBM, all", "minutes after a reading or bulletin", "narrow spreads", "one-sided trading"):
        keep = s[k].to_numpy() < cut(s[k].to_numpy(), n, f)
        r[k] = 100 * (d.gain_5_10 * n)[keep].sum() / n[keep].sum(); r[k + " $"] = (d.gain_5_10 * n)[keep].sum(); r[k + " skip"] = 1 - n[keep].sum() / n.sum()
    rows.append(r)
r = pd.DataFrame(rows); r.to_csv("results/matched_test.csv", index=False); print(r.round(3).to_string())
f = 1 - n[(s["LightGBM, all"] < cut(s["LightGBM, all"].to_numpy(), n, .21)).to_numpy()].sum() / n.sum()
