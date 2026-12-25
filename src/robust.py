"""Break the test result down, using the thresholds already frozen on validation."""
import sys

import numpy as np
import pandas as pd

from model import TEST_END, VAL_END, boot, daily, load

tag = "val" if "--val" in sys.argv else "test"
d = load(end=TEST_END if tag == "test" else VAL_END)
s = pd.read_parquet(f"data/scores_{tag}.parquet")
d = d[d.date >= s.date.min()].reset_index(drop=True)
assert len(d) == len(s) and (d.ticker.to_numpy() == s.ticker.to_numpy()).all()
p = pd.read_csv(f"results/policies_{tag}.csv")
rows = []
for name in ("LightGBM, all", "minutes after a reading or bulletin"):
    thr = p[(p.policy == name) & (p.target_skip == .2)].threshold.iloc[0]
    keep = (s[name] < thr).to_numpy()
    cuts = {"all": np.ones(len(d), bool)}
    cuts |= {f"city {c}": (d.city == c).to_numpy() for c in sorted(d.city.unique())}
    cuts |= {f"month {m}": (d.date.dt.strftime("%Y-%m") == m).to_numpy() for m in sorted(d.date.dt.strftime("%Y-%m").unique())}
    cuts |= {"before Aug 14 2026": (d.date < "2026-08-14").to_numpy(), "from Aug 14 2026": (d.date >= "2026-08-14").to_numpy(),
             "without Nov 2026": (d.date < "2026-11-01").to_numpy(), "bid side (maker bought YES)": (d.side == 1).to_numpy(), "ask side (maker sold YES)": (d.side == -1).to_numpy(),
             "small fills (under 50 contracts)": (d["size"] < 50).to_numpy(), "one-cent spread": (d.spread < .015).to_numpy(), "wider spread": (d.spread >= .015).to_numpy()}
    for k, m in cuts.items():
        if m.sum():
            rows.append({"policy": name, "cut": k, "outcome": "gain_5_10", **{a + b: v for a, t in boot(daily(d[m], keep[m]), 2000).items() for b, v in zip(("", "_lo", "_hi"), t)}})
    for y in ("gain_1", "gain_5", "gain_10", "gain_30", "gain_settle"):
        m = d[y].notna().to_numpy()
        rows.append({"policy": name, "cut": "all", "outcome": y, **{a + b: v for a, t in boot(daily(d[m], keep[m], y), 2000).items() for b, v in zip(("", "_lo", "_hi"), t)}})
r = pd.DataFrame(rows)
r.to_csv(f"results/robustness_{tag}.csv", index=False)
print(r[["policy", "cut", "outcome", "skipped", "base_cents", "kept_cents", "lift_cents", "lift_cents_lo", "lift_cents_hi", "total_change_pct", "total_change_pct_lo", "total_change_pct_hi"]].round(2).to_string())
