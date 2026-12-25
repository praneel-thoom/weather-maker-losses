"""Draw the README charts from the saved result tables."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, GREY, INK, SOFT = "#257de0", "#b5b5ac", "#191919", "#666666"
OUT = Path("figures")
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2", "xtick.color": SOFT, "ytick.color": SOFT, "axes.labelcolor": SOFT,
                     "figure.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight"})


def title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=12, pad=12)


# 1. Gain by minute around the hourly reading
e = pd.read_csv("results/event_minute_test.csv")
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), sharey=True)
for ax, (key, name) in zip(axes, (("New York", "New York: hourly readings only"), ("Airports", "Chicago, Miami, Austin: also every 5 minutes"))):
    x = e[e.station.str.startswith(key) & e.rel.between(-10, 15)]
    bad = x.hi < 0  # the whole interval is below zero
    ax.bar(x.rel, x.cents, color=[BLUE if b else GREY for b in bad], width=.78)
    ax.errorbar(x.rel, x.cents, yerr=[x.cents - x.lo, x.hi - x.cents], fmt="none", ecolor=SOFT, elinewidth=.7)
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set_xlabel("Minutes since the station took its reading")
    title(ax, name)
axes[0].set_ylabel("Maker gain, cents per contract")
fig.savefig(OUT / "gain_by_minute.png")

# 2. Gain against volume given up
p = pd.read_csv("results/policies_test.csv")
fig, ax = plt.subplots(figsize=(8, 4.3))
for key, name, col in (("LightGBM, all", "LightGBM", BLUE), ("minutes after a reading or bulletin", "Simple rule", GREY)):
    x = p[p.policy == key].sort_values("skipped")
    ax.errorbar(100 * x.skipped, x.kept_cents, yerr=[x.kept_cents - x.kept_cents_lo, x.kept_cents_hi - x.kept_cents], color=col, marker="o", lw=2, elinewidth=1)
    ax.annotate(name, (100 * x.skipped.iloc[-1], x.kept_cents.iloc[-1]), xytext=(9, -3), textcoords="offset points", color=INK)
base = p.base_cents.iloc[0]
ax.axhline(base, color=SOFT, ls="--", lw=1)
ax.annotate(f"Always quote ({base:.2f})", (62, base), xytext=(0, -13), textcoords="offset points", color=SOFT)
ax.set(xlim=(0, 76), ylim=(0, 1.3), xlabel="Share of volume given up, %", ylabel="Maker gain, cents per contract kept")
title(ax, "The model keeps improving; the rule stalls near 0.4 cents")
fig.savefig(OUT / "gain_vs_volume.png")

# 3. Improvement by month
r = pd.read_csv("results/robustness_test.csv")
x = r[(r.policy == "LightGBM, all") & r.cut.str.startswith("month")]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(range(len(x)), x.lift_cents, color=BLUE, width=.65)
ax.errorbar(range(len(x)), x.lift_cents, yerr=[x.lift_cents - x.lift_cents_lo, x.lift_cents_hi - x.lift_cents], fmt="none", ecolor=SOFT, elinewidth=1)
ax.set_xticks(range(len(x)), [pd.Timestamp(m[6:] + "-01").strftime("%b") for m in x.cut])
ax.set_ylabel("Improvement, cents per contract")
title(ax, "LightGBM raised gain per contract in every month of 2026")
fig.savefig(OUT / "improvement_by_month.png")
