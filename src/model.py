"""Train on early dates, set thresholds on validation dates, and score the untouched test dates.

Usage: python src/model.py            validation only, safe while developing
       python src/model.py --test     final run on the test period
"""
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

TRAIN_END, VAL_END, TEST_END = "2025-08-31", "2025-12-31", "2026-11-30"
Y = "gain_5_10"
SKIPS = [.1, .2, .3, .4, .5]
CLOCK = ["since_obs", "since_dsm", "hour_local", "run_age"]
MARKET = ["mid", "spread", "stale", "s_chg1", "s_chg5", "s_chg15", "s_chg60", "l_vol5", "l_vol30", "s_imb5", "s_imb30",
          "cnt5", "cnt30", "vola", "l_ev5", "l_ev30", "side", "s_mid"]
WEATHER = ["s_shift", "s_unpriced", "s_fair_gap", "abs_surprise", "surprise", "miss", "sd", "c_lo", "c_hi", "room", "dsm_gap", "abs_left_over"]
GROUPS = {"clock only": CLOCK, "market only": MARKET, "weather only": WEATHER, "clock + market": CLOCK + MARKET,
          "all": CLOCK + MARKET + WEATHER}


def load(panel=None, end=TEST_END):
    panel = panel or os.environ.get("PANEL", "data/panel")
    fs = [f for f in sorted(Path(panel).glob("*.parquet")) if f.stem[4:] <= end[:7]]
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    d = d[d.mid.between(.05, .95) & (d.date <= end) & d[Y].notna()].copy()
    s = d.side
    # "s_" inputs are flipped so that positive always means good for this side of the quote.
    for k in ("chg1", "chg5", "chg15", "chg60"):
        d["s_" + k] = s * d[k]
    d["s_imb5"], d["s_imb30"] = s * d.sgn5 / (d.vol5 + 50), s * d.sgn30 / (d.vol30 + 50)
    d["s_mid"] = s * (d.mid - .5)
    d["s_shift"], d["s_unpriced"], d["s_fair_gap"] = s * d.fair_shift, s * d.unpriced, s * (d.fair - d.mid)
    d["abs_surprise"], d["abs_left_over"] = d.surprise.abs(), d.left_over.abs()
    d["c_lo"], d["c_hi"] = d.dist_lo.clip(-15, 15), d.dist_hi.clip(-15, 15)
    d["dsm_gap"] = d.dsm_high - d.mu
    d["room"] = d.mu - d.high_so_far
    for a, b in (("vol5", "l_vol5"), ("vol30", "l_vol30"), ("ev_vol5", "l_ev5"), ("ev_vol30", "l_ev30")):
        d[b] = np.log1p(d[a])
    return d.sort_values(["T", "ticker", "side"]).reset_index(drop=True)


def rules(d):
    """Risk scores for the simple rules: higher means pull the quote sooner."""
    after = (d.since_obs - 1) % 60  # 0 in the first minute anyone could see the reading
    fresh = d.last_valid.notna() & (d["T"] - d.last_valid < pd.Timedelta(minutes=15))
    return {"minutes after a reading": -after.astype(float),
            "one-sided trading": -d.s_imb5,
            "outdated quotes": np.where(fresh, -d.s_unpriced.fillna(0), 0) + 1e-6 * d.stale,
            # Added on 2025 data: both kinds of scheduled news, and the simplest price-only rule.
            "minutes after a reading or bulletin": -np.minimum(after, np.where(d.since_dsm >= 0, d.since_dsm, 999)).astype(float),
            "narrow spreads": -d.spread.round(4)}


def cut(score, size, frac):
    """Threshold that skips `frac` of contracts."""
    o = np.argsort(-score, kind="stable")
    c = np.cumsum(size[o]) / size.sum()
    return score[o][min(np.searchsorted(c, frac), len(o) - 1)]


def fit(tr, va, cols, seeds=3):
    # Weight by contracts, damped so a few huge fills do not dominate; clip extreme outcomes in training only.
    w = lambda x: np.sqrt(np.minimum(x["size"], 2000))
    p = dict(objective="l2", learning_rate=.03, num_leaves=31, min_data_in_leaf=2000, feature_fraction=.7, bagging_fraction=.7,
             bagging_freq=1, lambda_l2=20, verbose=-1, num_threads=4)
    A = lgb.Dataset(tr[cols], tr[Y].clip(-.3, .3), weight=w(tr))
    B = lgb.Dataset(va[cols], va[Y].clip(-.3, .3), weight=w(va), reference=A)
    return [lgb.train({**p, "seed": s}, A, 1200, valid_sets=[B], callbacks=[lgb.early_stopping(60, verbose=False)]) for s in range(seeds)]


def linear(tr, cols):
    """Ridge regression on standardized inputs, as a check on whether trees are needed."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), Ridge(100))
    m.fit(tr[cols].fillna(0), tr[Y].clip(-.3, .3), ridge__sample_weight=np.sqrt(np.minimum(tr["size"], 2000)))
    return lambda x: m.predict(x[cols].fillna(0))


def predict(ms, d, cols):
    return np.mean([m.predict(d[cols]) for m in ms], axis=0)


def daily(d, keep, y=Y):
    g = d["size"] * d[y].fillna(0)
    return pd.DataFrame({"gain": g, "n": d["size"], "kgain": g * keep, "kn": d["size"] * keep}).groupby(d.date.values).sum()


def boot(day, reps=4000, seed=0):
    """Resample whole days. Returns stats for quoting always, and for quoting with the policy."""
    r = np.random.default_rng(seed)
    a = day.to_numpy()
    ix = r.integers(0, len(a), (reps, len(a)))
    def stat(s):
        g, n, kg, kn = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
        return dict(base_cents=100 * g / n, kept_cents=100 * kg / kn, lift_cents=100 * (kg / kn - g / n), skipped_cents=100 * (g - kg) / np.maximum(n - kn, 1e-9),
                    total_change=kg - g, total_change_pct=100 * (kg - g) / np.abs(g), skipped=1 - kn / n)
    pt, bs = stat(a.sum(0)), stat(a[ix].sum(1))
    return {k: (float(pt[k]), *np.percentile(bs[k], [2.5, 97.5]).tolist()) for k in pt}


def ci(x, y="gain_5_10", reps=2000):
    g = pd.DataFrame({"g": x["size"] * x[y].fillna(0), "n": x["size"]}).groupby(x.date.values).sum().to_numpy()
    ix = np.random.default_rng(0).integers(0, len(g), (reps, len(g)))
    b = g[ix].sum(1)
    b = 100 * b[:, 0] / b[:, 1]
    return pd.Series({"cents": 100 * g[:, 0].sum() / g[:, 1].sum(), "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5), "contracts": g[:, 1].sum(), "days": len(g)})


if __name__ == "__main__":
    final = "--test" in sys.argv
    d = load(end=TEST_END if final else VAL_END)
    tr, va = d[d.date <= TRAIN_END], d[(d.date > TRAIN_END) & (d.date <= VAL_END)]
    te = d[d.date > VAL_END] if final else va
    print(f"train {len(tr):,} rows {tr.date.nunique()} days | validate {len(va):,} rows {va.date.nunique()} days | scoring {len(te):,} rows {te.date.nunique()} days", flush=True)
    S = {k: (np.asarray(rules(va)[k], float), np.asarray(rules(te)[k], float)) for k in rules(va)}
    lin = linear(tr, GROUPS["all"])
    S["linear model, all"] = (-lin(va), -lin(te))
    imp = None
    groups = {"all": GROUPS["all"]} if os.environ.get("QUICK") else GROUPS
    for name, cols in groups.items():
        ms = fit(tr, va, cols)
        S["LightGBM, " + name] = (predict(ms, va, cols) * -1, predict(ms, te, cols) * -1)
        if name == "all":
            imp = pd.Series(np.mean([m.feature_importance("gain") for m in ms], axis=0), cols).sort_values(ascending=False)
        print("fitted", name, [m.best_iteration for m in ms], flush=True)
    out, scores = [], te[["T", "ticker", "side", "city", "date", "size"]].copy()
    for name, (sv, st) in S.items():
        scores[name] = st
        for f in SKIPS:
            thr = cut(sv, va["size"].to_numpy(), f)
            r = boot(daily(te, st < thr))
            out.append({"policy": name, "target_skip": f, "threshold": thr, **{f"{k}{s}": v for k, t in r.items() for s, v in zip(("", "_lo", "_hi"), t)}})
    # Paired comparison with the best rule, chosen on validation at the 20% skip.
    names = list(rules(va))
    val_total = {n: (daily(va, S[n][0] < cut(S[n][0], va["size"].to_numpy(), .2))).kgain.sum() for n in names}
    best = max(val_total, key=val_total.get)
    keep = {n: S[n][1] < cut(S[n][0], va["size"].to_numpy(), .2) for n in (best, "LightGBM, all", "LightGBM, clock + market", "linear model, all") if n in S}
    A = {n: daily(te, k)[["kgain", "kn"]].to_numpy() for n, k in keep.items()}
    ix = np.random.default_rng(1).integers(0, len(A[best]), (4000, len(A[best])))
    base = te["size"].mul(te[Y]).sum()
    comp = []
    for n in list(keep)[1:]:
        if n == best:
            continue
        f = lambda i: np.array([100 * (A[n][i, 0].sum(-1) / A[n][i, 1].sum(-1) - A[best][i, 0].sum(-1) / A[best][i, 1].sum(-1)), 100 * (A[n][i, 0].sum(-1) - A[best][i, 0].sum(-1)) / base])
        p, b = f(np.arange(len(A[best]))), np.percentile(f(ix), [2.5, 97.5], axis=1)
        comp.append(dict(model=n, versus=best, cents_better=p[0], cents_lo=b[0, 0], cents_hi=b[1, 0], total_pct_better=p[1], total_lo=b[0, 1], total_hi=b[1, 1]))
    comp = pd.DataFrame(comp)
    out = pd.DataFrame(out)
    tag = ("test" if final else "val") + os.environ.get("TAG", "")
    Path("results").mkdir(exist_ok=True)
    out.to_csv(f"results/policies_{tag}.csv", index=False)
    comp.to_csv(f"results/model_vs_rule_{tag}.csv", index=False)
    print(comp.round(3).to_string())
    scores.to_parquet(f"data/scores_{tag}.parquet")
    (imp / imp.sum()).to_csv(f"results/importance_{tag}.csv")
    print(out[out.target_skip == .2][["policy", "skipped", "base_cents", "kept_cents", "lift_cents", "lift_cents_lo", "lift_cents_hi", "skipped_cents", "total_change_pct"]].round(3).to_string())
    print((imp / imp.sum()).head(14).round(3).to_string())
