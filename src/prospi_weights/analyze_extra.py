"""Aligned-window comparison, named weighting schemes and paired bootstrap tests.

The first pass (analyze.py) showed that S1 cards look at seasons Y-1 .. Y-4 and S2
cards at Y (the season in progress) .. Y-3.  Here every card is re-aligned so that
"lag 0" means the newest season the game appears to use (S1: Y-1, S2: Y), then:

  * free-weight windows of N = 1..5 seasons are compared by player-grouped CV
    squared error, with paired player-bootstrap differences between neighbours;
  * named schemes (equal, 4-3-2-1, geometric decay with fitted ratio, ...) are scored;
  * a "complete history" subset (enough playing time in every one of the 4 seasons)
    gives free weights without any missing-season renormalisation.

Usage: python -m prospi_weights.analyze_extra [--group regular]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from . import weights as W
from .analyze import (BAT_METRICS, PIT_METRICS, RATING_COL, league_means, load_league,
                      screen_metrics, season_arrays)

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"


def aligned(df: pd.DataFrame, fn, den, league, shrink, n_lags=5):
    """Stats and counts with lag 0 = newest season used by the game (S1: Y-1, S2: Y)."""
    out_s = np.zeros((len(df), n_lags))
    out_c = np.zeros((len(df), n_lags))
    for half, shift in (("S1", 1), ("S2", 0)):
        m = (df["half"] == half).to_numpy()
        if not m.any():
            continue
        s, c = season_arrays(df[m], fn, den, list(range(shift, shift + n_lags)), league, shrink)
        out_s[m], out_c[m] = s, c
    return out_s, out_c


def cv_sq_errors(stats, counts, y, groups, scheme, pooled, folds=5, seed=0):
    """Per-card squared CV error. scheme: None = free weights, else a fixed weight vector."""
    ids = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    fold_of = {g: i % folds for i, g in enumerate(ids)}
    f = np.array([fold_of[g] for g in groups])
    err = np.full(len(y), np.nan)
    for k in range(folds):
        tr, te = f != k, f == k
        if scheme is None:
            fit = W.fit_weights(stats[tr], counts[tr], y[tr], pooled, starts=3, seed=seed + k)
            w = fit.weights
        else:
            w = scheme
        x = W.index_from(stats[tr], counts[tr], w, pooled)
        ok = ~np.isnan(x)
        A = np.vstack([np.ones(ok.sum()), x[ok]]).T
        coef, *_ = np.linalg.lstsq(A, y[tr][ok], rcond=None)
        xt = W.index_from(stats[te], counts[te], w, pooled)
        err[te] = (y[te] - (coef[0] + coef[1] * xt)) ** 2
    return err


def mask_window(stats, counts, n):
    s, c = stats.copy(), counts.copy()
    s[:, n:] = 0
    c[:, n:] = 0
    return s, c


def paired_boot(e_a, e_b, groups, reps=400, seed=1):
    """Mean(e_a - e_b) with a player-bootstrap 95% CI (negative = a is better)."""
    ok = ~np.isnan(e_a) & ~np.isnan(e_b)
    ids = np.unique(groups[ok])
    idx = {g: np.where(ok & (groups == g))[0] for g in ids}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        pick = rng.choice(ids, len(ids), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        diffs.append(np.mean(e_a[rows] - e_b[rows]))
    return float(np.mean((e_a - e_b)[ok])), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def geometric(delta, n, width=5):
    w = np.zeros(width)
    w[:n] = delta ** np.arange(n)
    return w / w.sum()


def best_geometric(stats, counts, y, groups, pooled, n=4):
    def loss(d):
        e = cv_sq_errors(stats, counts, y, groups, geometric(d, n), pooled)
        return np.nanmean(e)

    r = minimize_scalar(loss, bounds=(0.2, 1.0), method="bounded", options={"xatol": 0.01})
    return float(r.x), float(np.sqrt(r.fun))


def run_cell(df, kind, rating, metric, fn, den, league, shrink, pooled, reps):
    y = df[RATING_COL[rating]].to_numpy(float)
    groups = df["name"].map(lambda n: "".join(str(n).split())).to_numpy()
    stats, counts = aligned(df, fn, den, league, shrink)
    have = (counts[:, :5] > 0).any(axis=1)
    stats, counts, y, groups = stats[have], counts[have], y[have], groups[have]
    out = {"metric": metric, "n_cards": int(have.sum()), "windows": {}, "schemes": {}}
    errs = {}
    for n in range(1, 6):
        s, c = mask_window(stats, counts, n)
        errs[f"free N={n}"] = cv_sq_errors(s, c, y, groups, None, pooled)
        out["windows"][n] = float(np.sqrt(np.nanmean(errs[f"free N={n}"])))
    fixed = {
        "equal 4": np.array([1, 1, 1, 1, 0.0]) / 4,
        "4-3-2-1": np.array([4, 3, 2, 1, 0.0]) / 10,
        "5-4-3-2-1": np.array([5, 4, 3, 2, 1.0]) / 15,
        "3-2-1": np.array([3, 2, 1, 0, 0.0]) / 6,
        "newest only": np.array([1, 0, 0, 0, 0.0]),
    }
    for name, w in fixed.items():
        errs[name] = cv_sq_errors(stats, counts, y, groups, w, pooled)
        out["schemes"][name] = float(np.sqrt(np.nanmean(errs[name])))
    d4, r4 = best_geometric(stats, counts, y, groups, pooled, 4)
    d5, r5 = best_geometric(stats, counts, y, groups, pooled, 5)
    out["geometric"] = {"4 seasons": {"delta": d4, "cv_rmse": r4, "weights": geometric(d4, 4)[:4].round(3).tolist()},
                        "5 seasons": {"delta": d5, "cv_rmse": r5, "weights": geometric(d5, 5).round(3).tolist()}}
    out["paired"] = {}
    for a, b in (("free N=4", "free N=3"), ("free N=5", "free N=4"), ("free N=4", "free N=2"),
                 ("free N=4", "4-3-2-1"), ("free N=4", "equal 4")):
        out["paired"][f"{a} - {b}"] = paired_boot(errs[a], errs[b], groups, reps)
    # complete-history subset: enough playing time in each of the newest 4 seasons
    need = 100 if den in ("PA", "AB", "BF") else 12
    full = (counts[:, :4] >= need).all(axis=1)
    out["complete_n"] = int(full.sum())
    if full.sum() >= 60:
        s, c = mask_window(stats[full], counts[full], 4)
        fit = W.fit_weights(s[:, :4], c[:, :4], y[full], pooled)
        lo, hi, _ = W.bootstrap(s[:, :4], c[:, :4], y[full], groups[full], pooled, reps=min(reps, 150))
        out["complete_weights"] = {"weights": fit.weights.round(3).tolist(), "lo": lo.round(3).tolist(),
                                   "hi": hi.round(3).tolist(), "r2": round(fit.r2, 3)}
    # free weights over the 5 aligned lags with bootstrap CI, by half
    for half in ("S1", "S2"):
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="regular")
    ap.add_argument("--reps", type=int, default=300)
    args = ap.parse_args()
    summary = json.loads((RES / f"summary_{args.group}.json").read_text())
    result = {}
    for kind, metrics in (("batter", BAT_METRICS), ("pitcher", PIT_METRICS)):
        df = pd.read_csv(PROC / f"{kind}s.csv")
        league_raw = load_league(kind)
        for rating, mets in metrics.items():
            cfg = summary[f"{kind}.{rating}"]
            fn, den = mets[cfg["metric"]]
            lg = league_means(league_raw, fn, den, None, range(2019, 2027))
            base = df[(df["group"] == args.group) & (df["matched_years"] > 0)].copy()
            if kind == "pitcher" and rating == "stamina":
                base = base[base["pos"] == "先"]
            cell = run_cell(base, kind, rating, cfg["metric"], fn, den, lg, cfg["shrink"], cfg["pooled"], args.reps)
            result[f"{kind}.{rating}"] = cell
            print(kind, rating, {k: round(v, 3) for k, v in cell["windows"].items()}, flush=True)
    (RES / f"aligned_{args.group}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
