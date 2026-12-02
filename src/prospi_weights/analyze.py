"""Estimate the season-weighting behind Prospi A rating cards.

Usage:  python -m prospi_weights.analyze [--quick]
Reads data/processed/{batters,pitchers}.csv, writes results/*.csv|md|png.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import weights as W  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RAW = ROOT / "data" / "raw"

# rating -> list of (metric name, numerator expr, denominator column)
BAT_METRICS = {
    "meet": {
        "AVG": (lambda d: d["H"], "AB"),
        "H/PA": (lambda d: d["H"], "PA"),
        "1-K%": (lambda d: -d["SO"], "PA"),
        "AVG-ex-K (BABIP-like)": (lambda d: d["H"] - d["HR"], "AB"),
    },
    "power": {
        "HR/AB": (lambda d: d["HR"], "AB"),
        "ISO": (lambda d: d["TB"] - d["H"], "AB"),
        "SLG": (lambda d: d["TB"], "AB"),
        "HR/PA": (lambda d: d["HR"], "PA"),
    },
    "speed": {
        "SB/PA": (lambda d: d["SB"], "PA"),
        "(SB+CS)/PA": (lambda d: d["SB"] + d["CS"], "PA"),
        "(SB+3B)/PA": (lambda d: d["SB"] + d["3B"], "PA"),
        "3B/PA": (lambda d: d["3B"], "PA"),
    },
}
PIT_METRICS = {
    "stuff": {  # 球威
        "K%": (lambda d: d["SO"], "BF"),
        "K/IP": (lambda d: d["SO"], "IP"),
        "-HR/BF": (lambda d: -d["HR"], "BF"),
    },
    "control": {  # 制球
        "-BB%": (lambda d: -d["BB"], "BF"),
        "-(BB+HBP)%": (lambda d: -(d["BB"] + d["HBP"]), "BF"),
        "-BB/IP": (lambda d: -d["BB"], "IP"),
    },
    "stamina": {  # スタミナ
        "IP/G": (lambda d: d["IP"], "G"),
        "BF/G": (lambda d: d["BF"], "G"),
        "CG/G": (lambda d: d["CG"], "G"),
    },
}
STAT_NAMES = {"G", "PA", "AB", "H", "2B", "3B", "HR", "TB", "SB", "CS", "SH", "SF", "BB", "HBP", "SO", "GDP", "CG", "BF", "IP", "ER", "SV", "HLD"}
RATING_COL = {"meet": "y_a", "power": "y_b", "speed": "y_c", "stuff": "y_a", "control": "y_b", "stamina": "y_c"}

WINDOWS = {
    "Y-1 only": [1],
    "Y-1..Y-2": [1, 2],
    "Y-1..Y-3": [1, 2, 3],
    "Y-1..Y-4": [1, 2, 3, 4],
    "Y-1..Y-5": [1, 2, 3, 4, 5],
    "Y only": [0],
    "Y..Y-1": [0, 1],
    "Y..Y-2": [0, 1, 2],
    "Y..Y-3": [0, 1, 2, 3],
    "Y..Y-4": [0, 1, 2, 3, 4],
}


def season_arrays(df: pd.DataFrame, num_fn, den_col: str, lags: list[int], league: dict, shrink: float):
    """Return (stats, counts) arrays, league-adjusted and shrunk toward the league mean."""
    stats = np.zeros((len(df), len(lags)))
    counts = np.zeros((len(df), len(lags)))
    for j, k in enumerate(lags):
        suffix = f"_{k}"
        d = df[[c for c in df.columns if c.endswith(suffix) and c[: -len(suffix)] in STAT_NAMES]].copy()
        d.columns = [c[: -len(suffix)] for c in d.columns]
        n = d[den_col].to_numpy(dtype=float)
        num = num_fn(d).to_numpy(dtype=float)
        years = df["card_year"].to_numpy() - k
        base = np.array([league.get((int(y)), np.nan) for y in years])
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(n > 0, num / n, np.nan)
        adj = rate - base
        adj = adj * n / (n + shrink)  # shrink toward league average
        ok = (n > 0) & ~np.isnan(adj)
        stats[ok, j] = adj[ok]
        counts[ok, j] = n[ok]
    return stats, counts


def league_means(raw: pd.DataFrame, num_fn, den_col: str, cols: dict, years) -> dict:
    out = {}
    for y in years:
        d = raw[raw["year"] == y]
        out[int(y)] = num_fn(d).sum() / max(d[den_col].sum(), 1)
    return out


def load_league(kind: str) -> pd.DataFrame:
    from .build_dataset import BAT_COLS, PIT_COLS, load_npb

    if kind == "batter":
        return load_npb(RAW / "npb_bat.csv", BAT_COLS, False)
    return load_npb(RAW / "npb_pit.csv", PIT_COLS, True)


def screen_metrics(df, metrics, rating, league_raw, cols):
    """Single-season screen: which stat best explains the rating from the previous season?"""
    rows = []
    y = df[RATING_COL[rating]].to_numpy(float)
    for name, (fn, den) in metrics.items():
        lg = league_means(league_raw, fn, den, cols, range(2019, 2027))
        for lag in (0, 1, 2):
            s, c = season_arrays(df, fn, den, [lag], lg, shrink=0.0)
            ok = c[:, 0] > (60 if den in ("PA", "AB", "BF") else 8)
            if ok.sum() > 20:
                rows.append({"rating": rating, "metric": name, "lag": lag, "n": int(ok.sum()),
                             "r": float(np.corrcoef(s[ok, 0], y[ok])[0, 1])})
    return pd.DataFrame(rows)


def window_table(sub, fn, den, rating, league, shrink, pooled, boot_reps):
    y = sub[RATING_COL[rating]].to_numpy(float)
    groups = sub["name"].map(lambda n: "".join(str(n).split())).to_numpy()
    rows = []
    for wname, lags in WINDOWS.items():
        st, ct = season_arrays(sub, fn, den, lags, league, shrink)
        have = (ct > 0).any(axis=1)
        if have.sum() < 40:
            continue
        s2, c2, y2, g2 = st[have], ct[have], y[have], groups[have]
        if len(lags) == 1:
            fit = W.fit_weights(s2, c2, y2, pooled, starts=1)
            lo = hi = np.array([1.0])
        else:
            fit = W.fit_weights(s2, c2, y2, pooled)
            lo, hi = (W.bootstrap(s2, c2, y2, g2, pooled, reps=boot_reps)[:2] if boot_reps else (np.full(len(lags), np.nan),) * 2)
        cv = W.grouped_cv(s2, c2, y2, g2, pooled)
        eq = W.Fit(np.full(len(lags), 1 / len(lags)), 0, 0, 0, 0, 0)
        # equal-weight baseline: refit only the affine map
        x = W.index_from(s2, c2, eq.weights, pooled)
        ok = ~np.isnan(x)
        A = np.vstack([np.ones(ok.sum()), x[ok]]).T
        coef, *_ = np.linalg.lstsq(A, y2[ok], rcond=None)
        eq_rmse = float(np.sqrt(((y2[ok] - A @ coef) ** 2).mean()))
        rows.append({"window": wname, "lags": lags, "n_cards": int(have.sum()), "cv_rmse": cv,
                     "insample_r2": fit.r2, "equal_weight_rmse": eq_rmse,
                     "weights": [round(float(v), 3) for v in fit.weights],
                     "w_lo": [round(float(v), 3) for v in lo], "w_hi": [round(float(v), 3) for v in hi]})
    return pd.DataFrame(rows)


def tune(sub, fn, den, rating, league):
    best = None
    for shrink, pooled in itertools.product([0.0, 60.0, 150.0, 400.0], [False, True]):
        y = sub[RATING_COL[rating]].to_numpy(float)
        groups = sub["name"].map(lambda n: "".join(str(n).split())).to_numpy()
        st, ct = season_arrays(sub, fn, den, [1, 2, 3, 4], league, shrink)
        have = (ct > 0).any(axis=1)
        cv = W.grouped_cv(st[have], ct[have], y[have], groups[have], pooled)
        if best is None or cv < best[0]:
            best = (cv, shrink, pooled)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--kind", choices=["batter", "pitcher", "both"], default="both")
    ap.add_argument("--group", default="regular")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)
    reps = 0 if args.quick else 150
    summary: dict = {}
    for kind, metrics in (("batter", BAT_METRICS), ("pitcher", PIT_METRICS)):
        if args.kind not in ("both", kind):
            continue
        path = PROC / f"{kind}s.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        league_raw = load_league(kind)
        for rating, mets in metrics.items():
            base = df[(df["group"] == args.group) & (df["matched_years"] > 0)].copy()
            if kind == "pitcher" and rating == "stamina":
                base = base[base["pos"] == "先"]
            scr = screen_metrics(base, mets, rating, league_raw, None)
            scr.to_csv(RES / f"screen_{args.group}_{kind}_{rating}.csv", index=False)
            top = scr[scr["lag"] == 1].sort_values("r", key=abs, ascending=False)
            metric = top.iloc[0]["metric"] if len(top) else next(iter(mets))
            fn, den = mets[metric]
            lg = league_means(league_raw, fn, den, None, range(2019, 2027))
            cv0, shrink, pooled = tune(base, fn, den, rating, lg)
            summary[f"{kind}.{rating}"] = {"metric": metric, "shrink": shrink, "pooled": pooled}
            for half in ("S1", "S2", "all"):
                sub = base if half == "all" else base[base["half"] == half]
                tab = window_table(sub, fn, den, rating, lg, shrink, pooled, reps)
                tab.to_csv(RES / f"windows_{args.group}_{kind}_{rating}_{half}.csv", index=False)
                if len(tab):
                    b = tab.sort_values("cv_rmse").iloc[0]
                    summary[f"{kind}.{rating}"][half] = {"best_window": b["window"], "weights": b["weights"],
                                                         "cv_rmse": round(float(b["cv_rmse"]), 3), "n": int(b["n_cards"])}
                    print(kind, rating, half, b["window"], b["weights"], round(float(b["cv_rmse"]), 3), flush=True)
    out = RES / f"summary_{args.group}.json"
    merged = json.loads(out.read_text()) if out.exists() else {}
    merged.update(summary)
    out.write_text(json.dumps(merged, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
