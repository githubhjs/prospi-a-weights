"""OB / TS cards (retired players): which season, or window of seasons, do they reflect?

There is no "release year" to align on, so every card picks its own best end-season s
from the player's NPB career. For a window model with N seasons (s, s-1, ..., s-N+1,
fixed weights) a card's three ratings are predicted by per-rating affine maps; s is
chosen to minimise the joint standardised squared error, and the maps are re-fitted on
those choices (a few EM rounds). A card can always find some season that fits by chance,
and single-season features are noisier (more room to fit by chance), so each model is
also run on label-shuffled data; the real-vs-shuffled gap is the evidence.

Usage: python -m prospi_weights.analyze_career [--group OB|TS]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .build_dataset import BAT_COLS, PIT_COLS, ip_to_float, norm, surname_key

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

SCHEMES = {
    "N=1": [1.0],
    "N=2": [0.6, 0.4],
    "N=3": [0.5, 0.3, 0.2],
    "N=4": [0.4, 0.3, 0.2, 0.1],
}
# (rating column, label, numerator, denominator, shrink)
BAT = [("y_a", "meet", lambda d: d["H"], "AB", 400.0),
       ("y_b", "power", lambda d: d["TB"] - d["H"], "AB", 60.0),
       ("y_c", "speed", lambda d: d["SB"] + d["3B"], "PA", 60.0)]
PIT = [("y_a", "stuff", lambda d: d["SO"], "BF", 150.0),
       ("y_b", "control", lambda d: -d["BB"], "BF", 60.0),
       ("y_c", "stamina", lambda d: d["IP"], "G", 150.0)]


def load_career(kind: str) -> pd.DataFrame:
    path = RAW / ("npb_career_bat.csv" if kind == "batter" else "npb_career_pit.csv")
    df = pd.read_csv(path, dtype=str)
    cols = BAT_COLS if kind == "batter" else PIT_COLS
    out = pd.DataFrame({"player_id": df["player_id"], "year": df["year"].astype(int)})
    for jp, en in cols.items():
        if jp in df.columns:
            out[en] = df[jp]
    if kind == "pitcher" and "IP" in out:
        out["IP"] = out["IP"].map(ip_to_float)
    for c in out.columns:
        if c not in ("player_id",):
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.fillna(0.0)
    return out.groupby(["player_id", "year"], as_index=False).sum(numeric_only=True)


def league_prior(kind: str, spec) -> list[float]:
    from .analyze import load_league

    lg = load_league(kind)
    return [float(num(lg).sum() / max(lg[den].sum(), 1)) for _, _, num, den, _ in spec]


def season_features(career: pd.DataFrame, spec, mu):
    """dict player_id -> (years array, rates [n_years, 3], counts [n_years, 3]) shrunk toward mu."""
    out = {}
    for pid, g in career.groupby("player_id"):
        g = g.sort_values("year")
        rates = np.zeros((len(g), len(spec)))
        counts = np.zeros((len(g), len(spec)))
        for j, (_, _, num, den, m) in enumerate(spec):
            n = g[den].to_numpy(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(n > 0, num(g).to_numpy(float) / n, mu[j])
            rates[:, j] = (n * r + m * mu[j]) / (n + m)
            counts[:, j] = n
        out[pid] = (g["year"].to_numpy(), rates, counts)
    return out


def window_x(feat, weights, min_count):
    """Candidate end-seasons and their window index [n_candidates, 3]."""
    years, rates, counts = feat
    w = np.array(weights)
    xs, ends = [], []
    for i in range(len(years)):
        if counts[i].max() < min_count:
            continue
        num = np.zeros(rates.shape[1])
        den = np.zeros(rates.shape[1])
        for k, wk in enumerate(w):
            target = years[i] - k
            hit = np.where(years == target)[0]
            if len(hit):
                num += wk * rates[hit[0]]
                den += wk
        xs.append(num / np.maximum(den, 1e-9))
        ends.append(int(years[i]))
    return np.array(xs), ends


def em_fit(cards, feats, weights, spec, sigma, min_count, rounds=5, y_override=None):
    cand = {}
    for idx, c in enumerate(cards):
        feat = feats.get(c["player_id"])
        if feat is None:
            continue
        xs, ends = window_x(feat, weights, min_count)
        if len(xs):
            cand[idx] = (xs, ends)
    ids = list(cand)
    Y = np.array([[cards[i]["y"][j] for j in range(len(spec))] for i in ids], float)
    if y_override is not None:
        Y = Y[y_override[: len(ids)]]
    # initial maps: OLS of y on x using each card's last candidate season
    X0 = np.array([cand[i][0][-1] for i in ids])
    maps = [np.polyfit(X0[:, j], Y[:, j], 1) for j in range(len(spec))]
    pick = [0] * len(ids)
    for _ in range(rounds):
        sel = []
        for a, i in enumerate(ids):
            xs = cand[i][0]
            loss = sum(((Y[a, j] - (maps[j][1] + maps[j][0] * xs[:, j])) / sigma[j]) ** 2 for j in range(len(spec)))
            pick[a] = int(np.argmin(loss))
            sel.append(xs[pick[a]])
        sel = np.array(sel)
        maps = [np.polyfit(sel[:, j], Y[:, j], 1) for j in range(len(spec))]
    res = np.array([[Y[a, j] - (maps[j][1] + maps[j][0] * sel[a, j]) for j in range(len(spec))] for a in range(len(ids))])
    joint = float(np.mean(np.sum((res / np.array(sigma)) ** 2, axis=1)))
    return {"n": len(ids), "rmse": np.sqrt((res ** 2).mean(axis=0)).round(3).tolist(), "joint_loss": joint,
            "slopes": [round(float(m[0]), 1) for m in maps]}, ids, pick, cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="OB")
    ap.add_argument("--shuffles", type=int, default=15)
    args = ap.parse_args()
    matches = pd.read_csv(RAW / "npb_career_matches.csv")
    result = {}
    for kind, spec in (("batter", BAT), ("pitcher", PIT)):
        cards_df = pd.read_csv(PROC / f"{kind}s.csv")
        cards_df = cards_df[cards_df["group"] == args.group]
        m = matches[(matches["status"] == "matched") & (matches["kind"] == kind)]
        name_to_id = {norm(r["name"]): str(r["candidate_ids"]).split(";")[0].strip() for _, r in m.iterrows()
                      if "name" in m.columns}
        career = load_career(kind)
        career["player_id"] = career["player_id"].astype(str)
        mu = league_prior(kind, spec)
        feats = season_features(career, spec, mu)
        cards = []
        for _, r in cards_df.iterrows():
            pid = name_to_id.get(norm(r["name"]))
            if pid:
                cards.append({"player_id": pid, "y": [r["y_a"], r["y_b"], r["y_c"]], "name": r["name"]})
        if kind == "pitcher":
            cards = [c for c in cards]
        # sigma: spread of ratings is the natural scale
        sigma = [max(np.std([c["y"][j] for c in cards]), 1.0) for j in range(3)] if cards else [1, 1, 1]
        min_count = 80
        table = {}
        for name, w in SCHEMES.items():
            real, ids, pick, cand = em_fit(cards, feats, w, spec, sigma, min_count)
            rng = np.random.default_rng(0)
            shuf = []
            for _ in range(args.shuffles):
                perm = rng.permutation(real["n"])
                s, *_ = em_fit(cards, feats, w, spec, sigma, min_count, y_override=perm)
                shuf.append(s["joint_loss"])
            real["shuffled_joint_loss"] = round(float(np.mean(shuf)), 4)
            real["gap"] = round(real["shuffled_joint_loss"] - real["joint_loss"], 4)
            real["joint_loss"] = round(real["joint_loss"], 4)
            table[name] = real
            print(args.group, kind, name, real, flush=True)
        result[kind] = {"cards_matched": len(cards), "cards_total": int(len(cards_df)), "models": table}
    (RES / f"career_{args.group}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
