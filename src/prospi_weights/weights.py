"""Window-weight estimation for card ratings.

Model.  For a card whose series belongs to calendar year Y, let r_k be a
(league-adjusted, optionally shrunken) rate stat of season Y-k, n_k the
playing-time of that season and w_k >= 0 the weight of lag k (sum w = 1).
The card's "performance index" is

    x = sum_k w_k * m_k * r_k / sum_k w_k * m_k

with m_k = 1 ("per-year") or m_k = n_k ("pooled counts"), over seasons that have
n_k > 0. The rating is modelled as y = a + b * x.  We search the simplex of
weights (restricted to lags in `lags`) to minimise squared error, compare
windows by player-grouped cross-validation, and bootstrap players for CIs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class Fit:
    weights: np.ndarray
    a: float
    b: float
    rmse: float
    r2: float
    n: int


def index_from(stats: np.ndarray, counts: np.ndarray, w: np.ndarray, pooled: bool) -> np.ndarray:
    """stats, counts: (n_cards, n_lags). Returns the weighted index per card (nan if no data)."""
    avail = counts > 0
    m = counts if pooled else avail.astype(float)
    ww = w[None, :] * m * avail
    den = ww.sum(axis=1)
    num = (ww * np.where(avail, stats, 0.0)).sum(axis=1)
    out = np.full(len(stats), np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def _sse(w_raw: np.ndarray, stats, counts, y, pooled: bool) -> float:
    w = np.exp(w_raw - w_raw.max())
    w = w / w.sum()
    x = index_from(stats, counts, w, pooled)
    ok = ~np.isnan(x)
    if ok.sum() < 5 or np.std(x[ok]) < 1e-12:
        return 1e18
    A = np.vstack([np.ones(ok.sum()), x[ok]]).T
    coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    res = y[ok] - A @ coef
    return float(res @ res)


def fit_weights(stats, counts, y, pooled: bool, starts: int = 6, seed: int = 0) -> Fit:
    n_lags = stats.shape[1]
    rng = np.random.default_rng(seed)
    best = None
    inits = [np.zeros(n_lags)] + [rng.normal(0, 1.5, n_lags) for _ in range(starts - 1)]
    for w0 in inits:
        res = minimize(_sse, w0, args=(stats, counts, y, pooled), method="Nelder-Mead",
                       options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-6})
        if best is None or res.fun < best.fun:
            best = res
    w = np.exp(best.x - best.x.max())
    w /= w.sum()
    x = index_from(stats, counts, w, pooled)
    ok = ~np.isnan(x)
    A = np.vstack([np.ones(ok.sum()), x[ok]]).T
    coef, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
    res_ = y[ok] - A @ coef
    ss_tot = float(((y[ok] - y[ok].mean()) ** 2).sum())
    return Fit(w, float(coef[0]), float(coef[1]), float(np.sqrt((res_ ** 2).mean())),
               1 - float(res_ @ res_) / ss_tot, int(ok.sum()))


def predict(fit: Fit, stats, counts, pooled: bool) -> np.ndarray:
    x = index_from(stats, counts, fit.weights, pooled)
    return fit.a + fit.b * x


def grouped_cv(stats, counts, y, groups, pooled: bool, folds: int = 5, seed: int = 0) -> float:
    """Player-grouped k-fold CV RMSE (cards of one player never straddle train and test)."""
    ids = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    fold_of = {g: i % folds for i, g in enumerate(ids)}
    f = np.array([fold_of[g] for g in groups])
    err = []
    for k in range(folds):
        tr, te = f != k, f == k
        fit = fit_weights(stats[tr], counts[tr], y[tr], pooled, starts=3, seed=seed + k)
        p = predict(fit, stats[te], counts[te], pooled)
        ok = ~np.isnan(p)
        err.append((y[te][ok] - p[ok]) ** 2)
    return float(np.sqrt(np.concatenate(err).mean()))


def bootstrap(stats, counts, y, groups, pooled: bool, reps: int = 200, seed: int = 0):
    ids = np.unique(groups)
    rng = np.random.default_rng(seed)
    index = {g: np.where(groups == g)[0] for g in ids}
    ws = []
    for _ in range(reps):
        pick = rng.choice(ids, size=len(ids), replace=True)
        rows = np.concatenate([index[g] for g in pick])
        fit = fit_weights(stats[rows], counts[rows], y[rows], pooled, starts=2, seed=int(rng.integers(1e9)))
        ws.append(fit.weights)
    ws = np.array(ws)
    return np.percentile(ws, 2.5, axis=0), np.percentile(ws, 97.5, axis=0), ws.mean(axis=0)
