from __future__ import annotations

import numpy as np
import pandas as pd

QUANTILE_LEVELS = [0.05, 0.25, 0.50, 0.75, 0.95]


def point_metrics(y_true, y_pred, mape_floor: int = 5) -> dict:
    y = np.asarray(y_true, float); p = np.asarray(y_pred, float)
    err = y - p
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    m = np.abs(y) >= mape_floor
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MedAE": float(np.median(np.abs(err))),
        "MAPE": float(np.mean(np.abs(err[m] / y[m])) * 100) if m.any() else np.nan,
        "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "r": float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 and y.std() > 0 and p.std() > 0 else np.nan,
        "n": int(len(y)),
    }


def poisson_deviance(y_true, y_pred) -> float:
    y = np.asarray(y_true, float); p = np.clip(np.asarray(y_pred, float), 1e-9, None)
    term = np.where(y > 0, y * np.log(y / p), 0.0) - (y - p)
    return float(2.0 * np.mean(term))


def per_100k(y_counts, population):
    return np.asarray(y_counts, float) / np.asarray(population, float) * 1e5


def wis(y_true, Q, levels=QUANTILE_LEVELS) -> np.ndarray:
    y = np.asarray(y_true, float); Q = np.asarray(Q, float)
    levels = np.asarray(levels, float)
    middle = len(levels) // 2
    med = np.abs(y - Q[:, middle])
    total = 0.5 * med
    pairs = [(i, len(levels) - 1 - i, 2 * levels[i]) for i in range(middle)]
    for lo_i, hi_i, alpha in pairs:
        lo, hi = Q[:, lo_i], Q[:, hi_i]
        interval_score = (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)
        total += (alpha / 2.0) * interval_score
    return total / (len(pairs) + 0.5)


def pit_values(y_true, Q, levels=QUANTILE_LEVELS, seed=None):
    y = np.asarray(y_true, float)
    Q = np.sort(np.asarray(Q, float), axis=1)
    L = np.asarray(levels, float)
    rng = np.random.default_rng(SEED_PIT if seed is None else seed)
    out = np.empty(len(y))
    for i in range(len(y)):
        if y[i] < Q[i, 0]:
            out[i] = rng.uniform(0.0, L[0])
        elif y[i] > Q[i, -1]:
            out[i] = rng.uniform(L[-1], 1.0)
        else:
            tie = np.flatnonzero(np.isclose(Q[i], y[i]))
            if len(tie) > 1:
                out[i] = rng.uniform(L[tie[0]], L[tie[-1]])
            else:
                out[i] = np.interp(y[i], Q[i], L)
    return out


SEED_PIT = 42


def quantile_coverage(y_true, Q, levels=QUANTILE_LEVELS) -> dict:
    y = np.asarray(y_true, float)
    Q = np.asarray(Q, float)
    rows = []
    for j, a in enumerate(levels):
        emp = float(np.mean(y <= Q[:, j]))
        rows.append({"level": float(a), "empirical": emp, "deviation": emp - float(a)})
    return {"per_level": rows,
            "max_abs_deviation": float(max(abs(r["deviation"]) for r in rows)),
            "n": int(len(y))}


def diebold_mariano(loss_a, loss_b, horizon: int = 1):
    from scipy import stats
    if isinstance(loss_a, pd.Series) and isinstance(loss_b, pd.Series):
        common = loss_a.index.intersection(loss_b.index)
        if len(common) < len(loss_a) or len(common) < len(loss_b):
            loss_a, loss_b = loss_a.loc[common], loss_b.loc[common]
        else:
            loss_a, loss_b = loss_a.sort_index(), loss_b.sort_index()
        d = (loss_a - loss_b).to_numpy(float)
    else:
        a, b = np.asarray(loss_a, float), np.asarray(loss_b, float)
        if a.shape != b.shape:
            raise ValueError(
                f"diebold_mariano got unaligned losses ({a.shape} vs {b.shape}). Pass the "
                f"week_start-indexed Series from panel_mean_loss so they can be aligned on date.")
        d = a - b
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 8:
        return np.nan, np.nan
    if np.allclose(d, 0):
        return np.nan, np.nan
    dbar = d.mean()
    lag = max(horizon - 1, 0)
    gamma0 = np.mean((d - dbar) ** 2)
    var = gamma0
    for k in range(1, lag + 1):
        cov = np.mean((d[k:] - dbar) * (d[:-k] - dbar))
        var += 2.0 * (1.0 - k / (lag + 1)) * cov
    var = var / T
    if var <= 0:
        return np.nan, np.nan
    dm = dbar / np.sqrt(var)
    hln = np.sqrt((T + 1 - 2 * (lag + 1) + (lag + 1) * lag / T) / T)
    dm *= hln
    p = 2.0 * (1.0 - stats.t.cdf(abs(dm), df=T - 1))
    return float(dm), float(p)


def benjamini_hochberg(pvals):
    p = np.asarray(pvals, float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n == 0:
        return out
    q = p[ok]
    order = np.argsort(q)
    ranked = q[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(n)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out


def outbreak_threshold(train_y_by_province, q=None):
    from src import config
    q = config.OUTBREAK_PERCENTILE if q is None else q
    return train_y_by_province.groupby("province")["y"].quantile(q)


def outbreak_metrics(df_holdout, thresholds):
    rows = []
    for prov, g in df_holdout.groupby("province"):
        g = g.sort_values("week_start")
        thr = thresholds.get(prov, np.inf)
        obs = (g.y_true.to_numpy() > thr)
        alert = (g.y_pred.to_numpy() > thr)
        tp = int(np.sum(alert & obs)); fp = int(np.sum(alert & ~obs))
        fn = int(np.sum(~alert & obs)); tn = int(np.sum(~alert & ~obs))
        sens = tp / (tp + fn) if (tp + fn) else np.nan
        spec = tn / (tn + fp) if (tn + fp) else np.nan
        prec = tp / (tp + fp) if (tp + fp) else np.nan
        leads = []
        onsets = np.where(obs & ~np.r_[False, obs[:-1]])[0]
        for o in onsets:
            pre = np.where(alert[max(0, o - 8):o + 1])[0]
            if len(pre):
                leads.append(o - (max(0, o - 8) + pre[0]))
        rows.append({"province": prov, "sensitivity": sens, "specificity": spec,
                     "precision": prec, "median_lead_wk": float(np.median(leads)) if leads else np.nan,
                     "n_outbreak_weeks": int(obs.sum())})
    return pd.DataFrame(rows)


def select_rows(df: pd.DataFrame, **filters) -> pd.DataFrame:
    out = df
    for col, val in filters.items():
        if val is None or col not in out.columns:
            continue
        vals = [val] if isinstance(val, str) else list(val)
        out = out[out[col].isin(vals)]
    if "seed" in out.columns and "seed" not in filters:
        out = out[out["seed"].fillna(-1) == -1]
    return out


def acf_first_in_band(x, max_lag: int = 26) -> int:
    x = np.asarray(x, float) - np.mean(x)
    den = float(np.dot(x, x))
    if den <= 0:
        return 1
    band = 2.0 / np.sqrt(len(x))
    for k in range(1, min(max_lag, len(x) - 1) + 1):
        if abs(float(np.dot(x[:-k], x[k:])) / den) < band:
            return k
    return max_lag


def model_confidence_set(L, names, alpha=0.10, n_boot=2000, block=None, seed=0):
    L = np.asarray(L, float)
    T, M = L.shape
    if block is None:
        block = max(1, min(acf_first_in_band(np.median(L, axis=1)), T - 1))
    rng = np.random.RandomState(seed)
    n_blocks = int(np.ceil(T / block))
    boot_idx = []
    for _ in range(n_boot):
        starts = rng.randint(0, T - block + 1, size=n_blocks)
        boot_idx.append(np.concatenate([np.arange(s, s + block) for s in starts])[:T])

    alive = list(range(M))
    pval = {}
    run_max = 0.0
    while len(alive) > 1:
        Ls = L[:, alive]
        d = Ls - Ls.mean(1, keepdims=True)
        dbar = d.mean(0)
        boot = np.stack([d[idx].mean(0) for idx in boot_idx])
        sd = boot.std(0, ddof=0)
        sd[sd < 1e-12] = 1e-12
        t = dbar / sd
        T_max = t.max()
        boot_Tmax = ((boot - dbar) / sd).max(1)
        p = float((boot_Tmax >= T_max).mean())
        run_max = max(run_max, p)
        if p >= alpha:
            break
        worst = alive[int(np.argmax(t))]
        pval[names[worst]] = run_max
        alive.remove(worst)
    final_p = max(run_max, alpha)
    for i in alive:
        pval[names[i]] = final_p
    elim = [n for n in names if n not in [names[i] for i in alive]]
    elim = sorted(elim, key=lambda n: pval[n])
    return [names[i] for i in alive], pval, elim
