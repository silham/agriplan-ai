"""Models, metrics and chronological splitting for harvest-time price forecasting.

The model target is the log return y = log P(t+h) - log P(t); prices are reconstructed as P(t) * exp(y_hat).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import CAT_FEATS

QUANTILES = (0.1, 0.5, 0.9)


# ------------------------------------------------------------------------------------ metrics
def metrics(y_true, y_pred, price_t, y_base=None) -> dict:
    """Price-space errors (Rs/kg) plus skill vs persistence (and vs `y_base` if given)."""
    y_true, y_pred, price_t = map(np.asarray, (y_true, y_pred, price_t))
    p_true, p_pred = price_t * np.exp(y_true), price_t * np.exp(y_pred)
    mae = np.abs(p_true - p_pred).mean()
    mae_pers = np.abs(p_true - price_t).mean()
    out = {
        "MAE": mae,
        "RMSE": float(np.sqrt(((p_true - p_pred) ** 2).mean())),
        "sMAPE": float((200 * np.abs(p_true - p_pred) / (np.abs(p_true) + np.abs(p_pred))).mean()),
        "skill_vs_persistence": 1 - mae / mae_pers,
        "n": len(y_true),
    }
    mv = np.abs(y_true) > 0.01
    out["dir_acc"] = float((np.sign(y_true[mv]) == np.sign(y_pred[mv])).mean()) if mv.sum() else np.nan
    if y_base is not None:
        p_base = price_t * np.exp(np.asarray(y_base))
        out["skill_vs_seasonal_naive"] = 1 - mae / np.abs(p_true - p_base).mean()
    return out


def h_bucket(h) -> pd.Series:
    return pd.cut(pd.Series(h), [0, 45, 75, 105, 135, 200], labels=["14-45d", "60-75d", "90-105d", "120-135d", "150-180d"])


# ------------------------------------------------------------------------------------ splits
@dataclass(frozen=True)
class Splits:
    train_end: pd.Timestamp = pd.Timestamp("2025-01-01")    # train origins < this; targets must also be < this
    val_end: pd.Timestamp = pd.Timestamp("2025-12-01")      # val origins in [train_end, val_end); targets < val_end
    # holdout origins >= val_end, scored once


def split(frame: pd.DataFrame, s: Splits = Splits()):
    """Purged chronological split on (origin, target) dates: no training label window touches a later split."""
    tr = frame[(frame.date < s.train_end) & (frame.target_date < s.train_end)]
    va = frame[(frame.date >= s.train_end) & (frame.date < s.val_end) & (frame.target_date < s.val_end)]
    ho = frame[frame.date >= s.val_end]
    return tr, va, ho


# ------------------------------------------------------------------------------------ baselines
def baseline_preds(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Rule-based baselines in log-return space."""
    return {
        "Persistence": np.zeros(len(df)),
        "Seasonal-naive": df.seas_ret.fillna(0.0).values,
    }


def _linear_design(df: pd.DataFrame, cols: list[str], dummies_like: pd.DataFrame | None = None):
    num = df[[c for c in cols if c not in CAT_FEATS]].astype(float)
    d = pd.concat([num, pd.get_dummies(df[CAT_FEATS], dtype=float)], axis=1)
    d = d.replace([np.inf, -np.inf], np.nan)
    if dummies_like is not None:
        d = d.reindex(columns=dummies_like.columns, fill_value=0.0)
    return d


def fit_ridge(tr: pd.DataFrame, cols: list[str], alphas=(1, 10, 100, 1000, 1e4), va: pd.DataFrame | None = None):
    """Ridge on standardised features + one-hot item/market. If `va` is given, alpha is chosen on it (price-space MAE)."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Xtr = _linear_design(tr, cols)
    med = Xtr.median().fillna(0.0)
    Xtr = Xtr.fillna(med)
    best, best_a = None, alphas[0]
    if va is not None:
        Xva = _linear_design(va, cols, Xtr).fillna(med)
        scores = {}
        for a in alphas:
            m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(Xtr, tr.y)
            scores[a] = np.abs(va.price_t * np.exp(va.y) - va.price_t * np.exp(m.predict(Xva))).mean()
        best_a = min(scores, key=scores.get)
    best = make_pipeline(StandardScaler(), Ridge(alpha=best_a)).fit(Xtr, tr.y)
    return {"model": best, "cols": cols, "ref": Xtr.iloc[:0], "median": med, "alpha": best_a}


def predict_ridge(bundle, df):
    X = _linear_design(df, bundle["cols"], bundle["ref"]).fillna(bundle["median"])
    return bundle["model"].predict(X)


def fit_random_forest(tr: pd.DataFrame, cols: list[str], n_estimators=120, seed=0, max_samples=0.3):
    from sklearn.ensemble import RandomForestRegressor

    X = _linear_design(tr, cols)
    med = X.median().fillna(0.0)
    rf = RandomForestRegressor(n_estimators=n_estimators, max_depth=14, min_samples_leaf=60,
                               max_features=0.4, max_samples=max_samples, n_jobs=-1, random_state=seed)
    rf.fit(X.fillna(med), tr.y)
    return {"model": rf, "cols": cols, "ref": X.iloc[:0], "median": med}


def predict_rf(bundle, df):
    X = _linear_design(df, bundle["cols"], bundle["ref"]).fillna(bundle["median"])
    return bundle["model"].predict(X)


# ------------------------------------------------------------------------------------ CatBoost
DEFAULT_PARAMS = dict(iterations=800, depth=8, learning_rate=0.05, l2_leaf_reg=5.0)


def fit_catboost(tr: pd.DataFrame, cols: list[str], params: dict | None = None, va: pd.DataFrame | None = None,
                 seed: int = 0, verbose: bool = False):
    """Multi-quantile CatBoost (P10/P50/P90 of the log return). Categorical: item, market."""
    from catboost import CatBoostRegressor, Pool

    p = {**DEFAULT_PARAMS, **(params or {})}
    alpha = ",".join(str(q) for q in QUANTILES)
    model = CatBoostRegressor(loss_function=f"MultiQuantile:alpha={alpha}", random_seed=seed, verbose=verbose,
                              border_count=96, thread_count=-1, allow_writing_files=False, **p)
    cat = [c for c in CAT_FEATS if c in cols]
    ptr = Pool(tr[cols], tr.y, cat_features=cat)
    if va is not None:
        model.fit(ptr, eval_set=Pool(va[cols], va.y, cat_features=cat), early_stopping_rounds=80, use_best_model=True)
    else:
        model.fit(ptr)
    return model


def predict_catboost(model, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Returns (n, 3) sorted quantiles [q10, q50, q90] in log-return space (sorted to prevent crossing)."""
    from catboost import Pool

    cat = [c for c in CAT_FEATS if c in cols]
    q = model.predict(Pool(df[cols], cat_features=cat))
    return np.sort(np.asarray(q), axis=1)


def pinball(y, q, tau):
    d = np.asarray(y) - np.asarray(q)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def cqr_offset(y, q10, q90, coverage=0.8) -> float:
    """Conformalised quantile regression offset (Romano et al. 2019): add to q90, subtract from q10."""
    score = np.maximum(np.asarray(q10) - np.asarray(y), np.asarray(y) - np.asarray(q90))
    n = len(score)
    level = min(1.0, np.ceil((n + 1) * coverage) / n)
    return float(np.quantile(score, level))


def interval_report(df: pd.DataFrame, q: np.ndarray, offset: float = 0.0) -> pd.DataFrame:
    lo, hi = q[:, 0] - offset, q[:, 2] + offset
    inside = (df.y.values >= lo) & (df.y.values <= hi)
    price_lo, price_hi = df.price_t.values * np.exp(lo), df.price_t.values * np.exp(hi)
    out = pd.DataFrame({"bucket": h_bucket(df.h).values, "inside": inside, "width": price_hi - price_lo,
                        "item": df.item.values})
    g = out.groupby("bucket", observed=True).agg(coverage=("inside", "mean"), mean_width_lkr=("width", "mean"),
                                                 n=("inside", "size"))
    g.loc["ALL"] = [inside.mean(), (price_hi - price_lo).mean(), len(out)]
    return g


BUCKET_LABELS = ["14-45d", "60-75d", "90-105d", "120-135d", "150-180d"]


def bucket_of(h: int) -> str:
    return str(pd.cut([h], [0, 45, 75, 105, 135, 200], labels=BUCKET_LABELS)[0])


def bucket_offsets(df: pd.DataFrame, q: np.ndarray, min_n: int = 1500, coverage: float = 0.8) -> dict:
    """Per-horizon-bucket CQR offsets (log units). Buckets with fewer than `min_n` rows fall back to the pooled offset."""
    pooled = cqr_offset(df.y.values, q[:, 0], q[:, 2], coverage)
    b = h_bucket(df.h).astype(str).values
    out = {"ALL": pooled}
    for lab in BUCKET_LABELS:
        m = b == lab
        out[lab] = cqr_offset(df.y.values[m], q[m, 0], q[m, 2], coverage) if m.sum() >= min_n else pooled
    return out


def offsets_for(h, offsets: dict) -> np.ndarray:
    labs = h_bucket(np.asarray(h)).astype(str).values
    return np.array([offsets.get(l, offsets["ALL"]) for l in labs])
