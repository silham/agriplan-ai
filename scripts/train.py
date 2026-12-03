"""Train, tune, evaluate and save the harvest-time price model.

Pipeline (see README / report):
  1. build leak-safe features and the horizon-stacked frame from data/processed/prices.parquet
  2. purged chronological split: train | validation | untouched holdout (scored once)
  3. baselines: persistence, seasonal-naive, Ridge, RandomForest
  4. weather ablation on VALIDATION only (decides whether weather is used)
  5. Optuna tuning of CatBoost (multi-quantile) on train -> validation
  6. conformal (CQR) interval calibration on validation
  7. refit on train+val -> single holdout evaluation; block-bootstrap skill CIs; shuffled-target leakage check
  8. refit on all labelled data -> models/catboost_q.cbm + models/model_card.json (deployed artifact)

Usage: python scripts/train.py [--trials 20] [--quick]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agriplan import features as F  # noqa: E402
from agriplan import models as M  # noqa: E402
from agriplan.weather import WX_COLS  # noqa: E402

REPORTS = ROOT / "reports"
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:7.0f}s] {msg}", flush=True)


def eval_rows(df, yhat, base):
    return M.metrics(df.y.values, yhat, df.price_t.values, y_base=base)


def table_by(df, yhat, base, by):
    rows = []
    for k, g in df.assign(_yh=yhat, _b=base).groupby(by, observed=True):
        m = M.metrics(g.y.values, g._yh.values, g.price_t.values, y_base=g._b.values)
        m[by if isinstance(by, str) else "group"] = k
        rows.append(m)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--quick", action="store_true", help="smoke-test settings (tiny search, fewer rows)")
    ap.add_argument("--step", type=int, default=4, help="origin sub-sampling step in days")
    ap.add_argument("--train-end", default=None)
    ap.add_argument("--val-end", default=None)
    a = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)

    prices = pd.read_parquet(ROOT / "data/processed/prices.parquet")
    wx = pd.read_parquet(ROOT / "data/processed/weather_features.parquet")
    log(f"prices {len(prices):,} rows, {prices.key.nunique()} series, {prices.date.min().date()} -> {prices.date.max().date()}")

    pn = F.build_panel(prices, wx)
    frame = F.stack_horizons(pn, F.HORIZONS, origin_step=a.step)
    log(f"stacked frame {len(frame):,} rows x {frame.shape[1]} cols")
    s = M.Splits(**{k: pd.Timestamp(v) for k, v in (("train_end", a.train_end), ("val_end", a.val_end)) if v})
    tr, va, ho = M.split(frame, s)
    log(f"train {len(tr):,} | val {len(va):,} | holdout {len(ho):,}  (holdout origins from {s.val_end.date()})")
    assert len(tr) > 1000 and len(va) > 200 and len(ho) > 200, "not enough data in a split"

    cols_nw = F.feature_columns(use_weather=False)
    cols_w = F.feature_columns(use_weather=True)
    iters_cap = 120 if a.quick else 700

    # ------------------------------------------------------------ baselines
    # Ridge alpha is chosen on validation using a train-only fit; for the HOLDOUT every learned model (Ridge, RF, CatBoost)
    # is refit on the SAME rows (train+val) so the comparison is like-for-like.
    rng = np.random.default_rng(0)
    trva = pd.concat([tr, va], ignore_index=True)
    tr_small = tr.sample(min(len(tr), 40_000 if a.quick else 250_000), random_state=0)
    log("tuning Ridge alpha on validation")
    ridge_val = M.fit_ridge(tr_small, cols_nw, va=va.sample(min(len(va), 60_000), random_state=0))

    # ------------------------------------------------------------ weather ablation (validation only)
    def quick_fit(cols):
        res = []
        for seed in (0, 1):
            p = dict(iterations=150 if a.quick else 300, learning_rate=0.1, depth=6)
            mod = M.fit_catboost(tr_small, cols, p, va=None, seed=seed)
            q = M.predict_catboost(mod, va, cols)
            va_long = (va.h >= 60).values
            res.append(M.metrics(va.y[va_long], q[va_long, 1], va.price_t[va_long], y_base=va.seas_ret.fillna(0)[va_long]))
        return {k: float(np.mean([r[k] for r in res])) for k in res[0]}

    log("weather ablation on validation (h>=60, mean of 2 seeds)")
    ab = {"no_weather": quick_fit(cols_nw), "with_weather": quick_fit(cols_w)}
    pd.DataFrame(ab).T.to_csv(REPORTS / "ablation_weather_validation.csv")
    # weather is used only if it improves validation MAE by >= 2% (otherwise it is within seed noise)
    use_weather = ab["with_weather"]["MAE"] < ab["no_weather"]["MAE"] * 0.98
    cols = cols_w if use_weather else cols_nw
    log(f"weather ablation: no_weather MAE {ab['no_weather']['MAE']:.2f} vs with {ab['with_weather']['MAE']:.2f} -> use_weather={use_weather}")

    # ------------------------------------------------------------ Optuna on train -> val
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tr_opt = tr.sample(min(len(tr), 40_000 if a.quick else 300_000), random_state=1)
    va_opt = va.sample(min(len(va), 20_000 if a.quick else 100_000), random_state=1)

    def objective(trial):
        p = dict(iterations=iters_cap, depth=trial.suggest_int("depth", 4, 10),
                 learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                 l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 10))
        mod = M.fit_catboost(tr_opt, cols, p, va=va_opt)
        q = M.predict_catboost(mod, va_opt, cols)
        trial.set_user_attr("best_iter", int(mod.get_best_iteration() or iters_cap))
        return float(np.abs(va_opt.price_t * np.exp(va_opt.y) - va_opt.price_t * np.exp(q[:, 1])).mean())

    n_trials = 3 if a.quick else a.trials
    log(f"Optuna: {n_trials} trials (TPE, seed 0)")
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    best_iter = max(100, int(study.best_trial.user_attrs["best_iter"]))
    study.trials_dataframe().to_csv(REPORTS / "optuna_trials.csv", index=False)
    log(f"best params {best} best_iter={best_iter} val MAE={study.best_value:.2f}")
    params = {**best, "iterations": best_iter}

    # ------------------------------------------------------------ model A: train only -> validation -> CQR offset
    log("fitting model A (train only, tuned) for calibration")
    mod_a = M.fit_catboost(tr, cols, params)
    qa = M.predict_catboost(mod_a, va, cols)
    offsets = M.bucket_offsets(va, qa)
    off_va = M.offsets_for(va.h.values, offsets)
    cov_raw = M.interval_report(va, qa, 0.0)
    cov_cal = M.interval_report(va, qa, off_va)
    log(f"validation coverage raw {cov_raw.loc['ALL','coverage']:.1%} -> calibrated {cov_cal.loc['ALL','coverage']:.1%}; offsets {({k: round(v, 3) for k, v in offsets.items()})}")
    pd.concat({"raw": cov_raw, "calibrated": cov_cal}).to_csv(REPORTS / "interval_validation.csv")

    # ------------------------------------------------------------ model B: train+val -> single holdout evaluation
    log(f"fitting model B on train+val ({len(trva):,} rows) -> holdout")
    mod_b = M.fit_catboost(trva, cols, params)
    qb = M.predict_catboost(mod_b, ho, cols)
    log("refitting Ridge and RandomForest on the same train+val rows")
    ridge = M.fit_ridge(trva, cols_nw, alphas=(ridge_val["alpha"],))
    rf = M.fit_random_forest(trva, cols_nw, n_estimators=30 if a.quick else 80)
    base_ho = M.baseline_preds(ho)
    base_ho["Ridge"] = M.predict_ridge(ridge, ho)
    base_ho["RandomForest"] = M.predict_rf(rf, ho)
    seas = base_ho["Seasonal-naive"]

    rows = []
    for name, yh in {**base_ho, "CatBoost (P50)": qb[:, 1]}.items():
        m = eval_rows(ho, yh, seas)
        m["model"] = name
        rows.append(m)
    headline = pd.DataFrame(rows).set_index("model")
    headline.to_csv(REPORTS / "metrics_holdout_overall.csv")
    log("HOLDOUT overall:\n" + headline[["MAE", "RMSE", "sMAPE", "skill_vs_persistence", "skill_vs_seasonal_naive", "dir_acc", "n"]].round(3).to_string())

    hb = M.h_bucket(ho.h).values
    ho2 = ho.assign(bucket=hb)
    by_b = []
    for name, yh in {**base_ho, "CatBoost (P50)": qb[:, 1]}.items():
        t = table_by(ho2, yh, seas, "bucket")
        t["model"] = name
        by_b.append(t)
    pd.concat(by_b).to_csv(REPORTS / "metrics_holdout_by_horizon.csv", index=False)
    table_by(ho2, qb[:, 1], seas, "item").to_csv(REPORTS / "metrics_holdout_by_crop.csv", index=False)
    table_by(ho2, qb[:, 1], seas, "market").to_csv(REPORTS / "metrics_holdout_by_market.csv", index=False)

    hp = ho[["date", "key", "item", "market", "h", "price_t", "y", "target_date"]].copy()
    off_ho = M.offsets_for(ho.h.values, offsets)
    hp["q10"], hp["q50"], hp["q90"] = qb[:, 0] - off_ho, qb[:, 1], qb[:, 2] + off_ho
    hp["seas_ret"] = ho.seas_ret.values
    hp.to_parquet(REPORTS / "holdout_predictions.parquet", index=False)
    cov_ho_raw, cov_ho_cal = M.interval_report(ho, qb, 0.0), M.interval_report(ho, qb, off_ho)
    pd.concat({"raw": cov_ho_raw, "calibrated": cov_ho_cal}).to_csv(REPORTS / "interval_holdout.csv")
    log(f"HOLDOUT P10-P90 coverage raw {cov_ho_raw.loc['ALL','coverage']:.1%}, calibrated {cov_ho_cal.loc['ALL','coverage']:.1%}")
    ql = {f"pinball_{q}": M.pinball(ho.y.values, qb[:, i], q) for i, q in enumerate(M.QUANTILES)}

    # block bootstrap (by origin date) of skill vs persistence and vs seasonal-naive
    ud = ho.date.unique()
    groups = {d: g for d, g in ho.assign(_p=qb[:, 1], _s=seas).groupby("date")}
    boot = []
    for _ in range(100 if a.quick else 300):
        pick = rng.choice(ud, size=len(ud), replace=True)
        g = pd.concat([groups[p] for p in pick])
        m = M.metrics(g.y.values, g._p.values, g.price_t.values, y_base=g._s.values)
        boot.append((m["skill_vs_persistence"], m["skill_vs_seasonal_naive"]))
    boot = np.array(boot)
    ci = {"skill_vs_persistence_ci95": np.percentile(boot[:, 0], [2.5, 97.5]).round(4).tolist(),
          "skill_vs_seasonal_naive_ci95": np.percentile(boot[:, 1], [2.5, 97.5]).round(4).tolist()}
    log(f"bootstrap CIs: {ci}")

    # shuffled-target sanity check of the pipeline plumbing only (NOT evidence against feature leakage: that is covered by
    # tests/test_features_leakage.py, which perturbs future prices and asserts features at earlier dates do not change)
    tr_sh = tr_small.copy()
    tr_sh["y"] = tr_sh.groupby(["key", "h"]).y.transform(lambda x: rng.permutation(x.values))
    rsh = M.fit_ridge(tr_sh, cols_nw)
    sh = M.metrics(ho.y.values, M.predict_ridge(rsh, ho), ho.price_t.values)["skill_vs_persistence"]
    log(f"shuffled-target Ridge skill vs persistence on holdout: {sh:+.2%} (plumbing sanity check; labels are shuffled within series x horizon, so per-group mean drift can leave a small positive value)")

    # ------------------------------------------------------------ deployed model C: all labelled data
    allv = pd.concat([tr, va, ho], ignore_index=True)
    log(f"fitting deployed model C on all labelled data ({len(allv):,} rows)")
    mod_c = M.fit_catboost(allv, cols, params)
    mod_c.save_model(str(ROOT / "models/catboost_q.cbm"))
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        sha = "unknown"
    card = {
        "model": "CatBoost MultiQuantile (P10/P50/P90 of log return), horizon as a feature",
        "features": cols, "categorical": F.CAT_FEATS, "use_weather": bool(use_weather),
        "horizons_trained": F.HORIZONS, "horizon_min_days": min(F.HORIZONS), "horizon_max_days": max(F.HORIZONS),
        "params": params, "cqr_offsets_log": offsets, "val_rows_per_bucket": va.assign(b=M.h_bucket(va.h).astype(str)).b.value_counts().to_dict(), "interval_nominal": "P10-P90 (nominal 80%)",
        "holdout_start": str(s.val_end.date()), "train_end": str(s.train_end.date()),
        "data_last_date": str(prices.date.max().date()), "n_train_rows_final": int(len(allv)),
        "holdout_overall": headline.round(5).reset_index().to_dict(orient="records"),
        "holdout_interval_calibrated_coverage": cov_ho_cal.round(4).reset_index().to_dict(orient="records"),
        "holdout_pinball": ql, "bootstrap": ci, "shuffle_test_ridge_skill": sh,
        "weather_ablation_val": {k: {m: float(v) for m, v in d.items()} for k, d in ab.items()},
        "git_commit": sha, "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "note": "Metrics are from model B (train+val) scored once on the holdout; the deployed model C is refit on all data with the same hyper-parameters.",
    }
    (ROOT / "models/model_card.json").write_text(json.dumps(card, indent=2, default=str))
    imp = pd.Series(mod_c.get_feature_importance(), index=cols).sort_values(ascending=False)
    imp.to_csv(REPORTS / "feature_importance.csv", header=["importance"])
    log("done. artifacts: models/catboost_q.cbm, models/model_card.json, reports/*.csv")


if __name__ == "__main__":
    main()
