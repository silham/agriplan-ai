"""Retrain on the latest data with the already-tuned settings, gate the result and register it.

Steps:
  1. validate the price table; stop if there is nothing new since the production model was trained
  2. evaluation twin: score harvests of the last 120 days using a model that saw nothing from after any scored
     forecast was made (see `evaluation_split`)
  3. gate on that score; if it fails, register the attempt as `rejected` and exit 3 (the model is not replaced)
  4. refit on all labelled cases, check the model serves every recommendable crop, then replace the production files

Hyper-parameters and interval offsets come from the production model card. Re-tuning them is a separate, manual job
(`scripts/train.py`).

Usage: python scripts/retrain.py [--force] [--dry-run]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agriplan import features as F  # noqa: E402
from agriplan import models as M  # noqa: E402
from agriplan import recommend as R  # noqa: E402
from agriplan import registry as G  # noqa: E402
from agriplan import validate as V  # noqa: E402
from agriplan.forecast import PriceForecastService  # noqa: E402

ORIGIN_STEP = 4   # same origin sub-sampling as the original training run
REJECTED = 3      # exit status: gate failed (distinct from 1 = could not run), so the workflow still publishes the data


def report(title: str, lines: list[str]) -> None:
    text = "\n".join([title, *lines])
    print(text, flush=True)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as f:
            f.write(f"### {title}\n" + "\n".join(f"- {line}" for line in lines) + "\n")


def by_horizon(rows: pd.DataFrame, q: np.ndarray, offsets: np.ndarray) -> dict:
    out = {}
    bucket = M.h_bucket(rows.h).astype(str).values
    for name in M.BUCKET_LABELS:
        m = bucket == name
        if m.any():
            g = rows[m]
            inside = (g.y >= q[m, 0] - offsets[m]) & (g.y <= q[m, 2] + offsets[m])
            out[name] = {"n": int(m.sum()),
                         "skill_vs_persistence": round(float(M.metrics(g.y.values, q[m, 1], g.price_t.values)["skill_vs_persistence"]), 4),
                         "p10_p90_coverage": round(float(inside.mean()), 4)}
    return out


def crops_without_forecast(prices: pd.DataFrame) -> list[str]:
    """Recommendable crops with no price series recent enough for the app to forecast."""
    last_seen = prices.groupby("item").date.max()
    fresh = set(last_seen[(prices.date.max() - last_seen).dt.days <= PriceForecastService.MAX_STALE_DAYS].index)
    profiles = pd.read_csv(ROOT / "configs/crop_profiles.csv")
    return [crop for crop in profiles["item"] if not fresh.intersection(R.series_for(crop))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="retrain even if the data has not changed")
    ap.add_argument("--dry-run", action="store_true", help="train and gate, but write nothing")
    a = ap.parse_args()

    prices = pd.read_parquet(ROOT / "data/processed/prices.parquet")
    bad = V.failed(V.check_prices(prices))
    if bad:
        report("Retraining stopped: bad data", [str(c) for c in bad])
        return 1

    card = json.loads((ROOT / "models/model_card.json").read_text())
    reg = G.load(ROOT)
    current, data_sha = G.production(reg), G.data_hash(prices)
    newest = reg["versions"][-1] if reg["versions"] else None   # includes rejected attempts: don't repeat them
    if newest and newest.get("data_sha256") == data_sha and not (a.force or a.dry_run):
        report("Retraining skipped", [f"no new data since {newest['version']} (last date {newest['data_last_date']})"])
        return 0

    cols, params, offsets = card["features"], card["params"], card["cqr_offsets_log"]
    wx = pd.read_parquet(ROOT / "data/processed/weather_features.parquet") if card["use_weather"] else None
    frame = F.stack_horizons(F.build_panel(prices, wx), F.HORIZONS, origin_step=ORIGIN_STEP)

    last = prices.date.max()
    train, recent, cut = G.evaluation_split(frame, last, F.HORIZONS)
    twin = M.fit_catboost(train, cols, params)
    q = M.predict_catboost(twin, recent, cols)
    scores = M.metrics(recent.y.values, q[:, 1], recent.price_t.values)
    off = M.offsets_for(recent.h.values, offsets)
    coverage = float(M.interval_report(recent, q, off).loc["ALL", "coverage"])
    evaluation = {
        "type": f"harvest dates {(last - pd.Timedelta(days=G.EVAL_DAYS)).date()} to {last.date()}; "
                f"twin trained on harvests before {cut.date()}",
        "n": int(scores["n"]), "mae_lkr_per_kg": round(float(scores["MAE"]), 2),
        "skill_vs_persistence": round(float(scores["skill_vs_persistence"]), 4),
        "p10_p90_coverage": round(coverage, 4),
        "by_horizon": by_horizon(recent, q, off),
    }
    checks = G.evaluation_gate(scores["skill_vs_persistence"], coverage, int(scores["n"]))
    missing = crops_without_forecast(prices)
    checks.append(V.Check("every recommendable crop has a recent series", not missing, ", ".join(missing)))

    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    version, now = G.next_version(reg), pd.Timestamp.now().isoformat(timespec="seconds")
    entry = {"version": version, "status": "rejected", "trained_at": now, "git_commit": commit,
             "data_last_date": str(last.date()), "data_sha256": data_sha, "n_train_rows": int(len(frame)),
             "evaluation": evaluation}

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        if not V.failed(checks):
            model = M.fit_catboost(frame, cols, params)
            (stage / "models").mkdir()
            (stage / "data/processed").mkdir(parents=True)
            model.save_model(str(stage / "models/catboost_q.cbm"))
            shutil.copy(ROOT / "data/processed/prices.parquet", stage / "data/processed/prices.parquet")
            if card["use_weather"]:
                shutil.copy(ROOT / "data/processed/weather_features.parquet", stage / "data/processed")
            new_card = {
                **card, "version": version, "git_commit": commit, "trained_at": now,
                "data_last_date": str(last.date()), "n_train_rows_final": int(len(frame)),
                "refresh_evaluation": evaluation,
                "note": "The holdout_* figures come from the original tuned training run (version v1, data to "
                        "2026-12-02). This model is a later refit with the same hyper-parameters; its own check is "
                        "refresh_evaluation.",
            }
            (stage / "models/model_card.json").write_text(json.dumps(new_card, indent=2))
            checks += V.check_model(stage)

        passed = not V.failed(checks)
        lines = [str(c) for c in checks] + [
            f"horizon {k}: skill {v['skill_vs_persistence']:+.1%}, coverage {v['p10_p90_coverage']:.1%} (n={v['n']:,})"
            for k, v in evaluation["by_horizon"].items()]
        if a.dry_run:
            report(f"Dry run of {version}: {'would be promoted' if passed else 'would be rejected'}", lines)
            return 0 if passed else REJECTED

        if passed:
            shutil.copy(stage / "models/catboost_q.cbm", ROOT / "models/catboost_q.cbm")
            shutil.copy(stage / "models/model_card.json", ROOT / "models/model_card.json")
            entry.update(status="production", model_sha256=G.file_hash(ROOT / "models/catboost_q.cbm"))
        else:
            entry["failed_checks"] = [str(c) for c in V.failed(checks)]
        G.save(ROOT, G.add(reg, entry))

    report(f"{version} {'promoted to production' if passed else 'REJECTED; the previous model stays'}", lines)
    return 0 if passed else REJECTED


if __name__ == "__main__":
    sys.exit(main())
