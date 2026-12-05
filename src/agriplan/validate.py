"""Checks run by CI and by the retraining job before anything is committed.

Usage: python -m agriplan.validate        (exits with status 1 if any check fails)
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PRICE_COLUMNS = ["date", "item", "market", "price_min", "price_max", "price_avg", "key"]
CARD_FIELDS = ["features", "params", "cqr_offsets_log", "horizon_min_days", "horizon_max_days", "use_weather",
               "holdout_interval_calibrated_coverage", "data_last_date", "trained_at"]


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str = ""

    def __str__(self):
        return f"[{'PASS' if self.ok else 'FAIL'}] {self.name}" + (f": {self.detail}" if self.detail else "")


def failed(checks: list[Check]) -> list[Check]:
    return [c for c in checks if not c.ok]


def check_prices(df: pd.DataFrame, previous: pd.DataFrame | None = None, today: pd.Timestamp | None = None) -> list[Check]:
    missing = [c for c in PRICE_COLUMNS if c not in df.columns]
    if missing or df.empty:
        return [Check("price table has data and all columns", False, f"rows={len(df)}, missing={missing}")]
    out = [Check("price table has data and all columns", True, f"{len(df):,} rows")]

    nulls = int(df[PRICE_COLUMNS].isna().sum().sum())
    out.append(Check("no missing values", nulls == 0, f"{nulls} null cells"))

    bad = (~((df.price_min > 5) & (df.price_max < 5000) & (df.price_min <= df.price_avg)
             & (df.price_avg <= df.price_max))).sum()
    out.append(Check("prices within bounds and min <= mid <= max", bad == 0, f"{int(bad)} rows out of bounds"))

    dup = int(df.duplicated(["date", "key"]).sum())
    out.append(Check("one row per date and series", dup == 0, f"{dup} duplicates"))

    today = today or pd.Timestamp.today().normalize()
    last = df.date.max()
    out.append(Check("no dates in the future", last <= today + pd.Timedelta(days=1), f"last date {last.date()}"))

    if previous is not None:
        out.append(Check("row count did not shrink", len(df) >= 0.995 * len(previous), f"{len(previous):,} -> {len(df):,}"))
        out.append(Check("data did not move backwards", last >= previous.date.max(),
                         f"{previous.date.max().date()} -> {last.date()}"))
    return out


def check_model(root: Path) -> list[Check]:
    """The saved model loads and gives finite, ordered price quantiles for the latest data."""
    from . import features as F
    from . import models as M

    root = Path(root)
    try:
        card = json.loads((root / "models/model_card.json").read_text())
    except (OSError, ValueError) as e:
        return [Check("model card readable", False, str(e))]
    missing = [k for k in CARD_FIELDS if k not in card]
    if missing:
        return [Check("model card has required fields", False, f"missing {missing}")]
    out = [Check("model card has required fields", True)]

    try:
        from catboost import CatBoostRegressor

        model = CatBoostRegressor()
        model.load_model(str(root / "models/catboost_q.cbm"))
        prices = pd.read_parquet(root / "data/processed/prices.parquet")
        wx = pd.read_parquet(root / "data/processed/weather_features.parquet") if card["use_weather"] else None
        latest = F.build_panel(prices, wx).panel.sort_values("date").groupby("key").tail(1)
        rows = []
        for h in (card["horizon_min_days"], 90, card["horizon_max_days"]):
            r = latest.copy()
            r["h"] = h
            target = r.date + pd.Timedelta(days=h)
            for k in (1, 2):
                r[f"tgt_sin{k}"] = np.sin(2 * np.pi * k * target.dt.day_of_year / 365.25)
                r[f"tgt_cos{k}"] = np.cos(2 * np.pi * k * target.dt.day_of_year / 365.25)
            r["seas_ret"] = np.nan
            rows.append(r)
        frame = pd.concat(rows, ignore_index=True)
        q = M.predict_catboost(model, frame, card["features"])
        off = M.offsets_for(frame.h.values, card["cqr_offsets_log"])
        lo, mid, hi = q[:, 0] - off, q[:, 1], q[:, 2] + off
    except Exception as e:  # any failure here means the committed artefacts cannot serve the app
        return out + [Check("model loads and predicts", False, f"{type(e).__name__}: {e}")]

    finite = bool(np.isfinite([lo, mid, hi]).all())
    out.append(Check("model loads and predicts", finite, f"{len(frame)} predictions"))
    crossed = int(((lo > mid) | (mid > hi)).sum())
    out.append(Check("quantiles are ordered (P10 <= P50 <= P90)", crossed == 0, f"{crossed} crossed"))
    wild = int((np.abs(mid) > np.log(5)).sum())
    out.append(Check("median forecasts are plausible (within 5x of latest price)", wild == 0, f"{wild} outside"))
    return out


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    checks = check_prices(pd.read_parquet(root / "data/processed/prices.parquet")) + check_model(root)
    for c in checks:
        print(c)
    n = len(failed(checks))
    print(f"{len(checks) - n}/{len(checks)} checks passed")
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main())
