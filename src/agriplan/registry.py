"""Model registry (models/registry.json) and the quality gate a retrained model must pass.

The registry is a plain JSON file kept in git: one entry per trained model, with exactly one marked `production`.
The model files themselves are versioned by git, so rolling back is `git revert` of the retraining commit.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from .validate import Check

REGISTRY = "models/registry.json"

# Gate thresholds. The model must clearly beat "the price stays as it is today", and its P10-P90 range (target 80%)
# must be neither far too narrow nor so wide that it says nothing.
MIN_SKILL_VS_PERSISTENCE = 0.05
COVERAGE_RANGE = (0.70, 0.92)
EVAL_DAYS = 120   # the gate scores harvest dates falling in the last 120 days of data


def data_hash(prices: pd.DataFrame) -> str:
    """Content hash of the price table (independent of how the parquet file happens to be encoded)."""
    ordered = prices.sort_values(["date", "key"]).reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(ordered, index=False).values.tobytes()).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(root: Path) -> dict:
    path = Path(root) / REGISTRY
    return json.loads(path.read_text()) if path.exists() else {"production": None, "versions": []}


def save(root: Path, reg: dict) -> None:
    (Path(root) / REGISTRY).write_text(json.dumps(reg, indent=2) + "\n")


def production(reg: dict) -> dict | None:
    return next((v for v in reg["versions"] if v["version"] == reg["production"]), None)


def next_version(reg: dict) -> str:
    return f"v{len(reg['versions']) + 1}"


def add(reg: dict, entry: dict) -> dict:
    """Append an entry. A `production` entry supersedes the previous one; a `rejected` entry changes nothing else."""
    if entry["status"] == "production":
        for v in reg["versions"]:
            if v["status"] == "production":
                v["status"] = "superseded"
        reg["production"] = entry["version"]
    reg["versions"].append(entry)
    return reg


def evaluation_split(frame: pd.DataFrame, last: pd.Timestamp, horizons: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """(training rows, rows to score, training cut-off) with no look-ahead and every horizon represented.

    Scored: harvest dates in the last EVAL_DAYS, forecast made on or after `cut`. Training: harvest dates before `cut`.
    `cut` sits max-horizon days before the harvest window, so even 180-day forecasts have a full window of cases.
    (Keeping only forecasts *made* inside the last EVAL_DAYS would leave almost nothing but short horizons.)"""
    window_start = last - pd.Timedelta(days=EVAL_DAYS)
    cut = window_start - pd.Timedelta(days=max(horizons))
    train = frame[frame.target_date < cut]
    score = frame[(frame.date >= cut) & (frame.target_date >= window_start)]
    return train, score, cut


def evaluation_gate(skill_vs_persistence: float, coverage: float, n: int) -> list[Check]:
    lo, hi = COVERAGE_RANGE
    return [
        Check("enough recent cases to evaluate", n >= 1000, f"{n:,} cases"),
        Check(f"error at least {MIN_SKILL_VS_PERSISTENCE:.0%} below today's-price baseline",
              skill_vs_persistence >= MIN_SKILL_VS_PERSISTENCE, f"{skill_vs_persistence:+.1%}"),
        Check(f"P10-P90 coverage between {lo:.0%} and {hi:.0%}", lo <= coverage <= hi, f"{coverage:.1%}"),
    ]
