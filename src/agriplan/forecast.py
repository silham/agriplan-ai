"""PriceForecastService: harvest-window wholesale price forecasts from the saved CatBoost artifact.

Decision date t = the last date each series was observed. The horizon for a harvest day d is (d - t) in days; the
model was only trained for horizons in [horizon_min_days, horizon_max_days] and the service REFUSES anything outside
that range rather than extrapolate.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import features as F
from . import models as M


class ForecastUnavailable(Exception):
    """Raised when a forecast cannot be produced honestly (no series, stale data, horizon out of range)."""


@dataclass
class HarvestForecast:
    item: str
    market: str
    harvest_start: pd.Timestamp
    harvest_end: pd.Timestamp
    q10: float
    q50: float
    q90: float
    last_obs_date: pd.Timestamp
    last_price: float
    horizon_min: int
    horizon_max: int
    curve: pd.DataFrame      # per sample day: date, q10, q50, q90 (LKR/kg)
    model_version: str
    coverage: float | None = None   # measured holdout coverage of the P10-P90 range for this forecast's horizon bucket(s)
    unit: str = "LKR/kg (wholesale)"


class PriceForecastService:
    MAX_STALE_DAYS = 21

    def __init__(self, root: Path):
        from catboost import CatBoostRegressor

        self.root = Path(root)
        self.card = json.loads((self.root / "models/model_card.json").read_text())
        self.model = CatBoostRegressor()
        self.model.load_model(str(self.root / "models/catboost_q.cbm"))
        self.cols = self.card["features"]
        self.offsets = {k: float(v) for k, v in self.card["cqr_offsets_log"].items()}
        self.coverage = {r["bucket"]: float(r["coverage"]) for r in self.card["holdout_interval_calibrated_coverage"]}
        self.hmin, self.hmax = int(self.card["horizon_min_days"]), int(self.card["horizon_max_days"])
        self.prices = pd.read_parquet(self.root / "data/processed/prices.parquet")
        wx = None
        if self.card["use_weather"]:
            wx = pd.read_parquet(self.root / "data/processed/weather_features.parquet")
        self.pn = F.build_panel(self.prices, wx)
        last = self.pn.panel.sort_values("date").groupby("key").tail(1).set_index("key")
        self.latest = last
        self.data_last_date = self.prices.date.max()
        self.model_version = f"{self.card.get('git_commit', 'unknown')} ({self.card['trained_at'][:10]})"

    # ------------------------------------------------------------------ discovery
    def markets_for(self, item: str) -> list[str]:
        out = []
        for key, r in self.latest.iterrows():
            if r["item"] == item and (self.data_last_date - r.date).days <= self.MAX_STALE_DAYS:
                out.append(r["market"])
        return sorted(out)

    def items(self) -> list[str]:
        return sorted(self.latest["item"].unique())

    def history(self, item: str, market: str, days: int = 540) -> pd.DataFrame:
        h = self.prices[(self.prices.item == item) & (self.prices.market == market)]
        return h[h.date >= h.date.max() - pd.Timedelta(days=days)][["date", "price_min", "price_max", "price_avg"]]

    # ------------------------------------------------------------------ forecasting
    def predict_harvest_price(self, item: str, market: str, harvest_start, harvest_end, n_days: int = 6) -> HarvestForecast:
        key = f"{item}|{market}"
        if key not in self.latest.index:
            raise ForecastUnavailable(f"No HARTI price series for {item} at {market}")
        base = self.latest.loc[[key]].reset_index()
        t = base.date.iloc[0]
        if (self.data_last_date - t).days > self.MAX_STALE_DAYS:
            raise ForecastUnavailable(f"{item} at {market} was last observed on {t.date()} - too stale to forecast")
        hs, he = pd.Timestamp(harvest_start), pd.Timestamp(harvest_end)
        if he < hs:
            raise ValueError("harvest_end must not precede harvest_start")
        days = pd.date_range(hs, he, periods=min(n_days, (he - hs).days + 1)).normalize().unique()
        hs_days = [(d - t).days for d in days]
        if min(hs_days) < self.hmin or max(hs_days) > self.hmax:
            raise ForecastUnavailable(
                f"Harvest window needs horizons {min(hs_days)}-{max(hs_days)} days after the last observed price "
                f"({t.date()}); the model is validated only for {self.hmin}-{self.hmax} days")
        rows = []
        for d, h in zip(days, hs_days):
            r = base.copy()
            r["h"] = h
            r["target_date"] = d
            tdoy = d.day_of_year
            for k in (1, 2):
                r[f"tgt_sin{k}"] = np.sin(2 * np.pi * k * tdoy / 365.25)
                r[f"tgt_cos{k}"] = np.cos(2 * np.pi * k * tdoy / 365.25)
            r["seas_ret"] = F.seasonal_ret(self.pn, r, h)
            rows.append(r)
        X = pd.concat(rows, ignore_index=True)
        q = M.predict_catboost(self.model, X, self.cols)
        lp = np.log(X.price_t.values)[:, None] + q
        off = M.offsets_for(hs_days, self.offsets)   # per-horizon-bucket conformal widening (log units)
        lp[:, 0] -= off
        lp[:, 2] += off
        cov = float(np.mean([self.coverage.get(M.bucket_of(h), self.coverage.get("ALL", np.nan)) for h in hs_days]))
        price = np.exp(lp)
        curve = pd.DataFrame({"date": days, "q10": price[:, 0], "q50": price[:, 1], "q90": price[:, 2]})
        # window aggregate: mean of per-day log-quantiles (assumes perfectly correlated errors across days -> conservative)
        agg = np.exp(lp.mean(axis=0))
        return HarvestForecast(item, market, hs, he, float(agg[0]), float(agg[1]), float(agg[2]), t,
                               float(X.price_t.iloc[0]), min(hs_days), max(hs_days), curve, self.model_version, cov)
