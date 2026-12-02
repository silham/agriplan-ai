"""Suitability filtering and risk-adjusted crop ranking.

Hard constraints (zone, water, budget, horizon coverage) filter crops out; they are never traded off against
profit. Ranking score = E[profit] - lambda * std(profit), with lambda set by the farmer's risk preference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import profit as P

LAMBDA = {"conservative": 1.0, "balanced": 0.5, "aggressive": 0.1}
DEFAULT_HARVEST_SPREAD_DAYS = 14   # ASSUMPTION: multi-pick crops are harvested over ~2 weeks beyond the last stated day
DEFAULT_TRANSPORT_LKR_PER_KG = 10.0  # ASSUMPTION placeholder - farmer is asked to override
DEFAULT_YIELD_CV = 0.25            # ASSUMPTION - see DATA_CARD (DOA yields vary between districts/seasons)
RAIN_FED_OK_FALLBACK: set[str] = set()


@dataclass
class FarmerProfile:
    district: str
    land_acres: float
    planting_date: pd.Timestamp
    water: str                 # "irrigated" | "rain-fed" | "limited"
    budget_lkr: float
    risk: str = "balanced"
    cultivation: str = "open field"
    preferred_markets: list[str] = field(default_factory=list)
    transport_lkr_per_kg: float = DEFAULT_TRANSPORT_LKR_PER_KG
    overrides: dict = field(default_factory=dict)   # {item: {"yield":..., "cost":..., "ratio":...}}

    def validate(self):
        P._nonneg(land_acres=self.land_acres, budget_lkr=self.budget_lkr, transport_lkr_per_kg=self.transport_lkr_per_kg)
        if self.land_acres <= 0:
            raise ValueError("land_acres must be > 0")
        if self.water not in ("irrigated", "rain-fed", "limited"):
            raise ValueError("water must be irrigated, rain-fed or limited")
        if self.risk not in LAMBDA:
            raise ValueError(f"risk must be one of {list(LAMBDA)}")
        for item, o in self.overrides.items():
            for k in ("yield", "cost", "ratio"):
                if o.get(k) is not None:
                    P._nonneg(**{f"{item}.{k}": o[k]})


def load_configs(root: Path) -> dict:
    prof = pd.read_csv(root / "configs/crop_profiles.csv")
    zones = pd.read_csv(root / "configs/district_zone.csv")
    costs = pd.read_csv(root / "data/processed/cultivation_costs.csv")
    return {"profiles": prof, "zones": zones, "costs": costs}


def cost_reference(costs: pd.DataFrame, item: str) -> dict | None:
    """Latest-edition DOA per-acre reference for a crop (median across districts of the latest 2 editions)."""
    c = costs[costs.harti_item == item].copy()
    if c.empty:
        return None
    order = {"2023 Yala": 1, "2023/24 Maha": 2, "2024 Yala": 3, "2024/25 Maha": 4, "2025 Yala": 5}
    c["rank"] = c.season.map(order).fillna(0)
    top = sorted(c["rank"].unique(), reverse=True)[:2]
    c = c[c["rank"].isin(top)]
    return {
        "yield_kg_per_acre": float(c.yield_kg_per_acre.median()),
        "cost_lkr_per_acre": float(c.cost_incl_imputed_lkr_per_acre.median()),
        "cost_excl_imputed_lkr_per_acre": float(c.cost_excl_imputed_lkr_per_acre.median()),
        "doa_farmgate_price": float(c.farmgate_price_lkr_per_kg.median()),
        "n_tables": int(len(c)),
        "seasons": sorted(c.season.unique()),
        "districts": sorted(c.district.unique()),
        "source": "DOA Cost of Cultivation (" + ", ".join(sorted(c.season.unique())) + ")",
        "yield_cv": float(np.clip((c.groupby("season").yield_kg_per_acre.std().mean() / c.yield_kg_per_acre.mean())
                                  if len(c) > 2 and c.yield_kg_per_acre.mean() > 0 else DEFAULT_YIELD_CV, 0.15, 0.5)),
        "rain_fed_evidence": bool((costs[costs.harti_item == item].system == "rain-fed").any()),
    }


def eligibility(profile: FarmerProfile, prof_row: pd.Series, zone: str, ref: dict | None) -> tuple[bool, str]:
    """Hard suitability constraints. Returns (eligible, reason-if-not)."""
    if ref is None:
        return False, "No DOA cost-of-cultivation data for this crop"
    if zone not in str(prof_row.zones_allowed).split("|"):
        return False, f"HORDI/DOA guidance does not list the {zone} zone as suitable"
    if profile.water == "rain-fed" and not ref["rain_fed_evidence"]:
        return False, "DOA reports this crop only under irrigation; rain-fed cultivation is not supported by our data"
    return True, ""


def harvest_window(planting: pd.Timestamp, prof_row: pd.Series, spread_days: int = DEFAULT_HARVEST_SPREAD_DAYS):
    start = planting + pd.Timedelta(days=int(prof_row.days_min))
    end = planting + pd.Timedelta(days=int(prof_row.days_max) + spread_days)
    return start, end


def rank(candidates: list[dict], risk: str) -> pd.DataFrame:
    """candidates: dicts with 'item', 'profit' (simulate_profit_per_acre output) + display fields."""
    lam = LAMBDA[risk]
    df = pd.DataFrame(candidates)
    if df.empty:
        return df
    df["score"] = df.apply(lambda r: r["profit"]["mean"] - lam * r["profit"]["std"], axis=1)
    return df.sort_values("score", ascending=False).reset_index(drop=True)
