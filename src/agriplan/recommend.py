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


# HARTI reports some crops only by growing origin. A crop is priced from its LOCAL series; imported produce is left out
# because it is not what a Sri Lankan grower sells.
PRICE_SERIES = {
    "Cabbage": ("Cabbage (Kandy)", "Cabbage (N'Eliya)"),
    "Potato": ("Potato (Welimada)", "Potato (Nuwaraeliya)"),
    "Big Onion": ("Big Onion (Local)",),
}


def series_for(crop: str) -> tuple[str, ...]:
    """HARTI price series names that represent a crop."""
    return PRICE_SERIES.get(crop, (crop,))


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


def water_system(water: str) -> str:
    """DOA surveys either irrigated or fully rain-fed systems. 'limited' water is treated conservatively as rain-fed."""
    return "irrigated" if water == "irrigated" else "rain-fed"


def cost_reference(costs: pd.DataFrame, item: str, system: str = "irrigated") -> dict | None:
    """Latest-edition DOA per-acre reference for a crop and water system (median across districts of the latest 2 editions
    that contain that system). Returns None when DOA has no table for that crop/system."""
    c = costs[(costs.harti_item == item) & (costs.system == system)].copy()
    if c.empty:
        return None
    order = {"2023 Yala": 1, "2023/24 Maha": 2, "2024 Yala": 3, "2024/25 Maha": 4, "2025 Yala": 5}
    c["rank"] = c.season.map(order).fillna(0)
    top = sorted(c["rank"].unique(), reverse=True)[:2]
    c = c[c["rank"].isin(top)]
    cv = DEFAULT_YIELD_CV
    if len(c) >= 3 and c.yield_kg_per_acre.mean() > 0:
        cv = float(np.clip(c.yield_kg_per_acre.std() / c.yield_kg_per_acre.mean(), 0.15, 0.5))
    return {
        "system": system,
        "yield_kg_per_acre": float(c.yield_kg_per_acre.median()),
        "cost_lkr_per_acre": float(c.cost_incl_imputed_lkr_per_acre.median()),
        "cost_excl_imputed_lkr_per_acre": float(c.cost_excl_imputed_lkr_per_acre.median()),
        "doa_farmgate_price": float(c.farmgate_price_lkr_per_kg.median()),
        "n_tables": int(len(c)),
        "seasons": sorted(c.season.unique()),
        "districts": sorted(c.district.unique()),
        "source": f"DOA Cost of Cultivation, {system}, " + ", ".join(sorted(c.season.unique())) + " (" + ", ".join(sorted(c.district.unique())) + ")",
        "yield_cv": cv,
    }


def eligibility(profile: FarmerProfile, prof_row: pd.Series, zone: str, ref: dict | None) -> tuple[bool, str]:
    """Hard suitability constraints. Returns (eligible, reason-if-not)."""
    system = water_system(profile.water)
    if ref is None:
        return False, (f"DOA has no {system} cost-of-cultivation table for this crop, so we cannot cost it "
                       f"(limited water is treated as rain-fed)" if system == "rain-fed" else "No DOA cost-of-cultivation data for this crop")
    if zone not in str(prof_row.zones_allowed).split("|"):
        return False, f"Source guidance does not list the {zone} zone as suitable ({prof_row.zone_source_quote[:90]}...)"
    ex = [d.strip().lower() for d in str(prof_row.get("excluded_districts", "") if pd.notna(prof_row.get("excluded_districts", "")) else "").split("|") if d.strip()]
    if profile.district.lower() in ex:
        return False, f"HORDI excludes {profile.district} (up-country wet zone) for this crop"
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
