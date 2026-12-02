"""Profitability maths. All monetary values are LKR; area in acres; yield in kg/acre; prices in LKR/kg.

Farm-gate price = wholesale price x farmgate_ratio (HARTI wholesale -> price the farmer receives).
Every function validates its inputs; negative values raise ValueError.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Z90 = 1.2815515655446004  # standard-normal 90th percentile


def _nonneg(**kw):
    for k, v in kw.items():
        if v is None or not np.isfinite(v) or v < 0:
            raise ValueError(f"{k} must be a non-negative finite number (got {v!r})")


@dataclass
class ProfitBreakdown:
    area_acres: float
    yield_kg_per_acre: float
    marketable_fraction: float
    wholesale_price_lkr_per_kg: float
    farmgate_ratio: float
    farmgate_price_lkr_per_kg: float
    kg_sold: float
    revenue_lkr: float
    production_cost_lkr: float
    transport_cost_lkr: float
    other_selling_cost_lkr: float
    net_profit_lkr: float
    net_profit_per_acre_lkr: float
    units: dict = field(default_factory=lambda: {
        "area": "acres", "yield": "kg/acre", "price": "LKR/kg", "money": "LKR", "profit_per_acre": "LKR/acre"})


def estimate_profit(area_acres, expected_yield_kg_per_acre, wholesale_price_lkr_per_kg,
                    production_cost_lkr_per_acre, transport_lkr_per_kg=0.0, other_selling_lkr_per_kg=0.0,
                    farmgate_ratio=1.0, marketable_fraction=1.0) -> ProfitBreakdown:
    _nonneg(area_acres=area_acres, expected_yield_kg_per_acre=expected_yield_kg_per_acre,
            wholesale_price_lkr_per_kg=wholesale_price_lkr_per_kg,
            production_cost_lkr_per_acre=production_cost_lkr_per_acre, transport_lkr_per_kg=transport_lkr_per_kg,
            other_selling_lkr_per_kg=other_selling_lkr_per_kg, farmgate_ratio=farmgate_ratio,
            marketable_fraction=marketable_fraction)
    if marketable_fraction > 1 or farmgate_ratio > 1.5:
        raise ValueError("marketable_fraction must be <= 1 and farmgate_ratio <= 1.5")
    fg = wholesale_price_lkr_per_kg * farmgate_ratio
    kg = area_acres * expected_yield_kg_per_acre * marketable_fraction
    revenue = kg * fg
    prod = area_acres * production_cost_lkr_per_acre
    trans = kg * transport_lkr_per_kg
    other = kg * other_selling_lkr_per_kg
    net = revenue - prod - trans - other
    return ProfitBreakdown(area_acres, expected_yield_kg_per_acre, marketable_fraction,
                           wholesale_price_lkr_per_kg, farmgate_ratio, fg, kg, revenue, prod, trans, other,
                           net, net / area_acres if area_acres > 0 else 0.0)


def sample_prices(q10, q50, q90, n, rng) -> np.ndarray:
    """Two-piece lognormal through the forecast P10/P50/P90 (asymmetric spread allowed)."""
    _nonneg(q10=q10, q50=q50, q90=q90)
    if not (0 < q10 <= q50 <= q90):
        raise ValueError("require 0 < q10 <= q50 <= q90")
    s_lo = max((np.log(q50) - np.log(q10)) / Z90, 1e-6)
    s_hi = max((np.log(q90) - np.log(q50)) / Z90, 1e-6)
    z = rng.standard_normal(n)
    return np.exp(np.log(q50) + np.where(z < 0, z * s_lo, z * s_hi))


def simulate_profit_per_acre(q10, q50, q90, expected_yield_kg_per_acre, production_cost_lkr_per_acre,
                             transport_lkr_per_kg=0.0, other_selling_lkr_per_kg=0.0, farmgate_ratio=1.0,
                             marketable_fraction=1.0, yield_cv=0.25, n=4000, seed=0) -> dict:
    """Monte-Carlo net profit per acre from price uncertainty (forecast quantiles) and yield uncertainty.

    Yield ~ lognormal with mean `expected_yield` and coefficient of variation `yield_cv`. Price and yield are
    treated as independent (an assumption: not validated)."""
    _nonneg(expected_yield_kg_per_acre=expected_yield_kg_per_acre, production_cost_lkr_per_acre=production_cost_lkr_per_acre,
            transport_lkr_per_kg=transport_lkr_per_kg, other_selling_lkr_per_kg=other_selling_lkr_per_kg,
            farmgate_ratio=farmgate_ratio, marketable_fraction=marketable_fraction, yield_cv=yield_cv)
    rng = np.random.default_rng(seed)
    price = sample_prices(q10, q50, q90, n, rng) * farmgate_ratio
    sig = np.sqrt(np.log(1 + yield_cv ** 2))
    yld = expected_yield_kg_per_acre * np.exp(rng.normal(-sig ** 2 / 2, sig, n)) * marketable_fraction
    profit = yld * (price - transport_lkr_per_kg - other_selling_lkr_per_kg) - production_cost_lkr_per_acre
    p10 = float(np.percentile(profit, 10))
    worst = profit[profit <= p10]
    return {
        "mean": float(profit.mean()), "std": float(profit.std()), "p10": p10,
        "p50": float(np.median(profit)), "p90": float(np.percentile(profit, 90)),
        "cvar10": float(worst.mean()), "prob_loss": float((profit < 0).mean()),
    }
