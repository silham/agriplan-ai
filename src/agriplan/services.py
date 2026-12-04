"""RecommendationService: ties forecasts, DOA costs/yields, suitability and profit simulation together."""
from __future__ import annotations

from pathlib import Path

import dataclasses

import numpy as np
import pandas as pd

from . import profit as P
from . import recommend as R
from .forecast import ForecastUnavailable, PriceForecastService

DEFAULT_RATIO = 0.75   # ASSUMPTION used only if a crop has no DOA/HARTI season overlap to derive a ratio from


def season_window(season: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Approximate calendar window of a DOA season label ('2025 Yala', '2024/25 Maha'). Yala = Apr-Sep, Maha = Oct-Mar."""
    s = season.strip()
    if s.endswith("Yala"):
        y = int(s.split()[0])
        return pd.Timestamp(y, 4, 1), pd.Timestamp(y, 9, 30)
    if s.endswith("Maha"):
        y = int(s.split("/")[0])
        return pd.Timestamp(y, 10, 1), pd.Timestamp(y + 1, 3, 31)
    return None


def compute_farmgate_ratios(prices: pd.DataFrame, costs: pd.DataFrame) -> pd.DataFrame:
    """ratio = DOA farm-gate price of produce / mean HARTI wholesale price (all markets, season window), per cost table."""
    rows = []
    for r in costs[costs.harti_item.notna()].itertuples():
        w = season_window(r.season)
        if w is None:
            continue
        sub = prices[(prices.date >= w[0]) & (prices.date <= w[1]) & prices.item.isin(R.series_for(r.harti_item))]
        if len(sub) < 30:
            continue
        rows.append({"item": r.harti_item, "season": r.season, "district": r.district,
                     "doa_farmgate": r.farmgate_price_lkr_per_kg, "harti_wholesale": sub.price_avg.mean(),
                     "ratio": r.farmgate_price_lkr_per_kg / sub.price_avg.mean()})
    return pd.DataFrame(rows, columns=["item", "season", "district", "doa_farmgate", "harti_wholesale", "ratio"])


def crop_reliability(preds: pd.DataFrame) -> dict[str, dict]:
    """Per-crop track record on the holdout: share of actual prices inside the calibrated P10-P90 range, and median-forecast
    skill against 'the price stays where it is'. Pooled figures hide large differences between crops."""
    out = {}
    names = preds["item"].astype(str)
    for crop in sorted({*names, *R.PRICE_SERIES}):
        g = preds[names.isin(R.series_for(crop))]
        if g.empty:
            continue
        actual = g.price_t * np.exp(g.y)
        err = np.abs(actual - g.price_t * np.exp(g.q50)).mean()
        out[crop] = {"coverage": float(((g.y >= g.q10) & (g.y <= g.q90)).mean()),
                     "skill_vs_persistence": float(1 - err / np.abs(actual - g.price_t).mean()), "n": int(len(g))}
    return out


class RecommendationService:
    def __init__(self, root: Path, forecaster: PriceForecastService | None = None):
        self.root = Path(root)
        self.fc = forecaster or PriceForecastService(root)
        cfg = R.load_configs(self.root)
        self.profiles, self.zones, self.costs = cfg["profiles"], cfg["zones"], cfg["costs"]
        self.ratios = compute_farmgate_ratios(self.fc.prices, self.costs)
        preds = self.root / "reports/holdout_predictions.parquet"
        self.reliability = crop_reliability(pd.read_parquet(preds)) if preds.exists() else {}

    def zone_of(self, district: str) -> str | None:
        z = self.zones[self.zones.district.str.lower() == district.lower()]
        return None if z.empty else z.zone.iloc[0]

    def ratio_for(self, item: str) -> tuple[float, str]:
        r = self.ratios[self.ratios.item == item].ratio.clip(0.3, 1.2)
        if len(r) >= 1:
            return float(r.median()), f"estimated: median of {len(r)} DOA farm-gate / HARTI wholesale comparisons"
        return DEFAULT_RATIO, "assumption (no DOA/HARTI overlap for this crop)"

    def recommend(self, profile: R.FarmerProfile) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Returns (ranked recommendations, excluded crops with reasons)."""
        profile.validate()
        planting = pd.Timestamp(profile.planting_date)
        zone = self.zone_of(profile.district)
        if zone is None:
            raise ValueError(f"Unknown district {profile.district!r}")
        if planting < self.fc.data_last_date:
            raise ValueError(f"Planting date must be on or after the latest price data ({self.fc.data_last_date.date()})")

        cands, excluded = [], []
        for _, pr in self.profiles.iterrows():
            item = pr["item"]
            ref = R.cost_reference(self.costs, item, R.water_system(profile.water))
            ok, why = R.eligibility(profile, pr, zone, ref)
            if not ok:
                excluded.append({"item": item, "reason": why})
                continue
            ov = profile.overrides.get(item, {})
            y_exp = ov.get("yield") if ov.get("yield") is not None else ref["yield_kg_per_acre"]
            cost = ov.get("cost") if ov.get("cost") is not None else ref["cost_lkr_per_acre"]
            ratio, ratio_src = (ov["ratio"], "farmer-entered") if ov.get("ratio") is not None else self.ratio_for(item)
            if cost <= 0:
                excluded.append({"item": item, "reason": "Production cost must be > 0"})
                continue
            acres = min(profile.land_acres, profile.budget_lkr / cost)
            if acres < 0.05:
                excluded.append({"item": item, "reason": f"Budget too small: needs about Rs {cost:,.0f} per acre"})
                continue
            hs, he = R.harvest_window(planting, pr)
            fcs, last_err = [], "No forecast available for any market"
            for series in R.series_for(item):
                for mk in self.fc.markets_for(series):
                    if profile.preferred_markets and mk not in profile.preferred_markets:
                        continue
                    try:
                        fcs.append(self.fc.predict_harvest_price(series, mk, hs, he))
                    except ForecastUnavailable as e:
                        last_err = str(e)
            if not fcs:
                excluded.append({"item": item, "reason": last_err})
                continue
            # Price used for profit = MEDIAN across the considered markets (the farm-gate ratio is calibrated against an
            # all-market average, so taking the single best market would be optimistic). The best-priced market is informational.
            best = max(fcs, key=lambda f: f.q50)
            agg = {k: float(np.median([getattr(f, k) for f in fcs])) for k in ("q10", "q50", "q90", "last_price")}
            best = dataclasses.replace(best, q10=agg["q10"], q50=agg["q50"], q90=agg["q90"], last_price=agg["last_price"])
            top_market = max(fcs, key=lambda f: f.q50)
            n_mk = len({f.market for f in fcs})
            sim = P.simulate_profit_per_acre(best.q10, best.q50, best.q90, y_exp, cost,
                                             transport_lkr_per_kg=profile.transport_lkr_per_kg, farmgate_ratio=ratio,
                                             yield_cv=ref["yield_cv"])
            pb = P.estimate_profit(acres, y_exp, best.q50, cost, profile.transport_lkr_per_kg, 0.0, ratio)
            chg = best.q50 / best.last_price - 1
            reasons = [
                f"Forecast harvest-window wholesale median Rs {best.q50:,.0f}/kg across {n_mk} market(s); best-priced market {top_market.market} (Rs {top_market.q50:,.0f}/kg) "
                f"({chg:+.0%} vs latest Rs {best.last_price:,.0f}/kg).",
                f"Expected {y_exp:,.0f} kg/acre at about Rs {cost:,.0f}/acre cost ({ref['source']}).",
                f"Chance of a loss in simulation: {sim['prob_loss']:.0%}; worst-10% average Rs {sim['cvar10']:,.0f}/acre.",
            ]
            cands.append({
                "item": item, "market": (f"{n_mk} markets (median)" if n_mk > 1 else best.market), "best_market": top_market.market,
                "best_market_q50": top_market.q50, "zone": zone,
                "plant": planting.date(), "harvest_start": hs.date(), "harvest_end": he.date(),
                "duration_days": (f"{int(pr.days_min)}" if pr.days_min == pr.days_max else f"{int(pr.days_min)}-{int(pr.days_max)}")
                                 + f" days {pr.duration_anchor}",
                "last_price": best.last_price, "q10": best.q10, "q50": best.q50, "q90": best.q90,
                "horizon": f"{best.horizon_min}-{best.horizon_max} d",
                "yield_kg_per_acre": y_exp, "yield_source": "farmer-entered" if ov.get("yield") is not None else ref["source"],
                "cost_lkr_per_acre": cost, "cost_source": "farmer-entered" if ov.get("cost") is not None else ref["source"],
                "farmgate_ratio": ratio, "ratio_source": ratio_src,
                "planted_acres": acres, "profit": sim, "profit_total": pb,
                "profit_per_acre_mean": sim["mean"], "profit_per_acre_p10": sim["p10"], "prob_loss": sim["prob_loss"],
                "total_profit_mean": sim["mean"] * acres, "investment": cost * acres,
                "reasons": reasons, "forecast": best, "duration_source": pr.duration_source,
                "verification": pr.verification_status,
            })
        ranked = R.rank(cands, profile.risk)
        return ranked, pd.DataFrame(excluded)
