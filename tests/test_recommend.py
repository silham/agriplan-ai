"""Recommendation-layer tests with a stub forecaster (no model needed)."""
from pathlib import Path

import pandas as pd
import pytest

from agriplan import recommend as R
from agriplan.forecast import ForecastUnavailable, HarvestForecast
from agriplan.services import RecommendationService

ROOT = Path(__file__).resolve().parents[1]
NEEDED = [ROOT / "data/processed/cultivation_costs.csv", ROOT / "data/processed/prices.parquet"]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in NEEDED), reason="processed data not built")


class StubForecaster:
    """Deterministic forecaster: every item has a series at two markets; some crops can be made unavailable."""
    hmin, hmax = 14, 180

    def __init__(self, prices, unavailable=()):
        self.prices = prices
        self.data_last_date = prices.date.max()
        self.unavailable = set(unavailable)

    def markets_for(self, item):
        return ["Dambulla", "Kandy"]

    def predict_harvest_price(self, item, market, hs, he):
        if any(item in R.series_for(c) for c in self.unavailable):
            raise ForecastUnavailable("stub: no forecast")
        base = 100.0 + (10 if market == "Kandy" else 0)
        t = self.data_last_date
        return HarvestForecast(item, market, hs, he, base * 0.8, base, base * 1.3, t, 90.0, 40, 70,
                               pd.DataFrame({"date": [hs], "q10": [base * .8], "q50": [base], "q90": [base * 1.3]}), "stub", 0.8)


@pytest.fixture(scope="module")
def prices():
    return pd.read_parquet(ROOT / "data/processed/prices.parquet")


def service(prices, unavailable=()):
    svc = RecommendationService.__new__(RecommendationService)
    svc.root = ROOT
    svc.fc = StubForecaster(prices, unavailable)
    cfg = R.load_configs(ROOT)
    svc.profiles, svc.zones, svc.costs = cfg["profiles"], cfg["zones"], cfg["costs"]
    from agriplan.services import compute_farmgate_ratios
    svc.ratios = compute_farmgate_ratios(prices, svc.costs)
    return svc


def profile(prices, **kw):
    d = dict(district="Kandy", land_acres=2.0, planting_date=prices.date.max() + pd.Timedelta(days=10), water="irrigated",
             budget_lkr=5_000_000.0, risk="balanced")
    d.update(kw)
    return R.FarmerProfile(**d)


def test_unsuitable_zone_excluded(prices):
    ranked, exc = service(prices).recommend(profile(prices, district="Nuwara Eliya"))
    assert "Brinjals" not in set(ranked["item"])                       # not listed for the upcountry zone
    assert "Tomato" not in set(ranked["item"])                         # HORDI excludes the up-country wet zone
    assert "Tomato" in set(exc["item"])


def test_rain_fed_requires_doa_rain_fed_evidence(prices):
    ranked, exc = service(prices).recommend(profile(prices, district="Anuradhapura", water="rain-fed"))
    assert set(ranked["item"]) <= {"Green Chillies", "Pumpkin", "Beans", "Manioc"}
    for r in ranked.itertuples():
        assert "rain-fed" in r.cost_source


def test_budget_never_exceeded_and_area_capped(prices):
    p = profile(prices, budget_lkr=900_000.0, land_acres=10.0)
    ranked, _ = service(prices).recommend(p)
    assert len(ranked) > 0
    for r in ranked.itertuples():
        assert r.investment <= p.budget_lkr + 1e-6
        assert r.planted_acres <= p.land_acres + 1e-9


def test_missing_forecast_never_fabricates(prices):
    svc = service(prices)
    ranked, _ = svc.recommend(profile(prices))
    victim = ranked.item.iloc[0]
    ranked2, exc2 = service(prices, unavailable=[victim]).recommend(profile(prices))
    assert victim not in set(ranked2["item"])
    assert victim in set(exc2["item"])


def test_negative_inputs_rejected(prices):
    with pytest.raises(ValueError):
        profile(prices, budget_lkr=-1.0).validate()
    with pytest.raises(ValueError):
        profile(prices, land_acres=0.0).validate()
    with pytest.raises(ValueError):
        profile(prices, overrides={"Carrot": {"yield": -5.0}}).validate()


def test_reproducible(prices):
    a, _ = service(prices).recommend(profile(prices))
    b, _ = service(prices).recommend(profile(prices))
    assert list(a["item"]) == list(b["item"])
    assert list(a["score"].round(6)) == list(b["score"].round(6))


def test_farmer_inputs_change_ranking(prices):
    base, _ = service(prices).recommend(profile(prices))
    top = base.item.iloc[0]
    worse, _ = service(prices).recommend(profile(prices, overrides={top: {"yield": 100.0, "cost": None}}))
    assert worse.item.iloc[0] != top


def test_planting_before_data_rejected(prices):
    with pytest.raises(ValueError):
        service(prices).recommend(profile(prices, planting_date=prices.date.max() - pd.Timedelta(days=5)))


def test_every_profiled_crop_has_a_price_series(prices):
    """A crop with no matching HARTI series would silently never be recommended."""
    names = set(prices["item"])
    for crop in R.load_configs(ROOT)["profiles"]["item"]:
        assert set(R.series_for(crop)) <= names, crop
