import numpy as np
import pytest

from agriplan import profit


def test_estimate_profit_units_and_arithmetic():
    b = profit.estimate_profit(area_acres=2, expected_yield_kg_per_acre=5000, wholesale_price_lkr_per_kg=100,
                               production_cost_lkr_per_acre=200_000, transport_lkr_per_kg=5,
                               farmgate_ratio=0.8, marketable_fraction=0.9)
    kg = 2 * 5000 * 0.9
    assert b.kg_sold == pytest.approx(kg)
    assert b.farmgate_price_lkr_per_kg == pytest.approx(80)
    assert b.revenue_lkr == pytest.approx(kg * 80)
    assert b.net_profit_lkr == pytest.approx(kg * 80 - 2 * 200_000 - kg * 5)
    assert b.net_profit_per_acre_lkr == pytest.approx(b.net_profit_lkr / 2)


@pytest.mark.parametrize("field", ["area_acres", "expected_yield_kg_per_acre", "wholesale_price_lkr_per_kg",
                                   "production_cost_lkr_per_acre", "transport_lkr_per_kg"])
def test_negative_inputs_rejected(field):
    kw = dict(area_acres=1, expected_yield_kg_per_acre=1000, wholesale_price_lkr_per_kg=100,
              production_cost_lkr_per_acre=1000, transport_lkr_per_kg=1)
    kw[field] = -1
    with pytest.raises(ValueError):
        profit.estimate_profit(**kw)


def test_nan_and_bad_fraction_rejected():
    with pytest.raises(ValueError):
        profit.estimate_profit(1, float("nan"), 100, 1000)
    with pytest.raises(ValueError):
        profit.estimate_profit(1, 1000, 100, 1000, marketable_fraction=1.2)


def test_simulation_reproducible_and_ordered():
    a = profit.simulate_profit_per_acre(80, 100, 130, 5000, 300_000, seed=3)
    b = profit.simulate_profit_per_acre(80, 100, 130, 5000, 300_000, seed=3)
    assert a == b
    assert a["cvar10"] <= a["p10"] <= a["p50"] <= a["p90"]
    assert 0 <= a["prob_loss"] <= 1


def test_wider_forecast_means_more_risk():
    narrow = profit.simulate_profit_per_acre(95, 100, 105, 5000, 300_000, seed=1)
    wide = profit.simulate_profit_per_acre(60, 100, 160, 5000, 300_000, seed=1)
    assert wide["std"] > narrow["std"]


def test_price_quantiles_validated():
    with pytest.raises(ValueError):
        profit.sample_prices(120, 100, 130, 10, np.random.default_rng(0))
