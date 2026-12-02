"""Leakage tests: features at origin date t must not depend on anything observed after t."""
import numpy as np
import pandas as pd
import pytest

from agriplan import features


def _synthetic(n_days=900, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")
    rows = []
    for item in ("Beans", "Carrot"):
        for market in ("Dambulla", "Peliyagoda", "Kandy"):
            lp = 4.5 + np.cumsum(rng.normal(0, 0.02, n_days)) + 0.2 * np.sin(2 * np.pi * np.arange(n_days) / 365)
            p = np.exp(lp)
            for d, v in zip(dates, p):
                if rng.random() < 0.9:   # ~10% missing days
                    rows.append({"date": d, "item": item, "market": market,
                                 "price_min": v * 0.95, "price_max": v * 1.05, "price_avg": v})
    df = pd.DataFrame(rows)
    df["key"] = df.item + "|" + df.market
    return df


def test_features_at_t_ignore_future_prices():
    df = _synthetic()
    cut = pd.Timestamp("2023-12-01")
    a = features.build_panel(df).panel
    mutated = df.copy()
    future = mutated.date > cut
    mutated.loc[future, ["price_min", "price_max", "price_avg"]] *= 5.0   # wreck every future price
    b = features.build_panel(mutated).panel
    cols = [c for c in features.PRICE_FEATS if c not in ("nat_ret_7", "nat_ret_30")] + ["nat_ret_7", "nat_ret_30"]
    a = a[a.date <= cut].set_index(["date", "key"]).sort_index()
    b = b[b.date <= cut].set_index(["date", "key"]).sort_index()
    assert a.index.equals(b.index)
    pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=False, rtol=1e-9, atol=1e-9)


def test_seasonal_feature_uses_only_past():
    df = _synthetic()
    pn = features.build_panel(df)
    cut = pd.Timestamp("2023-10-01")
    s1 = features.stack_horizons(pn, horizons=[60], origin_step=1, with_labels=False)
    m = df.copy()
    m.loc[m.date > cut, ["price_min", "price_max", "price_avg"]] *= 3.0
    s2 = features.stack_horizons(features.build_panel(m), horizons=[60], origin_step=1, with_labels=False)
    k = ["date", "key"]
    a = s1[s1.date <= cut].set_index(k).sort_index()["seas_ret"]
    b = s2[s2.date <= cut].set_index(k).sort_index()["seas_ret"]
    pd.testing.assert_series_equal(a, b, check_exact=False, atol=1e-12)


def test_labels_require_real_observation_at_both_ends():
    df = _synthetic()
    pn = features.build_panel(df)
    s = features.stack_horizons(pn, horizons=[30], origin_step=1)
    obs = pn.obs
    for r in s.sample(200, random_state=1).itertuples():
        assert obs.loc[r.date, r.key] and obs.loc[r.target_date, r.key]
        expected = pn.logp.loc[r.target_date, r.key] - pn.logp.loc[r.date, r.key]
        assert r.y == pytest.approx(expected)
