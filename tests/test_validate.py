"""The validation step must reject the kinds of bad data a source change could produce."""
from pathlib import Path

import pandas as pd
import pytest

from agriplan import validate as V

ROOT = Path(__file__).resolve().parents[1]
TODAY = pd.Timestamp("2026-06-30")


def good():
    df = pd.DataFrame({"date": pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03"]), "item": "Beans",
                       "market": "Kandy", "price_min": 100.0, "price_max": 140.0, "price_avg": 120.0})
    return df.assign(key="Beans|Kandy")


def names(checks):
    return {c.name for c in V.failed(checks)}


def test_good_table_passes():
    assert not V.failed(V.check_prices(good(), previous=good(), today=TODAY))


@pytest.mark.parametrize("change, expected", [
    (dict(price_min=0.0), "prices within bounds and min <= mid <= max"),
    (dict(price_max=90.0), "prices within bounds and min <= mid <= max"),
    (dict(date=pd.Timestamp("2027-01-01")), "no dates in the future"),
    (dict(date=pd.Timestamp("2026-06-02")), "one row per date and series"),
    (dict(item=None), "no missing values"),
])
def test_bad_row_is_caught(change, expected):
    df = good()
    for col, value in change.items():
        df.loc[0, col] = value
    assert expected in names(V.check_prices(df, today=TODAY))


def test_shrunken_or_stale_update_is_caught():
    failed = names(V.check_prices(good().iloc[:1], previous=good(), today=TODAY))
    assert {"row count did not shrink", "data did not move backwards"} <= failed


def test_missing_column_is_caught():
    assert V.failed(V.check_prices(good().drop(columns="price_avg"), today=TODAY))


def test_committed_data_and_model_are_valid():
    prices = pd.read_parquet(ROOT / "data/processed/prices.parquet")
    checks = V.check_prices(prices) + V.check_model(ROOT)
    assert not V.failed(checks), [str(c) for c in V.failed(checks)]
