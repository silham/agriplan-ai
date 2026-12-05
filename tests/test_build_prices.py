"""The committed price table must be exactly what the committed parsed rows produce.

If this fails, `data/processed/prices.parquet` was changed without going through `harti.build_prices`, or the cleaning
rules changed without the data being rebuilt."""
from pathlib import Path

import pandas as pd

from agriplan import harti

ROOT = Path(__file__).resolve().parents[1]


def test_prices_rebuild_from_parsed_rows():
    parsed = pd.read_parquet(ROOT / "data/interim/harti_parsed.parquet")
    parse_log = pd.read_csv(ROOT / "data/processed/parse_log.csv")
    rebuilt, _, _ = harti.build_prices(parsed, parse_log)
    committed = pd.read_parquet(ROOT / "data/processed/prices.parquet")
    pd.testing.assert_frame_equal(rebuilt.reset_index(drop=True), committed.reset_index(drop=True))
