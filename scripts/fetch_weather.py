"""Fetch Open-Meteo daily weather for four agro-climatic regions and save lagged features.

Usage: python scripts/fetch_weather.py [--start 2021-09-01] [--end YYYY-MM-DD]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agriplan import weather  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-09-01")
    ap.add_argument("--end", default=None)
    a = ap.parse_args()
    import pandas as pd
    end = a.end or (pd.Timestamp.today() - pd.Timedelta(days=2)).strftime("%Y-%m-%d")  # archive lags ~2 days
    wx = weather.fetch_weather(a.start, end)
    print(f"raw weather rows={len(wx):,} {wx.date.min().date()} -> {wx.date.max().date()}")
    feats = weather.weather_features(wx)
    out = ROOT / "data/processed/weather_features.parquet"
    feats.to_parquet(out, index=False)
    print(f"wrote {out} rows={len(feats):,}")


if __name__ == "__main__":
    main()
