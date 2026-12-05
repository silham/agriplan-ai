"""Add HARTI reports published since the last run to the price table. Downloads only the new PDFs.

Writes data/interim/harti_parsed.parquet, data/processed/parse_log.csv and data/processed/prices.parquet, and only
if the rebuilt table passes validation. An unreachable website is not an error: nothing changes and a warning is shown.
A report that cannot be parsed is left out of the log, so the next run tries it again.

Usage: python scripts/update_data.py
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agriplan import harti  # noqa: E402
from agriplan import validate as V  # noqa: E402

LOOKBACK_DAYS = 14   # also pick up reports that HARTI uploads late
INTERIM = ROOT / "data/interim/harti_parsed.parquet"
LOG = ROOT / "data/processed/parse_log.csv"
PRICES = ROOT / "data/processed/prices.parquet"


def warn(message: str) -> None:
    print(f"::warning::{message}")   # shown as an annotation on the GitHub Actions run


def main() -> int:
    log = pd.read_csv(LOG)
    parsed = pd.read_parquet(INTERIM)
    old_prices = pd.read_parquet(PRICES)
    since = pd.to_datetime(log.file_date).max() - pd.Timedelta(days=LOOKBACK_DAYS)

    with tempfile.TemporaryDirectory() as tmp:
        try:
            idx = harti.scrape_index()
        except Exception as e:  # network error, block, or a changed index page
            warn(f"HARTI index unavailable, no new data ({type(e).__name__}: {e})")
            return 0
        file_names = idx.name.str.replace(r"[^A-Za-z0-9._()-]", "_", regex=True)   # as saved by download_pdfs
        todo = idx[(idx.file_date >= since) & ~file_names.isin(log.path)]
        if todo.empty:
            print("no new reports")
            return 0
        print(f"{len(todo)} reports not seen before, {todo.file_date.min().date()} -> {todo.file_date.max().date()}")
        got = harti.download_pdfs(todo, tmp, max_workers=2)
        if got.empty:
            warn("new reports are listed but none could be downloaded")
            return 0
        rows, meta = harti.parse_all(got)

    ok = meta[meta.status == "ok"]
    print(f"parsed {len(ok)}/{len(meta)} new reports")
    if len(ok) < 0.5 * len(meta):
        print(f"most new reports failed to parse (layout change?): {meta.status.value_counts().to_dict()}")
        return 1
    if ok.empty:
        return 0

    new_log = ok.assign(path=ok.path.map(lambda p: Path(p).name),
                        file_date=pd.to_datetime(ok.file_date).dt.strftime("%Y-%m-%d"),
                        content_date=pd.to_datetime(ok.content_date).dt.strftime("%Y-%m-%d"))
    log = pd.concat([log, new_log[log.columns]], ignore_index=True)
    parsed = pd.concat([parsed, rows[parsed.columns]], ignore_index=True)
    prices, _, _ = harti.build_prices(parsed, log)

    checks = V.check_prices(prices, previous=old_prices)
    for c in checks:
        print(c)
    if V.failed(checks):
        print("update rejected: the existing data is unchanged")
        return 1

    parsed.to_parquet(INTERIM, index=False)
    log.to_csv(LOG, index=False)
    prices.to_parquet(PRICES, index=False)
    print(f"price rows {len(old_prices):,} -> {len(prices):,}; last date "
          f"{old_prices.date.max().date()} -> {prices.date.max().date()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
