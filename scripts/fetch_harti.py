"""Download and parse HARTI daily price PDFs into data/processed/prices.parquet.

Usage: python scripts/fetch_harti.py [--start 2022-01-01] [--pdf-dir data/raw/harti_pdf]
Raw PDFs are cached under data/raw (gitignored; third-party files are not redistributed).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from agriplan import harti  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--pdf-dir", default=str(ROOT / "data/raw/harti_pdf"))
    ap.add_argument("--workers", type=int, default=4)  # keep low: HARTI throttles/blocks bursts of parallel requests
    ap.add_argument("--min-obs", type=int, default=200, help="min observations per (item, market) series")
    ap.add_argument("--offline", action="store_true", help="use PDFs already cached in --pdf-dir; no network")
    a = ap.parse_args()
    t0 = time.time()

    if a.offline:
        import glob
        import os

        files = sorted(glob.glob(os.path.join(a.pdf_dir, "*.pdf")))
        idx = pd.DataFrame({"path": files, "file_date": [harti.date_from_name(os.path.basename(f)) for f in files]})
        idx = idx.dropna(subset=["file_date"])
    else:
        idx = harti.scrape_index(a.start)
        print(f"index: {len(idx)} PDFs {idx.file_date.min().date()} -> {idx.file_date.max().date()}", flush=True)
        idx = harti.download_pdfs(idx, a.pdf_dir, a.workers)
    print(f"usable PDFs: {len(idx)}  [{time.time()-t0:.0f}s]", flush=True)

    raw, meta = harti.parse_all(idx)
    ok = (meta.status == "ok").sum()
    print(f"parsed OK: {ok}/{len(meta)} ({ok/len(meta):.1%})  rows={len(raw):,}  [{time.time()-t0:.0f}s]", flush=True)
    print(meta.status.value_counts().to_string(), flush=True)

    meta = meta.assign(path=meta.path.str.split("/").str[-1])
    # parsed rows BEFORE date/duplicate cleaning: lets CI rebuild and update the data without the 1.3 GB of PDFs
    interim = ROOT / "data/interim"
    interim.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(interim / "harti_parsed.parquet", index=False)

    df, raw, counts = harti.build_prices(raw, meta, min_obs=a.min_obs)
    print(f"moved {counts['moved_to_file_date']} reports to their filename date (header date already used by another "
          f"report); dropped {counts['stale_copies_dropped']} verbatim copies of the previous day's table; "
          f"rows={len(raw):,}", flush=True)
    print(meta.date_src.value_counts().to_string(), flush=True)

    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    meta.to_csv(out / "parse_log.csv", index=False)
    (ROOT / "data/raw").mkdir(parents=True, exist_ok=True)
    raw.to_parquet(ROOT / "data/raw/prices_raw.parquet", index=False)
    df.to_parquet(out / "prices.parquet", index=False)
    print(f"tidy rows={len(df):,} dates={df.date.nunique()} items={df.item.nunique()} "
          f"markets={df.market.nunique()} series={df.key.nunique()}  "
          f"{df.date.min().date()} -> {df.date.max().date()}", flush=True)


if __name__ == "__main__":
    main()
