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

from agriplan import harti  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--pdf-dir", default=str(ROOT / "data/raw/harti_pdf"))
    ap.add_argument("--workers", type=int, default=4)  # keep low: HARTI throttles/blocks bursts of parallel requests
    a = ap.parse_args()
    t0 = time.time()

    idx = harti.scrape_index(a.start)
    print(f"index: {len(idx)} PDFs {idx.file_date.min().date()} -> {idx.file_date.max().date()}", flush=True)
    idx = harti.download_pdfs(idx, a.pdf_dir, a.workers)
    print(f"usable PDFs: {len(idx)}  [{time.time()-t0:.0f}s]", flush=True)

    raw, meta = harti.parse_all(idx)
    ok = (meta.status == "ok").sum()
    print(f"parsed OK: {ok}/{len(meta)} ({ok/len(meta):.1%})  rows={len(raw):,}  [{time.time()-t0:.0f}s]", flush=True)
    print(meta.status.value_counts().to_string(), flush=True)

    raw, n_dup = harti.drop_stale_copies(raw)
    print(f"dropped {n_dup} files that are verbatim copies of the previous day's table; rows={len(raw):,}", flush=True)
    print(meta.date_src.value_counts().to_string(), flush=True)

    out = ROOT / "data/processed"
    out.mkdir(parents=True, exist_ok=True)
    meta.assign(path=meta.path.str.split("/").str[-1]).to_csv(out / "parse_log.csv", index=False)
    raw.to_parquet(ROOT / "data/raw/prices_raw.parquet", index=False)
    df = harti.tidy(raw)
    df.to_parquet(out / "prices.parquet", index=False)
    print(f"tidy rows={len(df):,} dates={df.date.nunique()} items={df.item.nunique()} "
          f"markets={df.market.nunique()} series={df.key.nunique()}  "
          f"{df.date.min().date()} -> {df.date.max().date()}", flush=True)


if __name__ == "__main__":
    main()
