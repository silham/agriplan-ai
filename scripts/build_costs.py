"""Download DOA 'Cost of Cultivation' editions and build data/processed/cultivation_costs.csv.

Usage: python scripts/build_costs.py
Raw PDFs are cached under data/raw/doa (gitignored). Only the parsed, attributed table is published.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agriplan import doa_costs  # noqa: E402

# Editions used (verified present on https://doa.gov.lk/sepc-downloads_en/ on 2026-12-02).
# 2022/23 Maha and older are excluded: pre-dates the post-crisis cost level and some yields parse implausibly.
WANT = ["2025 Yala", "2024/25 Maha", "2024 Yala", "2023/24 Maha", "2023 Yala"]


def main():
    html = requests.get(doa_costs.SEPC_URL, timeout=90).text
    files = doa_costs.list_coc_files(html)
    print(f"{len(files)} editions listed on SEPC page")
    frames = []
    for f in files:
        label = re.sub(r"\s+", " ", f["label"])
        if not any(w.lower() in label.lower() for w in WANT):
            continue
        dest = ROOT / "data/raw/doa" / f"{f['drive_id']}.pdf"
        try:
            doa_costs.download(f["drive_id"], dest)
            df = doa_costs.parse_pdf(dest, label, f"https://drive.google.com/file/d/{f['drive_id']}/view")
        except Exception as e:  # keep going; report at the end
            print(f"  SKIP {label}: {type(e).__name__}: {e}")
            continue
        print(f"  {label:<45} {len(df):>3} vegetable/OFC tables")
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["harti_item"] = out.crop_raw.map(doa_costs.harti_item)
    out["retrieved"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    p = ROOT / "data/processed/cultivation_costs.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(p, index=False)
    print(f"wrote {p} ({len(out)} rows); mapped to HARTI items: {out.harti_item.notna().sum()}")


if __name__ == "__main__":
    main()
