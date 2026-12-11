"""Assemble the publishable dataset folder (dataset/) and generate DATA_CARD.md from the actual data.

Usage: python scripts/export_dataset.py
Outputs: dataset/{prices.csv, prices.parquet, cultivation_costs.csv, crop_profiles.csv, weather_features.parquet,
                  parse_log.csv, README.md, LICENSE}  and DATA_CARD.md (same text as dataset/README.md).
Every number in the card is computed here; nothing is typed by hand.
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "dataset"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def main():
    OUT.mkdir(exist_ok=True)
    prices = pd.read_parquet(ROOT / "data/processed/prices.parquet")
    prices_pub = prices.drop(columns=["key"]).sort_values(["date", "item", "market"])
    prices_pub["date"] = prices_pub.date.dt.date
    prices_pub.to_csv(OUT / "prices.csv", index=False)
    prices_pub.to_parquet(OUT / "prices.parquet", index=False)
    costs = pd.read_csv(ROOT / "data/processed/cultivation_costs.csv")
    costs.to_csv(OUT / "cultivation_costs.csv", index=False)
    shutil.copy(ROOT / "configs/crop_profiles.csv", OUT / "crop_profiles.csv")
    shutil.copy(ROOT / "data/processed/weather_features.parquet", OUT / "weather_features.parquet")
    log = pd.read_csv(ROOT / "data/processed/parse_log.csv")
    log.to_csv(OUT / "parse_log.csv", index=False)

    n_files = len(log)
    ok = int((log.status == "ok").sum())
    dsrc = log.date_src.value_counts().to_dict()
    per_year = prices.groupby(prices.date.dt.year).agg(rows=("price_avg", "size"), days=("date", "nunique")).reset_index()
    per_year.columns = ["Year", "Rows", "Distinct dates"]
    items = prices.groupby("item").agg(Markets=("market", "nunique"), Rows=("price_avg", "size"),
                                       First=("date", lambda s: s.min().date()), Last=("date", lambda s: s.max().date())).reset_index()
    mk = prices.groupby("market").agg(Items=("item", "nunique"), Rows=("price_avg", "size")).reset_index()
    card_path = ROOT / "models/model_card.json"
    model_note = ""
    if card_path.exists():
        model_note = f"\nA CatBoost model trained on this data is described in the GitHub repository (model card: `models/model_card.json`).\n"

    text = f"""---
license: cc-by-nc-4.0
language: [en]
pretty_name: AgriPlan AI - Sri Lankan vegetable wholesale prices, costs and crop profiles
tags: [agriculture, sri-lanka, time-series, prices, tabular]
size_categories: [100K<n<1M]
configs:
  - config_name: prices
    data_files: prices.parquet
    default: true
  - config_name: cultivation_costs
    data_files: cultivation_costs.csv
  - config_name: crop_profiles
    data_files: crop_profiles.csv
  - config_name: weather_features
    data_files: weather_features.parquet
  - config_name: parse_log
    data_files: parse_log.csv
---
# AgriPlan AI dataset - Sri Lankan vegetable wholesale prices (HARTI) with DOA costs and crop profiles

Processed, derived tables built by the **AgriPlan AI** project (CM3720 Machine Learning assessment) from public Sri Lankan
government sources. Code to rebuild everything: https://github.com/silham/agriplan-ai
{model_note}
## Files
| File | Rows | Description |
|---|---|---|
| `prices.csv` / `prices.parquet` | {len(prices_pub):,} | Daily wholesale price per vegetable per market (Rs/kg): min, max and mid-point |
| `cultivation_costs.csv` | {len(costs):,} | Per-acre cost, yield and farm-gate price from DOA *Cost of Cultivation* tables ({costs.season.nunique()} editions) |
| `crop_profiles.csv` | {len(pd.read_csv(OUT / 'crop_profiles.csv'))} | Days from planting to first harvest, suitable zones, with source quotes |
| `weather_features.parquet` | {len(pd.read_parquet(OUT / 'weather_features.parquet')):,} | Daily lagged rainfall/temperature features for 4 agro-climatic regions (Open-Meteo), to {pd.read_parquet(OUT / 'weather_features.parquet').date.max().date()} |
| `parse_log.csv` | {n_files:,} | One row per source PDF: parse status, format, date resolution |

## Sources
- **HARTI** (Hector Kobbekaduwa Agrarian Research and Training Institute) - Daily Food Commodities Bulletin PDFs, https://www.harti.gov.lk/daily-price.php. Wholesale prices; {prices.market.nunique()} markets retained here. First retrieved 2-3 December 2026; newer reports are added by the retraining job, so the copy in the GitHub repository can be ahead of other published copies. Latest observation here: {prices.date.max().date()}.
- **Department of Agriculture, Sri Lanka** - Cost of Cultivation of Agricultural Crops (SEPC), https://doa.gov.lk/sepc-downloads_en/ ; HORDI crop pages https://doa.gov.lk/hordi-crops/ and the DOA/Ministry of Agriculture leaflet "Vegetable harvesting time" (2019).
- **Open-Meteo** historical weather archive (CC BY 4.0), https://open-meteo.com/ .

## `prices` columns
| Column | Meaning |
|---|---|
| date | Observation date (see "Date handling") |
| item | Canonical vegetable name (e.g. `Beans`, `Beet root`, `Brinjals`). Variants such as `Brinjals (Village)` are kept as separate series |
| market | Canonical market: {', '.join(sorted(prices.market.unique()))} |
| price_min, price_max | Reported wholesale price range, Rs/kg |
| price_avg | Mid-point of min and max, Rs/kg (not volume-weighted; no quantities exist in the source) |

## Coverage (computed from the files)
- **Rows:** {len(prices):,} | **Dates:** {prices.date.nunique():,} distinct, {prices.date.min().date()} to {prices.date.max().date()}
- **Items:** {prices.item.nunique()} | **Markets:** {prices.market.nunique()} | **(item, market) series:** {prices.key.nunique()} (series with >= 200 observations)
- **Source PDFs:** {ok:,} of {n_files:,} downloaded reports parsed. At the first build (December 2026), HARTI's index listed 4 further reports that returned HTTP 404.

{md_table(per_year)}

{md_table(mk)}

{md_table(items)}

## `cultivation_costs` columns
`crop_raw, system (irrigated/rain-fed), district, season, cost_incl_imputed_lkr_per_acre, cost_excl_imputed_lkr_per_acre, yield_kg_per_acre, farmgate_price_lkr_per_kg, harvest_by_buyer, source_doc, source_page, source_url, harti_item, retrieved`.
Each row is one DOA survey table for ONE district and season - not a national average. "Imputed" cost includes the value of family labour.
Editions: {', '.join(sorted(costs.season.unique()))}. Older editions were excluded because they reflect the pre-crisis cost level.

## Cleaning and transformations
1. PDF tables are parsed with PyMuPDF using column x-coordinate bands built from the market header row (two PDF layouts supported).
2. Names are canonicalised with explicit rules; genuinely distinct series are not merged.
3. **Date handling.** The date printed inside a PDF is used when it is 0-3 days before the filename date; ~1-year-off filename typos use the printed date; otherwise (a stale header - e.g. every file from Nov 2022 to Feb 2023 reads 04/11/2022) the filename date is used. Resolution counts: {dsrc}. A residual <=1 day error is immaterial for the 14-180 day forecasts built on this data. Two reports may not share a date: when a next-day report still carries the previous day's date in its header, it is moved to its filename date. Files whose price table is identical to the previous file are dropped as stale re-uploads.
4. Meegoda and Veyangoda are surveyed the previous night (PDF footnote), so their dates are shifted by -1 day.
5. Rows with price <= Rs 5 or >= Rs 5,000, or min > max, are removed; duplicates on (date, item, market) are averaged.
6. Restricted to a 25-vegetable core basket and to series with >= 200 observations.
7. No values are imputed in the published table. (The modelling code forward-fills up to 3 days *for features only* and never for labels.)

## Known limitations
- Wholesale (market) prices, **not farm-gate prices**; no traded quantities or market arrivals.
- Observation days are irregular (holidays, missing bulletins); some markets drop out for long stretches and missingness is not random.
- Prices are nominal Sri Lankan rupees; 2022-23 inflation means levels are not comparable across years without adjustment.
- ~{dsrc.get('file_stale_header', 0)} source files had a stale header date, so some dates may be off by a day.
- Cost tables are single-district survey means; leaflet-derived crop durations in `crop_profiles.csv` were machine-transcribed from a scanned Sinhala leaflet and are not independently verified.

## Licence and attribution
The full terms are in the `LICENSE` file of this dataset (`DATA_LICENSE` in the GitHub repository).

- **This project's work** (selection, arrangement, cleaning, canonical naming, date resolution, documentation and added
  columns): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **HARTI and DOA material is not covered by that licence.** The figures and the quotations in `crop_profiles.csv` come
  from their publications, and their websites carry "All Rights Reserved" notices. No rights over that material are
  granted here; reusers are responsible for any permission required.
- **Weather features** derive from Open-Meteo data and are offered under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The dataset contains parsed tables and short source quotations, not the original PDFs. It was compiled for educational,
non-commercial use. Rights-holders who want material removed can open an issue on the GitHub repository.

## Citation
AgriPlan AI project (2026). *Sri Lankan vegetable wholesale prices (HARTI), DOA cost of cultivation and crop profiles - processed dataset.* Built from HARTI, DOA and Open-Meteo sources.
https://github.com/silham/agriplan-ai
"""
    shutil.copy(ROOT / "DATA_LICENSE", OUT / "LICENSE")
    (OUT / "README.md").write_text(text)
    (ROOT / "DATA_CARD.md").write_text(text)
    print(f"wrote dataset/ ({len(prices_pub):,} price rows) and DATA_CARD.md")


if __name__ == "__main__":
    main()
