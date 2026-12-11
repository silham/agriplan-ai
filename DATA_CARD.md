---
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

A CatBoost model trained on this data is described in the GitHub repository (model card: `models/model_card.json`).

## Files
| File | Rows | Description |
|---|---|---|
| `prices.csv` / `prices.parquet` | 321,245 | Daily wholesale price per vegetable per market (Rs/kg): min, max and mid-point |
| `cultivation_costs.csv` | 95 | Per-acre cost, yield and farm-gate price from DOA *Cost of Cultivation* tables (5 editions) |
| `crop_profiles.csv` | 11 | Days from planting to first harvest, suitable zones, with source quotes |
| `weather_features.parquet` | 7,668 | Daily lagged rainfall/temperature features for 4 agro-climatic regions (Open-Meteo), to 2026-11-30 |
| `parse_log.csv` | 1,669 | One row per source PDF: parse status, format, date resolution |

## Sources
- **HARTI** (Hector Kobbekaduwa Agrarian Research and Training Institute) - Daily Food Commodities Bulletin PDFs, https://www.harti.gov.lk/daily-price.php. Wholesale prices; 10 markets retained here. First retrieved 2-3 December 2026; newer reports are added by the retraining job, so the copy in the GitHub repository can be ahead of other published copies. Latest observation here: 2026-12-04.
- **Department of Agriculture, Sri Lanka** - Cost of Cultivation of Agricultural Crops (SEPC), https://doa.gov.lk/sepc-downloads_en/ ; HORDI crop pages https://doa.gov.lk/hordi-crops/ and the DOA/Ministry of Agriculture leaflet "Vegetable harvesting time" (2019).
- **Open-Meteo** historical weather archive (CC BY 4.0), https://open-meteo.com/ .

## `prices` columns
| Column | Meaning |
|---|---|
| date | Observation date (see "Date handling") |
| item | Canonical vegetable name (e.g. `Beans`, `Beet root`, `Brinjals`). Variants such as `Brinjals (Village)` are kept as separate series |
| market | Canonical market: Bandarawela, Dambulla, Kandy, Keppetipola, Meegoda, Norochchole, Nuwaraeliya, Peliyagoda, Thambuththegama, Veyangoda |
| price_min, price_max | Reported wholesale price range, Rs/kg |
| price_avg | Mid-point of min and max, Rs/kg (not volume-weighted; no quantities exist in the source) |

## Coverage (computed from the files)
- **Rows:** 321,245 | **Dates:** 1,705 distinct, 2022-01-02 to 2026-12-04
- **Items:** 30 | **Markets:** 10 | **(item, market) series:** 250 (series with >= 200 observations)
- **Source PDFs:** 1,669 of 1,669 downloaded reports parsed. At the first build (December 2026), HARTI's index listed 4 further reports that returned HTTP 404.

| Year | Rows | Distinct dates |
|---|---|---|
| 2022 | 59410 | 341 |
| 2023 | 60248 | 348 |
| 2024 | 67010 | 348 |
| 2025 | 69962 | 346 |
| 2026 | 64615 | 322 |

| market | Items | Rows |
|---|---|---|
| Bandarawela | 27 | 22613 |
| Dambulla | 30 | 42053 |
| Kandy | 30 | 43703 |
| Keppetipola | 17 | 23057 |
| Meegoda | 29 | 39273 |
| Norochchole | 19 | 20911 |
| Nuwaraeliya | 10 | 15386 |
| Peliyagoda | 29 | 41879 |
| Thambuththegama | 29 | 36271 |
| Veyangoda | 30 | 36099 |

| item | Markets | Rows | First | Last |
|---|---|---|---|---|
| Ash Plantains | 8 | 10893 | 2022-01-02 | 2026-12-04 |
| Beans | 9 | 12152 | 2022-01-02 | 2026-12-04 |
| Beet root | 7 | 9557 | 2022-01-03 | 2026-12-04 |
| Beet root (N'Eliya) | 7 | 8032 | 2022-01-03 | 2026-12-04 |
| Big Onion (Imported) | 8 | 10580 | 2022-01-02 | 2026-12-04 |
| Big Onion (Local) | 6 | 2023 | 2022-08-27 | 2026-12-04 |
| Bitter Gourd | 8 | 11305 | 2022-01-02 | 2026-12-04 |
| Brinjals | 9 | 13137 | 2022-01-02 | 2026-12-04 |
| Cabbage (Kandy) | 7 | 8757 | 2022-01-02 | 2026-12-04 |
| Cabbage (N'Eliya) | 9 | 8448 | 2022-01-02 | 2026-12-04 |
| Capsicum | 10 | 14260 | 2022-01-02 | 2026-12-04 |
| Carrot | 9 | 13123 | 2022-01-02 | 2026-12-04 |
| Cucumber | 9 | 12987 | 2022-01-02 | 2026-12-04 |
| Drumstick | 8 | 4148 | 2022-03-31 | 2026-11-16 |
| Green Chillies | 9 | 13294 | 2022-01-02 | 2026-12-04 |
| Knolkhol | 9 | 12303 | 2022-01-03 | 2026-12-04 |
| Ladies Fingers | 8 | 10708 | 2022-01-02 | 2026-12-04 |
| Leeks | 9 | 13131 | 2022-01-02 | 2026-12-04 |
| Lime | 8 | 10146 | 2022-01-02 | 2026-12-04 |
| Long Beans | 8 | 10660 | 2022-01-02 | 2026-12-04 |
| Luffa | 8 | 11145 | 2022-01-02 | 2026-12-04 |
| Manioc | 9 | 11838 | 2022-01-02 | 2026-12-04 |
| Potato (Imported) | 7 | 9228 | 2022-01-02 | 2026-12-04 |
| Potato (Nuwaraeliya) | 7 | 8675 | 2022-01-02 | 2026-12-04 |
| Potato (Welimada) | 8 | 6382 | 2022-01-03 | 2026-12-04 |
| Pumpkin | 9 | 12329 | 2022-01-02 | 2026-12-04 |
| Raddish | 10 | 14870 | 2022-01-02 | 2026-12-04 |
| Snake Gourd | 8 | 11333 | 2022-01-02 | 2026-12-04 |
| Sweet Potatoe | 9 | 12120 | 2022-01-02 | 2026-12-04 |
| Tomato | 10 | 13681 | 2022-01-02 | 2026-12-04 |

## `cultivation_costs` columns
`crop_raw, system (irrigated/rain-fed), district, season, cost_incl_imputed_lkr_per_acre, cost_excl_imputed_lkr_per_acre, yield_kg_per_acre, farmgate_price_lkr_per_kg, harvest_by_buyer, source_doc, source_page, source_url, harti_item, retrieved`.
Each row is one DOA survey table for ONE district and season - not a national average. "Imputed" cost includes the value of family labour.
Editions: 2023 Yala, 2023/24 Maha, 2024 Yala, 2024/25 Maha, 2025 Yala. Older editions were excluded because they reflect the pre-crisis cost level.

## Cleaning and transformations
1. PDF tables are parsed with PyMuPDF using column x-coordinate bands built from the market header row (two PDF layouts supported).
2. Names are canonicalised with explicit rules; genuinely distinct series are not merged.
3. **Date handling.** The date printed inside a PDF is used when it is 0-3 days before the filename date; ~1-year-off filename typos use the printed date; otherwise (a stale header - e.g. every file from Nov 2022 to Feb 2023 reads 04/11/2022) the filename date is used. Resolution counts: {'content': 1220, 'file_stale_header': 446, 'file': 2, 'content_year_fix': 1}. A residual <=1 day error is immaterial for the 14-180 day forecasts built on this data. Two reports may not share a date: when a next-day report still carries the previous day's date in its header, it is moved to its filename date. Files whose price table is identical to the previous file are dropped as stale re-uploads.
4. Meegoda and Veyangoda are surveyed the previous night (PDF footnote), so their dates are shifted by -1 day.
5. Rows with price <= Rs 5 or >= Rs 5,000, or min > max, are removed; duplicates on (date, item, market) are averaged.
6. Restricted to a 25-vegetable core basket and to series with >= 200 observations.
7. No values are imputed in the published table. (The modelling code forward-fills up to 3 days *for features only* and never for labels.)

## Known limitations
- Wholesale (market) prices, **not farm-gate prices**; no traded quantities or market arrivals.
- Observation days are irregular (holidays, missing bulletins); some markets drop out for long stretches and missingness is not random.
- Prices are nominal Sri Lankan rupees; 2022-23 inflation means levels are not comparable across years without adjustment.
- ~446 source files had a stale header date, so some dates may be off by a day.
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
