---
license: other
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
| `prices.csv` / `prices.parquet` | 320,835 | Daily wholesale price per vegetable per market (Rs/kg): min, max and mid-point |
| `cultivation_costs.csv` | 95 | Per-acre cost, yield and farm-gate price from DOA *Cost of Cultivation* tables (5 editions) |
| `crop_profiles.csv` | 11 | Days from planting to first harvest, suitable zones, with source quotes |
| `weather_features.parquet` | 7,668 | Daily lagged rainfall/temperature features for 4 agro-climatic regions (Open-Meteo), to 2026-11-30 |
| `parse_log.csv` | 1,667 | One row per source PDF: parse status, format, date resolution |

## Sources
- **HARTI** (Hector Kobbekaduwa Agrarian Research and Training Institute) - Daily Food Commodities Bulletin PDFs, https://www.harti.gov.lk/daily-price.php. Wholesale prices; 10 markets retained here. Retrieved 2-3 December 2026.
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
- **Rows:** 320,835 | **Dates:** 1,703 distinct, 2022-01-02 to 2026-12-02
- **Items:** 30 | **Markets:** 10 | **(item, market) series:** 250 (series with >= 200 observations)
- **Source PDFs:** 1,667 of 1,667 downloaded reports parsed. HARTI's index listed 4 further reports that returned HTTP 404.

| Year | Rows | Distinct dates |
|---|---|---|
| 2022 | 59410 | 341 |
| 2023 | 60248 | 348 |
| 2024 | 67010 | 348 |
| 2025 | 69962 | 346 |
| 2026 | 64205 | 320 |

| market | Items | Rows |
|---|---|---|
| Bandarawela | 27 | 22565 |
| Dambulla | 30 | 41997 |
| Kandy | 30 | 43649 |
| Keppetipola | 17 | 23025 |
| Meegoda | 29 | 39221 |
| Norochchole | 19 | 20911 |
| Nuwaraeliya | 10 | 15366 |
| Peliyagoda | 29 | 41827 |
| Thambuththegama | 29 | 36225 |
| Veyangoda | 30 | 36049 |

| item | Markets | Rows | First | Last |
|---|---|---|---|---|
| Ash Plantains | 8 | 10879 | 2022-01-02 | 2026-12-02 |
| Beans | 9 | 12134 | 2022-01-02 | 2026-12-02 |
| Beet root | 7 | 9545 | 2022-01-03 | 2026-12-02 |
| Beet root (N'Eliya) | 7 | 8020 | 2022-01-03 | 2026-12-02 |
| Big Onion (Imported) | 8 | 10564 | 2022-01-02 | 2026-12-02 |
| Big Onion (Local) | 6 | 2021 | 2022-08-27 | 2026-12-02 |
| Bitter Gourd | 8 | 11291 | 2022-01-02 | 2026-12-02 |
| Brinjals | 9 | 13123 | 2022-01-02 | 2026-12-02 |
| Cabbage (Kandy) | 7 | 8749 | 2022-01-02 | 2026-12-02 |
| Cabbage (N'Eliya) | 9 | 8436 | 2022-01-02 | 2026-12-02 |
| Capsicum | 10 | 14242 | 2022-01-02 | 2026-12-02 |
| Carrot | 9 | 13105 | 2022-01-02 | 2026-12-02 |
| Cucumber | 9 | 12971 | 2022-01-02 | 2026-12-02 |
| Drumstick | 8 | 4148 | 2022-03-31 | 2026-11-16 |
| Green Chillies | 9 | 13278 | 2022-01-02 | 2026-12-02 |
| Knolkhol | 9 | 12287 | 2022-01-03 | 2026-12-02 |
| Ladies Fingers | 8 | 10694 | 2022-01-02 | 2026-12-02 |
| Leeks | 9 | 13113 | 2022-01-02 | 2026-12-02 |
| Lime | 8 | 10132 | 2022-01-02 | 2026-12-02 |
| Long Beans | 8 | 10646 | 2022-01-02 | 2026-12-02 |
| Luffa | 8 | 11131 | 2022-01-02 | 2026-12-02 |
| Manioc | 9 | 11824 | 2022-01-02 | 2026-12-02 |
| Potato (Imported) | 7 | 9214 | 2022-01-02 | 2026-12-02 |
| Potato (Nuwaraeliya) | 7 | 8663 | 2022-01-02 | 2026-12-02 |
| Potato (Welimada) | 8 | 6374 | 2022-01-03 | 2026-12-02 |
| Pumpkin | 9 | 12313 | 2022-01-02 | 2026-12-02 |
| Raddish | 10 | 14852 | 2022-01-02 | 2026-12-02 |
| Snake Gourd | 8 | 11319 | 2022-01-02 | 2026-12-02 |
| Sweet Potatoe | 9 | 12104 | 2022-01-02 | 2026-12-02 |
| Tomato | 10 | 13663 | 2022-01-02 | 2026-12-02 |

## `cultivation_costs` columns
`crop_raw, system (irrigated/rain-fed), district, season, cost_incl_imputed_lkr_per_acre, cost_excl_imputed_lkr_per_acre, yield_kg_per_acre, farmgate_price_lkr_per_kg, harvest_by_buyer, source_doc, source_page, source_url, harti_item, retrieved`.
Each row is one DOA survey table for ONE district and season - not a national average. "Imputed" cost includes the value of family labour.
Editions: 2023 Yala, 2023/24 Maha, 2024 Yala, 2024/25 Maha, 2025 Yala. Older editions were excluded because they reflect the pre-crisis cost level.

## Cleaning and transformations
1. PDF tables are parsed with PyMuPDF using column x-coordinate bands built from the market header row (two PDF layouts supported).
2. Names are canonicalised with explicit rules; genuinely distinct series are not merged.
3. **Date handling.** The date printed inside a PDF is used when it is 0-3 days before the filename date; ~1-year-off filename typos use the printed date; otherwise (a stale header - e.g. every file from Nov 2022 to Feb 2023 reads 04/11/2022) the filename date is used. Resolution counts: {'content': 1218, 'file_stale_header': 446, 'file': 2, 'content_year_fix': 1}. A residual <=1 day error is immaterial for the 14-180 day forecasts built on this data. Two reports may not share a date: when a next-day report still carries the previous day's date in its header, it is moved to its filename date. Files whose price table is identical to the previous file are dropped as stale re-uploads.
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
HARTI and DOA publish these documents publicly but do **not** state an open-data licence for redistribution of derived tables. This dataset contains only
derived, parsed numeric tables with attribution - not the original PDFs - and is shared for **educational, non-commercial use**. If you are a rights-holder
and want it removed, please open an issue on the GitHub repository. Weather features derive from Open-Meteo (CC BY 4.0).

## Citation
AgriPlan AI project (2026). *Sri Lankan vegetable wholesale prices (HARTI), DOA cost of cultivation and crop profiles - processed dataset.* Built from HARTI, DOA and Open-Meteo sources.
