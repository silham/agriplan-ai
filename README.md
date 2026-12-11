# 🌱 AgriPlan AI

**Harvest-time price forecasts and crop recommendations for Sri Lankan vegetable farmers.**
CM3720 Machine Learning continuous assessment - *Building and deploying an ML application using a Sri Lankan dataset*.

> Farmers tend to plant what is expensive **today**. But crops take 2-4 months to mature, and if many farmers react to the same
> price signal, harvest-time prices fall. AgriPlan AI asks a better question: *"If I plant this crop now, what wholesale price and
> profit might I get when it is ready to harvest?"*

| | |
|---|---|
| 🚀 **Live app** | https://agriplan.streamlit.app/ |
| 📦 **Dataset** | https://huggingface.co/datasets/shakildev001/agriplan-sri-lanka-vegetable-prices (copy in [`dataset/`](dataset/)) · [data card](DATA_CARD.md) |
| 💻 **Repository** | https://github.com/silham/agriplan-ai |

> **Free-tier note:** Streamlit Community Cloud puts idle apps to sleep. If the page shows "Wake up", click the button and wait ~30 s.

## What it does
A farmer enters district, land, planting date, water, budget and risk preference. The app returns crops **ranked by risk-adjusted
expected profit**, each with the harvest window, forecast wholesale price range (P10 / P50 / P90), expected profit per acre, a downside
scenario, the data source of every assumption (sourced / estimated / farmer-entered) and a plain-language explanation. All yields,
costs and ratios can be edited and the numbers recalculate. Crops that are unsuitable (zone, irrigation, budget) or have no valid forecast are
**excluded with a reason** - the app never invents a recommendation.

## Data
| Source | Used for |
|---|---|
| [HARTI](https://www.harti.gov.lk/daily-price.php) daily wholesale price PDFs (2022 → 2026) | forecasting target (Rs/kg, 10 markets) |
| [DOA Cost of Cultivation](https://doa.gov.lk/sepc-downloads_en/) tables (5 editions) | yield, production cost, farm-gate price |
| [DOA HORDI](https://doa.gov.lk/hordi-crops/) pages + DOA harvest-time leaflet | days from planting to harvest, suitable zones |
| [Open-Meteo](https://open-meteo.com/) archive | weather features (tested on validation; they did not help, so the final model does not use them) |

See [`DATA_CARD.md`](DATA_CARD.md) for counts, columns, cleaning steps and limitations (generated from the data by `scripts/export_dataset.py`).

**Licences:** the code is MIT ([`LICENSE`](LICENSE)). The data is not covered by MIT: this project's work on it is
CC BY-NC 4.0, and the underlying HARTI and DOA material stays with its publishers ([`DATA_LICENSE`](DATA_LICENSE)).

## Model
* **Target:** log price change from the last observed price to the harvest date; **horizon (14-180 days) is a feature**, so one model serves every crop duration.
* **Model:** CatBoost **multi-quantile** regressor (P10/P50/P90), categorical item/market, tuned with **Optuna** on a chronological validation period.
  Interval widths are calibrated with split-conformal (CQR) and **empirical coverage is reported on a held-out period** - the app never labels an interval "80%" unless it was measured.
* **Baselines:** persistence, seasonal-naive, Ridge, Random Forest. Skill = 1 − MAE_model / MAE_baseline (positive = better).
* **Leakage controls:** all features use data ≤ decision date; labels need real observations at both ends; train/val/test are purged so no label window crosses a split; shuffled-target check; unit tests perturb future prices and assert features do not change.

## Results
These are the results of the original tuned model (version v1, data to 2026-12-02). Later retrained versions are checked
by the gate described under [MLOps](#mlops); see `models/registry.json`.

Held-out period: forecast origins from 2025-12-01 (data to 2026-12-02), 133,183 test cases. Errors are in Rs/kg.

| Model | MAE | RMSE | sMAPE | Skill vs persistence | Skill vs seasonal-naive | Direction correct |
|---|---|---|---|---|---|---|
| Persistence | 112.3 | 185.7 | 41.5% | +0.0% | +17.4% | n/a |
| Seasonal-naive | 136.1 | 241.0 | 51.7% | -21.1% | +0.0% | 52.0% |
| Ridge | 88.4 | 146.7 | 34.4% | +21.4% | +35.1% | 70.7% |
| RandomForest | 84.9 | 138.2 | 33.4% | +24.4% | +37.6% | 71.2% |
| CatBoost (P50) | 88.3 | 146.7 | 34.6% | +21.4% | +35.1% | 69.6% |

* **Random Forest was the most accurate model.** The deployed CatBoost model beats both naive baselines but not Random Forest; it was chosen in advance because it produces the P10/P50/P90 quantiles that the profit simulation needs.
* **P10-P90 coverage** was 83.4% overall (target 80%), but differs by crop. Ranges were too narrow for: Tomato 49%, Beet root 61%, Cabbage 64%. The app shows each crop's figure.
* **Strategy backtest** (70 decision dates): choosing by forecast risk-adjusted profit gave a mean of Rs 1,195,279 per acre, against Rs 976,810 using today's price and Rs 743,366 for the highest current price. Read this with caution: it picked Capsicum 79% of the time, the dates overlap, it covers about one year, and it uses estimated farm-gate prices, not farm results.
* The holdout was scored twice (an early quick-settings run to test the pipeline, then the final run); no design choice was changed in between.

Full tables are in [`reports/`](reports/) and the in-app *About* tab.

## MLOps
A deliberately light pipeline, using GitHub Actions and files in this repository.

```mermaid
flowchart LR
  push[Push or pull request] --> ci[CI: tests + data and model checks]
  cron[Mondays, or Run workflow] --> fetch[Fetch new HARTI reports]
  fetch --> validate[Validate price table]
  validate --> train[Retrain with tuned settings]
  train --> gate{Quality gate}
  gate -- pass --> publish[Commit data + new model] --> app[App redeploys]
  gate -- fail --> keep[Commit data, keep old model, mark run failed] --> app
```

* **CI** (`.github/workflows/ci.yml`): `pytest`, then `python -m agriplan.validate`.
* **Retraining** (`.github/workflows/retrain.yml`): `update_data.py` (new PDFs only) → `retrain.py` → `export_dataset.py` → tests → commit.
* **Quality gate:** on harvest dates in the last 120 days, using a twin model trained only on data from before any scored forecast was made, the error must be at least **5% below** assuming today's price, P10-P90 coverage must be **70-92%**, every recommendable crop needs a recent series, and the saved model must load and give ordered, plausible quantiles.
* **Registry** (`models/registry.json`): every attempt with its data date, code commit, scores by horizon and status (`production`, `superseded`, `rejected`).
* **Roll back:** `git revert <retraining commit>` and push.
* **Run by hand:** `python scripts/update_data.py && python scripts/retrain.py` (add `--dry-run` to change nothing).

**Expect rejections.** The model's advantage over "the price stays the same" has fallen sharply: the original model scored
44% in late 2025 but about 4% for forecasts made from July 2026, and below zero on harvests from October 2026. When the gate
fails, prices are still updated and the last accepted model stays in production.

Not included: live forecast monitoring, drift detection, automatic re-tuning (`scripts/train.py` is run by hand) and
automatic Hugging Face upload, so the published dataset can lag the copy in `dataset/`.

## Run it
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-train.txt           # app-only: requirements.txt
streamlit run app/streamlit_app.py              # uses the committed model + processed data
```
### Rebuild everything from the sources
```bash
python scripts/fetch_harti.py --workers 3      # download + parse HARTI PDFs (slow; the site throttles bursts - keep workers low)
python scripts/build_costs.py                   # DOA cost-of-cultivation tables
python scripts/fetch_weather.py                 # Open-Meteo weather features
python scripts/train.py --trials 15             # full re-tune: features, baselines, Optuna, calibration, holdout evaluation, saves models/
python scripts/backtest.py                      # historical simulation of crop-choice strategies
python scripts/export_dataset.py                # dataset/ folder + DATA_CARD.md
pytest                                          # unit + leakage + app smoke tests
```
`notebooks/00_original_veg_price_prediction.ipynb` is the original exploratory notebook this project grew from (HARTI scraper/parser, Ridge on returns).

## Repository layout
```
app/streamlit_app.py      Streamlit UI (recommendations, forecasts, profitability, transparency)
src/agriplan/             harti.py doa_costs.py weather.py features.py models.py forecast.py profit.py recommend.py services.py
scripts/                  data building, training, backtest, dataset export
configs/                  crop_profiles.csv (sourced durations), district_zone.csv
data/processed/           parsed prices, DOA costs, weather features        models/  CatBoost artifact + model card
dataset/                  publishable dataset + data card                   reports/ metrics tables, backtest results
tests/                    parsers, leakage, profit maths, pipeline checks, app smoke test
.github/workflows/        CI and weekly retraining      data/interim/  parsed report rows (rebuilds prices without PDFs)
```

## Limitations (please read)
* HARTI prices are **wholesale**, not farm-gate. The farm-gate ratio is estimated from DOA vs HARTI prices and transport cost is a placeholder - edit them.
* DOA cost/yield tables are single-district survey means; your own costs differ. Leaflet-derived crop durations were machine-transcribed from a scanned Sinhala leaflet and are not independently verified.
* No market-arrival or planted-area data were available, so **oversupply is not modelled**; forecasts assume the market is unchanged by this tool's adoption.
* Long-horizon price forecasts are inherently uncertain; the range matters more than the median. This is decision support, not advice - verify with your local agriculture officer.

## Acknowledgements and citations
HARTI, the Department of Agriculture (SEPC, HORDI) and Open-Meteo for the data; CatBoost, Optuna, scikit-learn, pandas, PyMuPDF, Streamlit and Plotly.
The project grew from an original Colab notebook.
