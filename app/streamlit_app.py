"""AgriPlan AI - harvest-time price forecasts and crop recommendations for Sri Lankan vegetable farmers."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _release_fingerprint() -> str:
    """Changes whenever the package code, model, price data or crop configuration changes."""
    h = hashlib.sha1()
    for path in [*sorted((ROOT / "src/agriplan").glob("*.py")), ROOT / "models/model_card.json", ROOT / "models/registry.json",
                 ROOT / "data/processed/prices.parquet", ROOT / "configs/crop_profiles.csv"]:
        if path.exists():
            h.update(path.read_bytes())
    return h.hexdigest()


# A redeploy (e.g. Streamlit Community Cloud after a git push) can rerun this script while the previously imported package
# and cached model stay in memory. Drop stale modules so new app code never runs against old code, an old model or old data.
RELEASE = _release_fingerprint()
if getattr(sys, "_agriplan_release", None) != RELEASE:
    for name in [m for m in sys.modules if m == "agriplan" or m.startswith("agriplan.")]:
        del sys.modules[name]
    sys._agriplan_release = RELEASE

from agriplan import profit as P  # noqa: E402
from agriplan import recommend as R  # noqa: E402
from agriplan.forecast import ForecastUnavailable  # noqa: E402

st.set_page_config(page_title="AgriPlan AI", page_icon="🌱", layout="wide")

GREEN, RED, GREY = "#2e7d32", "#c62828", "#607d8b"


@st.cache_resource(show_spinner="Loading model and price history...")
def load_service(release: str):
    """`release` is the cache key: a new model or new code builds a new service."""
    from agriplan.services import RecommendationService
    return RecommendationService(ROOT)


def lkr(x, d=0):
    return f"Rs {x:,.{d}f}"


def tag(source: str) -> str:
    s = source.lower()
    if "farmer" in s:
        return "🧑‍🌾 farmer-entered"
    if s.startswith("estimated") or "assumption" in s:
        return "🟠 estimated/assumption"
    return "🟢 sourced"


# ------------------------------------------------------------------------------------------------ boot
st.title("🌱 AgriPlan AI")
st.caption("What should I plant now, given the price I am likely to get when it is ready to harvest? "
           "Decision support for Sri Lankan vegetable farmers - not a guarantee of price or profit.")

try:
    svc = load_service(RELEASE)
except Exception as exc:  # model artifact / data missing
    st.error("The forecasting model or data could not be loaded, so no recommendations can be shown.")
    st.exception(exc)
    st.stop()

card = svc.fc.card
last_date = svc.fc.data_last_date
districts = sorted(svc.zones.district.tolist())
age_days = (pd.Timestamp.today().normalize() - last_date).days
if age_days > 30:
    st.warning(f"The price data was last updated {last_date:%d %b %Y} ({age_days} days ago). Forecasts are measured from that "
               "date and may be out of date - treat them with extra caution.")

# ------------------------------------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Farmer profile")
    district = st.selectbox("District", districts, index=districts.index("Kandy") if "Kandy" in districts else 0)
    land = st.number_input("Land available (acres)", min_value=0.1, max_value=500.0, value=2.0, step=0.5)
    planting = st.date_input("Intended planting date", value=(last_date + pd.Timedelta(days=14)).date(),
                             min_value=last_date.date(), max_value=(last_date + pd.Timedelta(days=120)).date(),
                             help="Must be on or after the latest price data. Harvest windows are limited to the "
                                  f"{svc.fc.hmin}-{svc.fc.hmax} day horizons the model was validated for.")
    water = st.radio("Water availability", ["irrigated", "limited", "rain-fed"], horizontal=True,
                     help="DOA reports costs for irrigated or fully rain-fed cultivation. 'Limited' is treated "
                          "conservatively as rain-fed, so only crops with a DOA rain-fed table are offered.")
    budget = st.number_input("Cultivation budget (Rs)", min_value=0, value=1_500_000, step=100_000)
    risk = st.selectbox("Risk preference", ["balanced", "conservative", "aggressive"],
                        help="Conservative penalises profit variability more when ranking crops.")
    transport = st.number_input("Transport + selling cost to market (Rs/kg)", min_value=0.0, value=R.DEFAULT_TRANSPORT_LKR_PER_KG,
                                step=1.0, help="Placeholder assumption - please enter your own figure.")
    all_markets = sorted(set(m for it in svc.fc.items() for m in svc.fc.markets_for(it)))
    pref = st.multiselect("Preferred markets (optional)", all_markets, help="Leave empty to consider all markets.")
    with st.expander("Optional: use your own yield / cost"):
        crops = svc.profiles["item"].tolist()
        base = pd.DataFrame({"crop": crops, "yield_kg_per_acre": [None] * len(crops), "cost_lkr_per_acre": [None] * len(crops)})
        edited = st.data_editor(base, hide_index=True, disabled=["crop"], width="stretch",
                                column_config={"yield_kg_per_acre": st.column_config.NumberColumn(min_value=0),
                                               "cost_lkr_per_acre": st.column_config.NumberColumn(min_value=0)})
    st.caption("Wholesale prices are not farm-gate prices. Actual receipts vary with transport, commission, quality and bargaining.")

overrides = {}
for r in edited.itertuples():
    y = None if pd.isna(r.yield_kg_per_acre) else float(r.yield_kg_per_acre)
    c = None if pd.isna(r.cost_lkr_per_acre) else float(r.cost_lkr_per_acre)
    if y is not None or c is not None:
        overrides[r.crop] = {"yield": y, "cost": c}

try:
    profile = R.FarmerProfile(district, land, pd.Timestamp(planting), water, float(budget), risk,
                              preferred_markets=pref, transport_lkr_per_kg=float(transport), overrides=overrides)
    ranked, excluded = svc.recommend(profile)
except ValueError as exc:
    st.error(f"Please check your inputs: {exc}")
    st.stop()

tab_rec, tab_fc, tab_profit, tab_about = st.tabs(["Crop recommendations", "Price forecasts", "Profitability", "About & transparency"])

def segments(hist: pd.DataFrame, max_days: int = 14) -> list[pd.DataFrame]:
    """Split a price history at long gaps, so the chart never joins or shades across months with no observations."""
    hist = hist.sort_values("date")
    return [g for _, g in hist.groupby((hist.date.diff().dt.days > max_days).cumsum())]


def show_reliability(crop):
    """Measured track record for one crop, so a wide-looking or narrow-looking range is not taken at face value."""
    rel = svc.reliability.get(crop)
    if not rel:
        st.caption("No held-out track record is available for this crop.")
        return
    text = (f"Track record on the held-out year: the actual {crop} price fell inside the P10-P90 range "
            f"**{rel['coverage']:.0%}** of the time (target 80%).")
    problems = []
    if rel["coverage"] < 0.70:
        problems.append("The range has been **too narrow** for this crop: treat it, and the chance of a loss, as optimistic.")
    if rel["skill_vs_persistence"] < 0:
        problems.append("The median forecast was **less accurate than assuming today's price** stays unchanged.")
    if problems:
        st.warning(" ".join([text, *problems]))
    else:
        st.caption(text)


# ------------------------------------------------------------------------------------------------ recommendations
with tab_rec:
    st.subheader(f"Ranked options for {district} - planting {planting:%d %b %Y}")
    st.caption(f"Ranked by expected profit minus a risk penalty ({risk}). Prices are forecast **wholesale** prices (Rs/kg) "
               f"for the harvest window; model data last updated **{last_date:%d %b %Y}**.")
    if ranked.empty:
        st.warning("No crop could be recommended for these inputs. See the reasons below - we never show a "
                   "recommendation without a forecast.")
    for i, r in ranked.iterrows():
        with st.container(border=True):
            h1, h2 = st.columns([3, 2])
            h1.markdown(f"### #{i + 1} {r['item']}  \n<small>priced across **{r['market']}** (best: {r['best_market']}) · duration {r['duration_days']}</small>",
                        unsafe_allow_html=True)
            h2.markdown(f"**Harvest window:** {r['harvest_start']:%d %b} - {r['harvest_end']:%d %b %Y}")
            c = st.columns([1, 1.15, 1.15, 1.1])
            c[0].metric("Forecast median price", f"{lkr(r['q50'])}/kg", f"{r['q50'] / r['last_price'] - 1:+.0%} vs latest",
                        help="Wholesale price expected during the harvest window.")
            cov = r["forecast"].coverage
            c[1].metric("P10-P90 range (Rs/kg)", f"{r['q10']:,.0f}-{r['q90']:,.0f}",
                        help=f"Held-out test: for forecasts at this horizon the actual wholesale price fell inside such a range "
                             f"{cov:.0%} of the time (nominal 80%)." if cov == cov else None)
            c[2].metric("Expected profit / acre", lkr(r["profit_per_acre_mean"]),
                        help="Simulated mean net profit per acre after production, transport and selling costs.")
            c[3].metric("Downside (P10 profit / acre)", lkr(r["profit_per_acre_p10"]), f"{r['prob_loss']:.0%} chance of a loss",
                        delta_color="off", delta_arrow="off")
            st.caption(f"With {r['planted_acres']:.1f} acres: investment ≈ {lkr(r['investment'])}, expected profit ≈ {lkr(r['total_profit_mean'])}.")
            show_reliability(r["item"])
            with st.expander("Why this crop? data sources and caveats"):
                for line in r["reasons"]:
                    st.markdown(f"- {line}")
                st.markdown(f"- Yield: {tag(r['yield_source'])} - {r['yield_source']}")
                st.markdown(f"- Cost: {tag(r['cost_source'])} - {r['cost_source']}")
                st.markdown(f"- Wholesale→farm-gate ratio {r['farmgate_ratio']:.2f}: {tag(r['ratio_source'])} - {r['ratio_source']}")
                st.markdown(f"- Crop duration: {r['duration_source']} ({r['verification']}).")
                st.markdown("- Forecast reliability: see *About & transparency* for validation results. Long-horizon forecasts are uncertain; "
                            "the range matters more than the median.")
    if not excluded.empty:
        with st.expander(f"Crops not recommended ({len(excluded)}) and why"):
            st.dataframe(excluded.rename(columns={"item": "Crop", "reason": "Reason"}), hide_index=True, width="stretch")

# ------------------------------------------------------------------------------------------------ forecasts
with tab_fc:
    st.subheader("Price history and harvest-window forecast")
    options = ranked["item"].tolist() or svc.profiles["item"].tolist()
    crop = st.selectbox("Crop", options, key="fc_crop")
    prow = svc.profiles[svc.profiles["item"] == crop]
    if prow.empty:
        st.info("Forecast shown for the recommendation window only for crops with a duration profile.")
    else:
        hs, he = R.harvest_window(pd.Timestamp(planting), prow.iloc[0])
        fcs = []
        series_names = R.series_for(crop)
        for series in series_names:
            for mk in svc.fc.markets_for(series):
                try:
                    fcs.append(svc.fc.predict_harvest_price(series, mk, hs, he))
                except ForecastUnavailable as e:
                    st.caption(f"{series}, {mk}: {e}")
        if not fcs:
            st.warning("No forecast is available for this crop and planting date (see reasons above).")
        else:
            def label(x):
                return x.market if len(series_names) == 1 else f"{x.market} - {x.item}"

            choice = st.selectbox("Market", [label(x) for x in fcs], key="fc_mkt")
            f = next(x for x in fcs if label(x) == choice)
            fig = go.Figure()
            for i, hist in enumerate(segments(svc.fc.history(f.item, f.market))):
                first = i == 0
                fig.add_trace(go.Scatter(x=hist.date, y=hist.price_max, mode="lines", line=dict(width=0), showlegend=False,
                                         hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=hist.date, y=hist.price_min, mode="lines", fill="tonexty",
                                         fillcolor="rgba(96,125,139,.20)", line=dict(width=0), name="Observed min-max range",
                                         legendgroup="range", showlegend=first, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=hist.date, y=hist.price_avg, mode="lines", line=dict(color=GREY),
                                         name="Observed (wholesale mid)", legendgroup="mid", showlegend=first))
            cv = f.curve
            fig.add_trace(go.Scatter(x=cv.date, y=cv.q90, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=cv.date, y=cv.q10, mode="lines", fill="tonexty", fillcolor="rgba(46,125,50,.25)", line=dict(width=0),
                                     name="Forecast P10-P90"))
            fig.add_trace(go.Scatter(x=cv.date, y=cv.q50, mode="lines+markers", line=dict(color=GREEN), name="Forecast median (P50)"))
            fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Wholesale price (Rs/kg)",
                              legend=dict(orientation="h", y=1.1), hovermode="x unified")
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Latest observed: {f.last_obs_date:%d %b %Y} at {lkr(f.last_price)}/kg. Forecast horizon "
                       f"{f.horizon_min}-{f.horizon_max} days after the last observation.")
            comp = pd.DataFrame([{"Market": label(x), "P10 (Rs/kg)": x.q10, "Median (Rs/kg)": x.q50, "P90 (Rs/kg)": x.q90,
                                  "Latest (Rs/kg)": x.last_price} for x in fcs]).sort_values("Median (Rs/kg)", ascending=False)
            show_reliability(crop)
            st.markdown("**Market comparison for the harvest window**")
            st.dataframe(comp.round(1), hide_index=True, width="stretch")
            season = svc.fc.prices[svc.fc.prices.item.isin(series_names)].copy()
            season["month"] = season.date.dt.month
            ms = season.groupby("month").price_avg.mean().reindex(range(1, 13))
            rel = (ms / ms.mean() - 1) * 100
            bar = go.Figure(go.Bar(x=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], y=rel.values,
                                   marker_color=[RED if v > 0 else GREEN for v in rel.fillna(0)]))
            bar.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="% vs annual mean",
                              title="Seasonal context: average price by month (all markets, 2022 onward; levels include inflation)")
            st.plotly_chart(bar, width="stretch")

# ------------------------------------------------------------------------------------------------ profitability
with tab_profit:
    st.subheader("Profitability analysis (editable)")
    if ranked.empty:
        st.info("No eligible crops to analyse.")
    else:
        crop = st.selectbox("Crop", ranked["item"].tolist(), key="pf_crop")
        r = ranked[ranked["item"] == crop].iloc[0]
        a1, a2, a3 = st.columns(3)
        area = a1.number_input("Area planted (acres)", 0.1, 500.0, float(round(r["planted_acres"], 2)), 0.1)
        yld = a2.number_input("Expected yield (kg/acre)", 0.0, 100000.0, float(r["yield_kg_per_acre"]), 100.0)
        cost = a3.number_input("Production cost (Rs/acre)", 0.0, 10_000_000.0, float(r["cost_lkr_per_acre"]), 10_000.0)
        b1, b2, b3 = st.columns(3)
        ratio = b1.number_input("Farm-gate / wholesale price ratio", 0.1, 1.5, float(round(r["farmgate_ratio"], 2)), 0.05,
                                help="Share of the wholesale price the farmer actually receives.")
        trans = b2.number_input("Transport + selling (Rs/kg)", 0.0, 500.0, float(transport), 1.0)
        mkt_frac = b3.slider("Marketable share of harvest", 0.5, 1.0, 1.0, 0.05, help="Allows for post-harvest losses and rejects.")
        sc = {"Low price (P10)": r["q10"], "Median price (P50)": r["q50"], "High price (P90)": r["q90"]}
        rows = []
        for name, price in sc.items():
            pb = P.estimate_profit(area, yld, price, cost, trans, 0.0, ratio, mkt_frac)
            rows.append({"Scenario": name, "Wholesale price (Rs/kg)": price, "Farm-gate price (Rs/kg)": pb.farmgate_price_lkr_per_kg,
                         "Revenue (Rs)": pb.revenue_lkr, "Production cost (Rs)": pb.production_cost_lkr,
                         "Transport/selling (Rs)": pb.transport_cost_lkr + pb.other_selling_cost_lkr,
                         "Net profit (Rs)": pb.net_profit_lkr, "Net profit per acre (Rs/acre)": pb.net_profit_per_acre_lkr})
        st.dataframe(pd.DataFrame(rows).round(0), hide_index=True, width="stretch")
        sim = P.simulate_profit_per_acre(r["q10"], r["q50"], r["q90"], yld, cost, trans, 0.0, ratio, mkt_frac)
        m = st.columns(4)
        m[0].metric("Expected profit / acre", lkr(sim["mean"]))
        m[1].metric("P10 profit / acre", lkr(sim["p10"]))
        m[2].metric("Average of worst 10% (CVaR)", lkr(sim["cvar10"]))
        m[3].metric("Chance of loss", f"{sim['prob_loss']:.0%}")
        st.caption("Simulation: price from the forecast P10/P50/P90 (two-piece lognormal) × yield (lognormal, CV from DOA "
                   "yield variation); price and yield assumed independent. This is a scenario tool, not a prediction of your result.")
        src = pd.DataFrame([
            {"Input": "Expected yield", "Value": f"{r['yield_kg_per_acre']:,.0f} kg/acre", "Source": r["yield_source"], "Type": tag(r["yield_source"])},
            {"Input": "Production cost", "Value": f"{r['cost_lkr_per_acre']:,.0f} Rs/acre", "Source": r["cost_source"], "Type": tag(r["cost_source"])},
            {"Input": "Farm-gate ratio", "Value": f"{r['farmgate_ratio']:.2f}", "Source": r["ratio_source"], "Type": tag(r["ratio_source"])},
            {"Input": "Transport + selling", "Value": f"{transport:.0f} Rs/kg", "Source": "Placeholder assumption - farmer to edit", "Type": "🟠 estimated/assumption"},
        ])
        st.markdown("**Where each input comes from** (values above were the defaults; edits are yours)")
        st.dataframe(src, hide_index=True, width="stretch")

# ------------------------------------------------------------------------------------------------ about
with tab_about:
    st.subheader("About, validation and limitations")
    ov = pd.DataFrame(card["holdout_overall"]).set_index("model")
    cov = pd.DataFrame(card["holdout_interval_calibrated_coverage"]).set_index("bucket")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Price data last updated", f"{last_date:%d %b %Y}")
    c2.metric("Model version", card.get("version", "v1"))
    c3.metric("Forecast horizon trained", f"{svc.fc.hmin}-{svc.fc.hmax} days")
    c4.metric("P10-P90 holdout coverage", f"{cov.loc['ALL', 'coverage']:.0%}",
              help="Share of held-out actual prices that fell inside the (conformally calibrated) P10-P90 range.")
    versions = json.loads((ROOT / "models/registry.json").read_text())["versions"]
    st.caption(f"Trained {card['trained_at'][:10]} on prices to {card['data_last_date']} (code {card['git_commit']}). "
               f"{len(versions)} model version(s) recorded in `models/registry.json`. A weekly job fetches new reports, "
               "retrains and keeps the new model only if it passes a quality gate.")
    if recent := card.get("refresh_evaluation"):
        st.info(f"The current model is a retrain on newer data. The held-out tables below were measured on the original "
                f"model (v1). The retraining gate's own recent check ({recent['type']}): error "
                f"**{recent['skill_vs_persistence']:+.1%}** better than assuming today's price, "
                f"**{recent['p10_p90_coverage']:.0%}** of prices inside P10-P90. Recent forecasts have been much weaker "
                "than the held-out year as a whole.")
    overall = cov.loc["ALL", "coverage"]
    if 0.75 <= overall <= 0.85:
        verdict = "so it can be read as an approximate 80% range - not a guarantee"
    elif overall < 0.75:
        verdict = "which is LOWER than the nominal 80%: treat the range as optimistic (too narrow)"
    else:
        verdict = "which is HIGHER than the nominal 80%: the range is conservative (wider than needed)"
    st.markdown(
        f"""
**What the numbers mean.** The model forecasts the *wholesale* price (HARTI, Rs/kg) at the harvest date, then converts it to an
estimated farm-gate price. The range shown is P10-P90 of the forecast, widened by a conformal calibration fitted on a separate
validation period. On the held-out period (origins from {card['holdout_start']}) it contained **{overall:.0%}** of actual
prices overall, {verdict}. Coverage differs by forecast horizon:""")
    st.dataframe(cov[["coverage", "mean_width_lkr", "n"]].rename(columns={"coverage": "Share of actual prices inside P10-P90",
                 "mean_width_lkr": "Mean range width (Rs/kg)", "n": "Test cases"}).round(2), width="stretch")
    st.markdown(
        f"""
**Held-out accuracy** (origins from {card['holdout_start']}; this period was not used for training choices or tuning):""")
    show = ov[["MAE", "RMSE", "sMAPE", "skill_vs_persistence", "skill_vs_seasonal_naive", "dir_acc"]].round(3)
    show.loc["Persistence", "dir_acc"] = float("nan")   # persistence predicts no change, so it has no direction
    st.dataframe(show, width="stretch")
    best = ov["MAE"].astype(float).idxmin()
    if best != "CatBoost (P50)":
        st.markdown(f"**{best}** had the lowest error on this test (MAE {ov.loc[best, 'MAE']:.1f} vs {ov.loc['CatBoost (P50)', 'MAE']:.1f} "
                    "Rs/kg for CatBoost). CatBoost is the deployed model because it was chosen in advance to produce the "
                    "P10/P50/P90 quantiles the profit simulation needs.")
    if svc.reliability:
        st.markdown("**Reliability differs a lot between crops** (held-out period):")
        rt = pd.DataFrame(svc.reliability).T.loc[lambda d: d.index.isin(svc.profiles["item"])]
        st.dataframe(rt.sort_values("coverage").round(2).rename(columns={"coverage": "Share inside P10-P90",
                     "skill_vs_persistence": "Skill vs today's price", "n": "Test cases"}), width="stretch")
    st.caption("Skill = 1 − MAE_model / MAE_baseline; positive means the model beats the baseline. Persistence = 'price stays "
               "where it is today'. Seasonal-naive = 'same price change as last year over the same dates'.")
    st.markdown(
        f"""
**Data & method.** HARTI daily wholesale prices ({svc.fc.prices.market.nunique()} markets, {svc.fc.prices.item.nunique()} vegetables) · Open-Meteo weather (used in model: **{card['use_weather']}**) ·
DOA *Cost of Cultivation* tables for yields, costs and farm-gate prices · DOA HORDI pages and harvest-time leaflet for crop
duration. One CatBoost multi-quantile model with forecast horizon as a feature, tuned with Optuna on a chronological validation
period, compared with persistence, seasonal-naive, Ridge and Random Forest baselines.

**Important limitations**
- Wholesale prices are **not** what a farmer receives; the farm-gate ratio is an estimate and transport is a placeholder.
- DOA cost/yield figures come from a few districts per crop and survey season; your own costs may differ. Edit them.
- Forecasts assume market behaviour is unaffected by many farmers following the same advice.
- No market-arrival or planted-area data exist in the sources used, so **oversupply is not modelled directly**.
- Leaflet-derived crop durations were machine-transcribed from a scanned DOA leaflet and are not independently verified.
- Decision support only: check against local agricultural-officer guidance before committing money.
""")
    with st.expander("Model card (raw)"):
        st.json({k: v for k, v in card.items() if k not in ("holdout_overall", "holdout_interval_calibrated_coverage")})
