"""Historical simulation of crop-choice strategies on the untouched holdout period.

At every decision date t (an origin date in the holdout) a farmer picks ONE crop and plants at t. The crop's
harvest is assumed at t + h*, h* = the trained horizon nearest to the middle of its stated planting-to-harvest range
plus a week. Profit/acre is computed with the same DOA yield, cost and farm-gate ratio for every strategy, so the
strategies differ ONLY in which crop they pick:
  A  highest CURRENT wholesale price (Rs/kg)                       - what a farmer sees today
  A2 highest profit if the price stays at today's level (persistence) - isolates the value of the forecast
  B  highest FORECAST harvest price (Rs/kg, P50)
  C  highest forecast risk-adjusted profit (P50 profit - lambda * spread)
  R  random crop (mean over all crops)   | EW equal-weight over all crops
Realised profit uses the ACTUAL wholesale price observed at t + h*. This is a historical simulation, NOT farm results:
wholesale != farm-gate, DOA cost/yield are the latest editions (a mild information look-ahead shared by all strategies),
prices are the national median over markets, and the farmer is assumed to be a price-taker.
Usage: python scripts/backtest.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agriplan import features as F  # noqa: E402
from agriplan import recommend as R  # noqa: E402
from agriplan import services as S  # noqa: E402

LAMBDA = 0.5          # 'balanced' risk preference
TRANSPORT = R.DEFAULT_TRANSPORT_LKR_PER_KG


def main():
    hp = pd.read_parquet(ROOT / "reports/holdout_predictions.parquet")
    prof = pd.read_csv(ROOT / "configs/crop_profiles.csv")
    costs = pd.read_csv(ROOT / "data/processed/cultivation_costs.csv")
    prices = pd.read_parquet(ROOT / "data/processed/prices.parquet")
    ratios = S.compute_farmgate_ratios(prices, costs)

    crops = {}
    for _, p in prof.iterrows():
        ref = R.cost_reference(costs, p["item"])
        if ref is None:
            continue
        r = ratios[ratios.item == p["item"]].ratio.clip(0.3, 1.2)
        ratio = float(r.median()) if len(r) else S.DEFAULT_RATIO
        hstar = min(F.HORIZONS, key=lambda h: abs(h - ((p.days_min + p.days_max) / 2 + 7)))
        crops[p["item"]] = dict(h=hstar, y=ref["yield_kg_per_acre"], c=ref["cost_lkr_per_acre"], ratio=ratio)
    print("crops:", {k: (v["h"], round(v["ratio"], 2)) for k, v in crops.items()})

    series_to_crop = {s: c for c in crops for s in R.series_for(c)}
    hp = hp.assign(item=hp["item"].astype(str).map(series_to_crop)).dropna(subset=["item"])
    nat = (hp.groupby(["date", "item", "h"])
             .agg(price_t=("price_t", "median"), q10=("q10", "median"), q50=("q50", "median"), q90=("q90", "median"),
                  y=("y", "median"), n=("y", "size")).reset_index())
    rows = []
    for item, v in crops.items():
        d = nat[(nat.item == item) & (nat.h == v["h"])].copy()
        d["crop"] = item
        d["realised_price"] = d.price_t * np.exp(d.y)
        pred = lambda ret: d.price_t * np.exp(ret)  # noqa: E731
        unit = lambda price: v["y"] * (price * v["ratio"] - TRANSPORT) - v["c"]  # noqa: E731
        d["profit_real"] = unit(d.realised_price)
        d["profit_persist"] = unit(d.price_t)
        d["profit_fc"] = unit(d.price_t * np.exp(d.q50))
        spread = unit(d.price_t * np.exp(d.q90)) - unit(d.price_t * np.exp(d.q10))
        d["profit_c_score"] = d.profit_fc - LAMBDA * spread / (2 * 1.2816)
        d["fc_price"] = d.price_t * np.exp(d.q50)
        rows.append(d)
    big = pd.concat(rows)
    # decision dates where >= 4 crops are evaluable
    cnt = big.groupby("date").crop.nunique()
    big = big[big.date.isin(cnt[cnt >= 4].index)]

    out, picks = {}, {}
    pick_col = {"A: highest current price": "price_t", "A2: highest profit at today's price": "profit_persist",
                "B: highest forecast price": "fc_price", "C: highest forecast risk-adjusted profit": "profit_c_score"}
    for name, col in pick_col.items():
        sel = big.loc[big.groupby("date")[col].idxmax()]
        out[name] = sel.profit_real.values
        picks[name] = sel.crop.value_counts(normalize=True).round(2).to_dict()
    out["EW: equal-weight all crops"] = big.groupby("date").profit_real.mean().values
    rng = np.random.default_rng(0)
    out["R: random crop"] = big.groupby("date").profit_real.apply(lambda s: s.sample(1, random_state=int(rng.integers(1e9))).iloc[0]).values

    tab = pd.DataFrame({k: {"mean_profit_per_acre": v.mean(), "median_profit_per_acre": np.median(v),
                            "worst_decile_(P10)": np.percentile(v, 10), "loss_frequency": (v < 0).mean(), "n_decisions": len(v)}
                        for k, v in out.items()}).T
    tab["improvement_vs_A"] = tab.mean_profit_per_acre - tab.loc["A: highest current price", "mean_profit_per_acre"]
    tab.to_csv(ROOT / "reports/backtest_strategies.csv")
    pd.set_option("display.width", 220)
    print(tab.round(2).to_string())
    pd.DataFrame(picks).fillna(0).to_csv(ROOT / "reports/backtest_pick_distribution.csv")
    print("\npick distribution:\n", pd.DataFrame(picks).fillna(0).to_string())
    # block bootstrap of C - A2 mean difference by decision date
    sel_c = big.loc[big.groupby("date")["profit_c_score"].idxmax()].set_index("date").profit_real
    sel_a2 = big.loc[big.groupby("date")["profit_persist"].idxmax()].set_index("date").profit_real
    diff = (sel_c - sel_a2.reindex(sel_c.index)).dropna().values
    bs = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
    print(f"\nC minus A2 mean profit/acre: {diff.mean():,.0f}  95% bootstrap CI [{np.percentile(bs, 2.5):,.0f}, {np.percentile(bs, 97.5):,.0f}] "
          f"(decision dates are autocorrelated, so this CI is optimistic)")


if __name__ == "__main__":
    main()
