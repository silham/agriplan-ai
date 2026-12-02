"""Leak-safe feature engineering and horizon-stacked training frame.

Decision date t = the last date a price was observed. Every feature at t uses data up to and including t
only (rolling windows are shifted where they would otherwise include information not yet known).
Target for horizon h: log P(t+h) - log P(t), defined only where the series is genuinely observed at both
t and t+h (labels are never forward-filled).

Ported/extended from the original notebook (cells 18-19), with the harvest-window changes:
  * target-date seasonality (sin/cos of day-of-year of t+h)
  * seasonal-naive feature: last year's change over the same calendar span, known at t.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .weather import MARKET_REGION, WX_COLS

FFILL_LIMIT = 3
HORIZONS = [14, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180]

PRICE_FEATS = [f"ret_{k}" for k in (1, 2, 3, 5, 7, 14, 21)] + [f"dev_{k}" for k in (7, 30, 90)] + [
    "zscore_30", "rollstd_14", "rollstd_60", "hl_spread", "hl_spread_7", "staleness",
    "mkt_spread", "mkt_spread_d14", "hub_dambulla_7", "hub_peliyagoda_7", "nat_ret_7", "nat_ret_30",
    "dev_365",
]
TARGET_FEATS = ["h", "tgt_sin1", "tgt_cos1", "tgt_sin2", "tgt_cos2", "orig_sin1", "orig_cos1", "seas_ret"]
CAT_FEATS = ["item", "market"]


@dataclass
class Panel:
    panel: pd.DataFrame      # one row per (date, key) origin
    logp: pd.DataFrame       # wide log price, forward-filled <= FFILL_LIMIT (features only)
    logp_seas: pd.DataFrame  # wide log price forward-filled <= 7 days, for the seasonal lookback
    obs: pd.DataFrame        # wide boolean: genuinely observed


def build_panel(df: pd.DataFrame, wxf: pd.DataFrame | None = None) -> Panel:
    """df: tidy prices (date, item, market, key, price_min, price_max, price_avg)."""
    piv = df.pivot_table(index="date", columns="key", values="price_avg", aggfunc="mean")
    pmin = df.pivot_table(index="date", columns="key", values="price_min", aggfunc="mean")
    pmax = df.pivot_table(index="date", columns="key", values="price_max", aggfunc="mean")
    full = pd.date_range(piv.index.min(), piv.index.max(), freq="D")
    piv, pmin, pmax = piv.reindex(full), pmin.reindex(full), pmax.reindex(full)

    obs = piv.notna()
    px = piv.ffill(limit=FFILL_LIMIT)
    logp = np.log(px)
    logp_seas = np.log(piv.ffill(limit=7))

    ar = np.arange(len(px))[:, None]
    last = pd.DataFrame(np.where(obs.values, ar, np.nan), index=px.index, columns=px.columns).ffill()
    stale = pd.DataFrame(ar - last.values, index=px.index, columns=px.columns)

    item_of = {c: c.split("|")[0] for c in logp.columns}
    mkt_of = {c: c.split("|")[1] for c in logp.columns}

    F = {}
    for k in (1, 2, 3, 5, 7, 14, 21):
        F[f"ret_{k}"] = logp.diff(k)
    for k in (7, 30, 90):
        F[f"dev_{k}"] = logp - logp.rolling(k, min_periods=max(3, k // 3)).mean().shift(1)
    sd30 = logp.rolling(30, min_periods=10).std().shift(1)
    F["zscore_30"] = F["dev_30"] / sd30.replace(0, np.nan)
    F["rollstd_14"] = logp.diff(1).rolling(14, min_periods=5).std().shift(1)
    F["rollstd_60"] = logp.diff(1).rolling(60, min_periods=20).std().shift(1)
    spread = ((pmax - pmin) / px).replace([np.inf, -np.inf], np.nan)
    F["hl_spread"] = spread
    F["hl_spread_7"] = spread.rolling(7, min_periods=3).mean().shift(1)
    F["staleness"] = stale
    # deviation from the 1-year rolling mean: where the price sits in its annual cycle (long-horizon mean reversion)
    F["dev_365"] = logp_seas - logp_seas.rolling(365, min_periods=120).mean().shift(1)

    item_med = logp.T.groupby(item_of).median().T
    im = item_med.reindex(columns=[item_of[c] for c in logp.columns])
    im.columns = logp.columns
    F["mkt_spread"] = logp - im
    F["mkt_spread_d14"] = (logp - im) - (logp - im).rolling(14, min_periods=5).mean().shift(1)

    def hub_ret(hub, k):
        cols = [c for c in logp.columns if c.endswith("|" + hub)]
        if not cols:
            return pd.DataFrame(np.nan, index=logp.index, columns=logp.columns)
        sub = logp[cols].copy()
        sub.columns = [c.split("|")[0] for c in cols]
        r = sub.diff(k).reindex(columns=[item_of[c] for c in logp.columns])
        r.columns = logp.columns
        return r

    F["hub_dambulla_7"] = hub_ret("Dambulla", 7)
    F["hub_peliyagoda_7"] = hub_ret("Peliyagoda", 7)

    nat = pd.DataFrame(index=logp.index)
    for k in (7, 30):
        nat[f"nat_ret_{k}"] = logp.diff(k).median(axis=1)
    nat = nat.shift(1)   # lagged: the national index must not peek at t

    panel = pd.DataFrame({n: f.stack(future_stack=True) for n, f in F.items()})
    panel.index.names = ["date", "key"]
    panel = panel.reset_index()
    mi = pd.MultiIndex.from_frame(panel[["date", "key"]])
    panel["price_t"] = px.stack(future_stack=True).reindex(mi).values
    panel["obs_t"] = obs.stack(future_stack=True).reindex(mi).fillna(False).values
    panel["item"] = panel.key.map(item_of)
    panel["market"] = panel.key.map(mkt_of)
    panel = panel[panel.obs_t & (panel.staleness <= FFILL_LIMIT)].copy()
    panel = panel.merge(nat.reset_index().rename(columns={"index": "date"}), on="date", how="left")
    doy = panel.date.dt.day_of_year.values
    panel["orig_sin1"] = np.sin(2 * np.pi * doy / 365.25)
    panel["orig_cos1"] = np.cos(2 * np.pi * doy / 365.25)
    if wxf is not None:
        # weather archives lag prices by a day or two: carry the last weather row forward (<=5 days) per region so the
        # newest origin rows (the ones the app predicts from) are not missing weather
        end = panel.date.max()
        ext = []
        for reg, g in wxf.groupby("region"):
            g = g.set_index("date").sort_index()
            g = g.reindex(pd.date_range(g.index.min(), max(end, g.index.max()), freq="D")).ffill(limit=5)
            g["region"] = reg
            ext.append(g.rename_axis("date").reset_index())
        wxf = pd.concat(ext, ignore_index=True)
        panel["region"] = panel.market.map(MARKET_REGION)
        panel = panel.merge(wxf, on=["date", "region"], how="left")
        panel = panel.drop(columns="region")
    return Panel(panel.reset_index(drop=True), logp, logp_seas, obs)


def seasonal_ret(pn: Panel, rows: pd.DataFrame, h: int) -> np.ndarray:
    """Last year's log change over the same span [t-365, t-365+h]; known at t because h < 365."""
    lp = pn.logp_seas
    a = lp.shift(365 - h)   # value at t+h-365
    b = lp.shift(365)       # value at t-365
    diff = (a - b)
    ix_d = lp.index.get_indexer(rows.date)
    ix_k = lp.columns.get_indexer(rows.key)
    return diff.values[ix_d, ix_k]


def stack_horizons(pn: Panel, horizons=HORIZONS, origin_step: int = 3, with_labels: bool = True) -> pd.DataFrame:
    """Cross the origin panel with horizons. Rows: (date, key, h) with target features and (optionally) label y."""
    base = pn.panel
    if origin_step > 1:
        base = base[(base.date.dt.day_of_year % origin_step) == 0]
    lp, obs = pn.logp, pn.obs
    ix_k = lp.columns.get_indexer(base.key)
    out = []
    for h in horizons:
        r = base.copy()
        r["h"] = h
        r["target_date"] = r.date + pd.Timedelta(days=h)
        tdoy = r.target_date.dt.day_of_year.values
        for k in (1, 2):
            r[f"tgt_sin{k}"] = np.sin(2 * np.pi * k * tdoy / 365.25)
            r[f"tgt_cos{k}"] = np.cos(2 * np.pi * k * tdoy / 365.25)
        r["seas_ret"] = seasonal_ret(pn, r, h)
        if with_labels:
            ix_d = lp.index.get_indexer(r.date)
            ix_t = lp.index.get_indexer(r.target_date)
            ok = ix_t >= 0
            y = np.full(len(r), np.nan)
            both = ok & obs.values[ix_d.clip(0), ix_k] & obs.values[ix_t.clip(0), ix_k]
            y[both] = lp.values[ix_t[both], ix_k[both]] - lp.values[ix_d[both], ix_k[both]]
            r["y"] = y
        out.append(r)
    res = pd.concat(out, ignore_index=True)
    if with_labels:
        res = res.dropna(subset=["y"]).reset_index(drop=True)
    return res


def feature_columns(use_weather: bool = False) -> list[str]:
    cols = PRICE_FEATS + TARGET_FEATS + CAT_FEATS
    if use_weather:
        cols = cols + WX_COLS
    return cols
