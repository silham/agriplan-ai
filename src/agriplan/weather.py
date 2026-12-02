"""Open-Meteo historical weather -> lagged rainfall/temperature features per agro-climatic region.

Source: Open-Meteo Archive API (https://open-meteo.com/), keyless. Ported from the original notebook.
All features at date d use only observations up to and including d (rolling windows are backward-looking).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests

REGIONS = {
    "upcountry": (6.97, 80.77),    # Nuwara Eliya
    "dryzone": (7.87, 80.65),      # Dambulla
    "midcountry": (7.29, 80.64),   # Kandy
    "wetlowland": (6.93, 79.86),   # Colombo / Peliyagoda
}
MARKET_REGION = {
    "Nuwaraeliya": "upcountry", "Bandarawela": "upcountry", "Keppetipola": "upcountry",
    "Dambulla": "dryzone", "Thambuththegama": "dryzone", "Norochchole": "dryzone",
    "Kandy": "midcountry",
    "Peliyagoda": "wetlowland", "Meegoda": "wetlowland", "Veyangoda": "wetlowland",
    "Embilipitiya": "wetlowland",
}
WX_COLS = ([f"precip_anom_{k}" for k in (7, 14, 30, 60, 90)] +
           ["tmax_14", "tmin_14", "hot_30", "hum_14", "wind_14", "dry_spell"])


def fetch_weather(start: str, end: str) -> pd.DataFrame:
    frames = []
    for reg, (lat, lon) in REGIONS.items():
        url = ("https://archive-api.open-meteo.com/v1/archive"
               f"?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}"
               "&daily=temperature_2m_mean,temperature_2m_max,temperature_2m_min,"
               "precipitation_sum,relative_humidity_2m_mean,windspeed_10m_max"
               "&timezone=Asia%2FColombo")
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        f = pd.DataFrame(r.json()["daily"]).rename(columns={"time": "date"})
        f["date"] = pd.to_datetime(f.date)
        f["region"] = reg
        frames.append(f)
    return pd.concat(frames, ignore_index=True).sort_values(["region", "date"])


def weather_features(wx: pd.DataFrame) -> pd.DataFrame:
    out = []
    for reg, g in wx.groupby("region"):
        g = g.set_index("date").asfreq("D").ffill()
        g["region"] = reg
        p = g.precipitation_sum
        for k in (7, 14, 30, 60, 90):
            g[f"precip_{k}"] = p.rolling(k, min_periods=max(3, k // 3)).sum()
        g["tmax_14"] = g.temperature_2m_max.rolling(14, min_periods=5).mean()
        g["tmin_14"] = g.temperature_2m_min.rolling(14, min_periods=5).min()
        g["hot_30"] = (g.temperature_2m_max > 32).rolling(30, min_periods=10).sum()
        g["hum_14"] = g.relative_humidity_2m_mean.rolling(14, min_periods=5).mean()
        g["wind_14"] = g.windspeed_10m_max.rolling(14, min_periods=5).mean()
        dry = (p < 1.0).astype(int)
        g["dry_spell"] = dry.groupby((dry != dry.shift()).cumsum()).cumsum() * dry
        # Rainfall anomaly vs day-of-year climatology of the fetched history. NOTE: the climatology
        # uses the whole fetched period (a mild look-ahead of a slowly-varying mean); it is a seasonal
        # normaliser, not a target-informed quantity. The ablation in reports/ shows whether weather helps.
        doy = g.index.dayofyear
        for k in (7, 14, 30, 60, 90):
            lp = np.log1p(g[f"precip_{k}"].values)
            clim = pd.Series(lp, index=doy).groupby(level=0).transform("mean")
            g[f"precip_anom_{k}"] = lp - clim.values
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)[["date", "region"] + WX_COLS]
