"""Turn the raw downloads into tidy, quality-checked hourly and daily tables.

Quality rules (written down before looking at results):
  * Times: OpenAQ stamps are local and *end* of the averaging hour. Kazakhstan moved
    from UTC+6 to UTC+5 on 1 March 2024, so we convert everything to UTC and then to a
    single clock, UTC+5 (today's Almaty time), labelling each hour by its *start*.
  * Small negative values (down to -5 µg/m³) are instrument noise around zero: set to 0.
  * A day counts only if it has at least 18 of 24 valid hours (75 % completeness,
    the usual U.S. EPA rule). Days below that are left missing — never filled in.
  * Gaps stay gaps. No forward-filling, no interpolation of the measurements.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

LOCAL = pd.Timedelta(hours=5)       # Almaty clock since 1 March 2024
MIN_HOURS = 18
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def load_pm() -> pd.DataFrame:
    d = pd.read_csv(RAW / "openaq_8876_hourly.csv.gz")
    t_end_utc = pd.to_datetime(d["datetime"], utc=True)
    d["time"] = (t_end_utc - pd.Timedelta(hours=1)).dt.tz_localize(None) + LOCAL
    d["pm25_raw"] = d["value"].astype(float)
    d["qc_negative"] = d["pm25_raw"] < 0
    d["pm25"] = d["pm25_raw"].where(d["pm25_raw"] >= -5).clip(lower=0)
    return d[["time", "pm25", "pm25_raw", "qc_negative"]].drop_duplicates("time").set_index("time").sort_index()


def load_weather() -> pd.DataFrame:
    w = pd.read_csv(RAW / "era5_weather_hourly.csv.gz")
    w["time"] = pd.to_datetime(w["time"]) + LOCAL
    w = w.rename(columns={"temperature_2m": "temp_c", "relative_humidity_2m": "rh",
                          "wind_speed_10m": "wind_kmh", "boundary_layer_height": "blh_m",
                          "precipitation": "precip_mm"})
    return w.set_index("time")


def load_cams() -> pd.DataFrame:
    c = pd.read_csv(RAW / "cams_pm25_hourly.csv.gz")
    c["time"] = pd.to_datetime(c["time"]) + LOCAL
    return c.rename(columns={"pm2_5": "cams_pm25"}).set_index("time")


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    pm, w, cams = load_pm(), load_weather(), load_cams()
    full = pd.date_range(pm.index.min().floor("D"), pm.index.max().ceil("D") - pd.Timedelta(hours=1), freq="h")
    hourly = pm.reindex(full).join(w, how="left").join(cams, how="left")
    hourly.index.name = "time"
    hourly["qc_negative"] = hourly["qc_negative"].astype("boolean").fillna(False)

    g = hourly.groupby(hourly.index.date)
    daily = pd.DataFrame({
        "n_hours": g["pm25"].count(),
        "pm25": g["pm25"].mean(),
        "pm25_max_hour": g["pm25"].max(),
        "temp_c": g["temp_c"].mean(),
        "temp_min_c": g["temp_c"].min(),
        "wind_kmh": g["wind_kmh"].mean(),
        "blh_m": g["blh_m"].mean(),
        "rh": g["rh"].mean(),
        "precip_mm": g["precip_mm"].sum(min_count=1),
        "cams_pm25": g["cams_pm25"].mean(),
    })
    daily.index = pd.to_datetime(daily.index)
    daily.index.name = "date"
    incomplete = daily["n_hours"] < MIN_HOURS
    daily.loc[incomplete, ["pm25", "pm25_max_hour"]] = np.nan
    daily["season"] = daily.index.month.map(SEASON)
    daily["heating_season"] = daily.index.month.isin([11, 12, 1, 2, 3])
    daily["exceed_epa"] = (daily["pm25"] > 35.4).where(daily["pm25"].notna())
    daily["exceed_who"] = (daily["pm25"] > 15).where(daily["pm25"].notna())
    return hourly, daily


if __name__ == "__main__":
    hourly, daily = build()
    hourly.to_csv(OUT / "hourly.csv.gz", float_format="%.2f", compression="gzip")
    daily.to_csv(OUT / "daily.csv", float_format="%.3f")
    valid = daily["pm25"].notna()
    print(f"hours: {hourly.pm25.notna().sum():,} valid of {len(hourly):,}")
    print(f"days:  {valid.sum()} valid (>= {MIN_HOURS} h) of {len(daily)} calendar days, "
          f"{daily.index.min().date()} .. {daily.index.max().date()}")
    print(f"negative raw values set to 0: {int(hourly.qc_negative.sum())}")
