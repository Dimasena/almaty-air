"""Download raw hourly PM2.5 for the low-cost sensor network across Almaty
(Clarity and AirGradient sensors listed in data/raw/almaty_sensors.csv) from the
OpenAQ open data archive. Used only to compare districts, never mixed into the
main analysis: low-cost sensors read differently from the reference monitor.

Usage:  python src/fetch_network.py
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from fetch_data import RAW, get_csv_gz, list_keys


def fetch_location(loc: int) -> pd.DataFrame:
    keys = list_keys(f"records/csv.gz/locationid={loc}/")
    frames = []
    for k in keys:
        try:
            frames.append(get_csv_gz(k))
        except Exception:  # noqa: BLE001 — skip an unreadable day, keep the rest
            pass
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    d = d[d.parameter == "pm25"]
    return d[["location_id", "datetime", "value"]]


if __name__ == "__main__":
    out = RAW / "network_pm25_hourly.csv.gz"
    sensors = pd.read_csv(RAW / "almaty_sensors.csv")
    ids = [int(i) for i in sensors.location_id if i != 8876]
    with ThreadPoolExecutor(36) as ex:
        parts = list(ex.map(fetch_location, ids))
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    df.to_csv(out, index=False, compression="gzip")
    print(f"{df.location_id.nunique()} sensors, {len(df):,} hourly rows -> {out.name}")
