"""Download the raw data used by the project.

Sources (all public, no API key needed):
  1. OpenAQ open data archive on AWS S3 — raw *hourly* PM2.5 from the
     U.S. Consulate General monitor in Almaty (OpenAQ location 8876, AirNow).
     https://docs.openaq.org/aws/about
  2. Open-Meteo historical weather API (ERA5 reanalysis, pinned with models=era5 so one model covers the whole period) — hourly temperature,
     wind speed, relative humidity and boundary-layer height for the same point.
     https://open-meteo.com/en/docs/historical-weather-api
  3. Open-Meteo air-quality API (CAMS global model) — modelled hourly PM2.5,
     used only as an independent cross-check of the measurements.
     https://open-meteo.com/en/docs/air-quality-api

Usage:  python src/fetch_data.py            (downloads everything, skips files already present)
"""
from __future__ import annotations

import gzip
import io
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

LOCATION_ID = 8876
LAT, LON = 43.252855, 76.93118          # station coordinates from OpenAQ
BUCKET = "https://openaq-data-archive.s3.amazonaws.com"
START, END = "2020-01-01", "2025-12-31"

session = requests.Session()


def list_keys(prefix: str) -> list[str]:
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if token:
            params["continuation-token"] = token
        xml = session.get(BUCKET + "/", params=params, timeout=60).text
        keys += re.findall(r"<Key>([^<]+)</Key>", xml)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", xml)
        if not m:
            return keys
        token = m.group(1)


def get_csv_gz(key: str) -> pd.DataFrame:
    for attempt in range(3):
        try:
            r = session.get(f"{BUCKET}/{key}", timeout=60)
            r.raise_for_status()
            return pd.read_csv(io.BytesIO(gzip.decompress(r.content)))
        except Exception:  # noqa: BLE001 — retry on any network hiccup
            if attempt == 2:
                raise
    raise RuntimeError(key)


def fetch_openaq() -> Path:
    out = RAW / "openaq_8876_hourly.csv.gz"
    if out.exists():
        print("exists:", out.name)
        return out
    keys = list_keys(f"records/csv.gz/locationid={LOCATION_ID}/")
    print(f"OpenAQ: {len(keys)} daily files")
    with ThreadPoolExecutor(16) as ex:
        frames = list(ex.map(get_csv_gz, keys))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out, index=False, compression="gzip")
    print(f"OpenAQ: {len(df):,} rows, parameters: {sorted(df.parameter.unique())}")
    return out


def fetch_weather() -> Path:
    out = RAW / "era5_weather_hourly.csv.gz"
    if out.exists():
        print("exists:", out.name)
        return out
    r = session.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params=dict(latitude=LAT, longitude=LON, start_date=START, end_date=END,
                    hourly="temperature_2m,relative_humidity_2m,wind_speed_10m,boundary_layer_height,precipitation",
                    models="era5", timezone="GMT"),
        timeout=300)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df.to_csv(out, index=False, compression="gzip")
    print(f"ERA5: {len(df):,} hours")
    return out


def fetch_cams() -> Path:
    out = RAW / "cams_pm25_hourly.csv.gz"
    if out.exists():
        print("exists:", out.name)
        return out
    # the air-quality archive starts in mid-2022 (CAMS global)
    r = session.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params=dict(latitude=LAT, longitude=LON, start_date="2022-08-01", end_date=END,
                    hourly="pm2_5", timezone="GMT"),
        timeout=300)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["hourly"])
    df.to_csv(out, index=False, compression="gzip")
    print(f"CAMS: {len(df):,} hours")
    return out


if __name__ == "__main__":
    fetch_openaq()
    fetch_weather()
    try:
        fetch_cams()
    except Exception as e:  # optional cross-check only
        print("CAMS download failed (optional):", e, file=sys.stderr)
