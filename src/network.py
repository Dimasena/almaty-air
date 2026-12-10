"""District comparison using the low-cost sensor network (Clarity, AirGradient), winter 2024/25.

Low-cost sensors are not calibrated like the reference monitor, so we never pool their
absolute values with it. Instead, for each sensor and each winter day where both have at
least 18 valid hours, we compare the sensor to the U.S. Consulate monitor on the *same day*.

Quality control:
  * hourly values outside 0–1000 µg/m³ are dropped (spikes up to 3,800 exist in the raw feed);
  * a sensor is used only with >= 30 matched winter days, and only if its winter mean is within
    0.4–2.5x the median of its three nearest neighbours (a faulty sensor disagrees with its
    neighbourhood). We deliberately do NOT filter on agreement with the reference monitor:
    that would throw out exactly the districts that behave differently from it.

Writes reports/network.json and site/network.js.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"

net = pd.read_csv(RAW / "network_pm25_hourly.csv.gz")
# OpenAQ stamps are local time at the *end* of the hour; same conversion as clean.py
net["time"] = pd.to_datetime(net["datetime"], utc=True).dt.tz_localize(None) + pd.Timedelta(hours=4)
n_raw = len(net)
net = net[(net.value >= 0) & (net.value <= 1000)]
hourly = net.groupby(["location_id", net.time.dt.floor("h")]).value.mean().rename("pm").reset_index()
hourly["date"] = hourly.time.dt.normalize()

daily = hourly.groupby(["location_id", "date"]).pm.agg(["mean", "size"]).reset_index()
daily = daily[daily["size"] >= 18]
ref = pd.read_csv(ROOT / "data/processed/daily.csv", parse_dates=["date"])[["date", "pm25"]].dropna()
m = daily.merge(ref, on="date")
win = m[m.date.between("2024-12-01", "2025-02-28")]

meta = pd.read_csv(RAW / "almaty_sensors.csv")
cand = []
for loc, g in win.groupby("location_id"):
    info = meta.set_index("location_id").loc[loc]
    cand.append({"id": int(loc), "provider": info.provider, "lat": float(info.lat), "lon": float(info.lon),
                 "days": int(len(g)), "corr_ref": float(g["mean"].corr(g.pm25)) if len(g) > 2 else None,
                 "mean": float(g["mean"].mean()), "ratio": float(np.median(g["mean"] / g.pm25))})
C = pd.DataFrame(cand)
km = 111.0 * np.c_[C.lat, C.lon * np.cos(np.radians(43.25))]
dist = np.sqrt(((km[:, None, :] - km[None, :, :]) ** 2).sum(-1))
np.fill_diagonal(dist, np.inf)
C["neighbour_ratio"] = [C["mean"].iloc[i] / C["mean"].iloc[np.argsort(dist[i])[:3]].median() for i in range(len(C))]
ok = (C.days >= 30) & C.neighbour_ratio.between(0.4, 2.5)
rows = C[ok].to_dict("records")
excluded = C[~ok].to_dict("records")
S = pd.DataFrame(rows)
rho = stats.spearmanr(S.lat, S.ratio)

# winter daily cycle: south (foothills) vs north (lower city), median over sensors
hw = hourly[hourly.time.between("2024-12-01", "2025-03-01") & hourly.location_id.isin(S.id)].merge(
    S[["id", "lat"]], left_on="location_id", right_on="id")
def profile(frame):
    p = frame.groupby([frame.time.dt.hour, "location_id"]).pm.mean().groupby(level=0).median()
    return [round(float(x), 1) for x in p]
south, north = profile(hw[hw.lat < 43.25]), profile(hw[hw.lat >= 43.30])
h_ref = pd.read_csv(ROOT / "data/processed/hourly.csv.gz", parse_dates=["time"])
h_ref = h_ref[h_ref.time.between("2024-12-01", "2025-03-01")]
consulate = [round(float(x), 1) for x in h_ref.groupby(h_ref.time.dt.hour).pm25.mean()]

out = {
    "period": "2024-12-01 .. 2025-02-28", "raw_rows": int(n_raw), "sensors_used": len(S), "sensors_excluded": excluded,
    "spearman_lat_ratio": float(rho.statistic), "spearman_p": float(rho.pvalue),
    "ratio_north": float(S[S.lat >= 43.30].ratio.median()), "ratio_south": float(S[S.lat < 43.25].ratio.median()),
    "n_north": int((S.lat >= 43.30).sum()), "n_south": int((S.lat < 43.25).sum()),
    "peak_hour_north": int(np.argmax(north)), "min_hour_north": int(np.argmin(north)),
    "peak_hour_south": int(np.argmax(south)), "min_hour_south": int(np.argmin(south)),
    "profile_north": north, "profile_south": south, "profile_consulate": consulate,
    "sensors": rows, "consulate": {"lat": 43.252855, "lon": 76.93118},
}
(ROOT / "reports/network.json").write_text(json.dumps(out, indent=1))
(ROOT / "site/network.js").write_text("window.NET = " + json.dumps(out, separators=(",", ":")) + ";\n")
print(json.dumps({k: v for k, v in out.items() if k not in ("sensors",)}, indent=1))
