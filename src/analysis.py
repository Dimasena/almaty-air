"""All statistics for the project. Writes:
  reports/results.json      every number quoted in the README and on the site
  reports/figures/*.png     figures for the README
  site/data.js              compact data for the public web page

Design choices (why these methods):
  * Days are strongly autocorrelated (smog episodes last days), so every confidence
    interval uses a *week-cluster bootstrap*: whole calendar weeks are resampled.
  * PM2.5 is right-skewed, so regressions use log(PM2.5 + 1) and robust (Newey–West / HAC)
    standard errors, which allow for autocorrelated residuals.
  * Forecasts are judged on later data only (chronological split), never shuffled.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PROC, REP, FIG, SITE = ROOT / "data/processed", ROOT / "reports", ROOT / "reports/figures", ROOT / "site"
for p in (REP, FIG, SITE):
    p.mkdir(parents=True, exist_ok=True)

EPA, WHO = 35.4, 15.0
RNG = np.random.default_rng(2025)
B = 2000
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
R: dict = {}

daily = pd.read_csv(PROC / "daily.csv", parse_dates=["date"]).set_index("date")
hourly = pd.read_csv(PROC / "hourly.csv.gz", parse_dates=["time"]).set_index("time")
d = daily[daily.pm25.notna()].copy()
d["week"] = d.index.to_period("W")
d["log_pm"] = np.log1p(d.pm25)


# ---------------------------------------------------------------- helpers
def cluster_boot(frame: pd.DataFrame, stat, cluster="week", b=B):
    """Percentile CI from resampling whole clusters (weeks) with replacement."""
    groups = [g for _, g in frame.groupby(cluster)]
    k = len(groups)
    est = []
    for _ in range(b):
        idx = RNG.integers(0, k, k)
        est.append(stat(pd.concat([groups[i] for i in idx])))
    return float(stat(frame)), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def ci_dict(t):
    return {"est": t[0], "lo": t[1], "hi": t[2]}


def auc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    r = stats.rankdata(p)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------------------------------------------------------------- 1. data audit
legacy = pd.read_csv(ROOT / "data/raw/legacy_kaggle_daily.csv", parse_dates=["date"]).set_index("date")
j = legacy[["pm25"]].join(daily[["pm25", "n_hours"]].rename(columns={"pm25": "pm25_raw"}))
j["n_hours"] = j["n_hours"].fillna(0)
both = j.dropna()
rep = legacy.pm25.diff() == 0
R["audit"] = {
    "legacy_days": int(len(legacy)), "legacy_claimed_missing": 0,
    "legacy_days_no_measurement": int((j.n_hours == 0).sum()),
    "legacy_days_incomplete": int((j.n_hours < 18).sum()),
    "legacy_repeats": int(rep.sum()), "legacy_repeats_on_empty_days": int((rep & (j.n_hours == 0)).sum()),
    "overlap_days": int(len(both)), "overlap_corr": float(both.pm25.corr(both.pm25_raw)),
    "overlap_mae": float((both.pm25 - both.pm25_raw).abs().mean()),
    "raw_hours": int(hourly.pm25.notna().sum()), "calendar_hours": int(len(hourly)),
    "valid_days": int(len(d)), "calendar_days": int(len(daily)),
    "start": str(daily.index.min().date()), "end": str(daily.index.max().date()),
    "negatives_zeroed": int(hourly.qc_negative.sum()),
}

# ---------------------------------------------------------------- 2. headline estimates
r1 = d.pm25.autocorr(1)
R["overall"] = {
    "mean": ci_dict(cluster_boot(d, lambda f: f.pm25.mean())),
    "median": ci_dict(cluster_boot(d, lambda f: f.pm25.median())),
    "exceed_epa": ci_dict(cluster_boot(d, lambda f: f.exceed_epa.astype(float).mean())),
    "exceed_who": ci_dict(cluster_boot(d, lambda f: f.exceed_who.astype(float).mean())),
    "lag1_autocorr": float(r1),
    "n_eff_ar1": float(len(d) * (1 - r1) / (1 + r1)),
    "max_day": float(d.pm25.max()), "max_day_date": str(d.pm25.idxmax().date()),
    "max_hour": float(hourly.pm25.max()), "max_hour_time": str(hourly.pm25.idxmax()),
}
heat = d[d.heating_season]
R["heating_season"] = {
    "n_days": int(len(heat)),
    "exceed_epa": ci_dict(cluster_boot(heat, lambda f: f.exceed_epa.astype(float).mean())),
    "share_of_all_exceedances": float(heat.exceed_epa.sum() / d.exceed_epa.sum()),
}

# ---------------------------------------------------------------- 3. by month
month_rows = []
for m in range(1, 13):
    f = d[d.index.month == m]
    e = cluster_boot(f, lambda x: x.exceed_epa.astype(float).mean(), b=1000)
    w = cluster_boot(f, lambda x: x.exceed_who.astype(float).mean(), b=1000)
    month_rows.append({"month": MONTHS[m - 1], "n_days": int(len(f)), "n_years": int(f.index.year.nunique()),
                       "mean": float(f.pm25.mean()), "median": float(f.pm25.median()),
                       "epa": e[0], "epa_lo": e[1], "epa_hi": e[2], "who": w[0], "who_lo": w[1], "who_hi": w[2],
                       "good": float((f.pm25 <= 9).mean()), "moderate": float(((f.pm25 > 9) & (f.pm25 <= 35.4)).mean()),
                       "usg": float(((f.pm25 > 35.4) & (f.pm25 <= 55.4)).mean()), "unhealthy": float((f.pm25 > 55.4).mean())})
R["by_month"] = month_rows

# chi-square: exceedance x season on weekly units (weeks with >= 4 valid days)
wk = d.groupby("week").agg(n=("pm25", "size"), exc=("exceed_epa", "sum"), season=("season", "first"))
wk = wk[wk.n >= 4]
tab = pd.crosstab(wk.season, wk.exc > 0)
chi = stats.chi2_contingency(tab)
R["chi2_weekly"] = {"chi2": float(chi.statistic), "dof": int(chi.dof), "p": float(chi.pvalue), "n_weeks": int(len(wk)),
                    "cramers_v": float(np.sqrt(chi.statistic / (tab.values.sum() * (min(tab.shape) - 1))))}

# ---------------------------------------------------------------- 4. hour-of-day by month
h = hourly[hourly.pm25.notna()].copy()
h["month"], h["hour"] = h.index.month, h.index.hour
hm_mean = h.pivot_table(index="month", columns="hour", values="pm25", aggfunc="mean")
hm_p = h.assign(e=h.pm25 > EPA).pivot_table(index="month", columns="hour", values="e", aggfunc="mean")
R["hour_profile_winter"] = {
    "mean_by_hour": [float(x) for x in h[h.month.isin([12, 1, 2])].groupby("hour").pm25.mean()],
}
wprof = pd.Series(R["hour_profile_winter"]["mean_by_hour"])
R["hour_profile_winter"].update(cleanest_hour=int(wprof.idxmin()), dirtiest_hour=int(wprof.idxmax()),
                                ratio=float(wprof.max() / wprof.min()))

# ---------------------------------------------------------------- 5. weather drivers (heating season)
hw = heat.dropna(subset=["temp_c", "blh_m", "wind_kmh", "rh"]).copy()
hw["log_blh"] = np.log(hw.blh_m)
hw["rain"] = (hw.precip_mm > 1).astype(int)
hw["year_idx"] = (hw.index - pd.Timestamp("2020-01-01")).days / 365.25
mod = smf.ols("log_pm ~ temp_c + log_blh + wind_kmh + rh + rain + C(heating_month) + year_idx",
              hw.assign(heating_month=hw.index.month)).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
ci = mod.conf_int()
def pct(name, scale=1.0):
    a, b = sorted([100 * (np.exp(ci.loc[name, 0] * scale) - 1), 100 * (np.exp(ci.loc[name, 1] * scale) - 1)])
    return {"pct": float(100 * (np.exp(mod.params[name] * scale) - 1)), "lo": float(a), "hi": float(b),
            "p": float(mod.pvalues[name])}
R["weather_model"] = {
    "n": int(mod.nobs), "r2": float(mod.rsquared),
    "temp_per_5C": pct("temp_c", 5), "blh_halved": pct("log_blh", np.log(0.5)),
    "wind_per_5kmh": pct("wind_kmh", 5), "rh_per_10": pct("rh", 10), "rain_day": pct("rain"),
    "trend_per_year": pct("year_idx"),
    "simple_temp_spearman": float(stats.spearmanr(d.temp_c, d.pm25, nan_policy="omit").statistic),
}
# exceedance probability by mixing-height band (for the site)
hw["blh_band"] = pd.cut(hw.blh_m, [0, 100, 200, 400, 5000], labels=["< 100 m", "100–200 m", "200–400 m", "> 400 m"])
blh_tab = hw.groupby("blh_band", observed=True).agg(n=("pm25", "size"), p=("exceed_epa", "mean"), mean=("pm25", "mean"))
R["blh_bands"] = [{"band": str(k), "n": int(v.n), "p_exceed": float(v.p), "mean": float(v["mean"])} for k, v in blh_tab.iterrows()]

# ---------------------------------------------------------------- 6. winter by winter
win = d[d.index.month.isin([12, 1, 2])].copy()
win["winter"] = np.where(win.index.month == 12, win.index.year, win.index.year - 1)
wt = win.groupby("winter").agg(n=("pm25", "size"), mean=("pm25", "mean"), median=("pm25", "median"),
                               exceed=("exceed_epa", "mean"), temp=("temp_c", "mean"))
R["winters"] = [{"winter": f"{k}/{str(k + 1)[2:]}", **{c: float(v[c]) for c in wt.columns}} for k, v in wt.iterrows()]

# ---------------------------------------------------------------- 7. tomorrow forecast (exceedance)
f = daily.copy()
f["log_pm"] = np.log1p(f.pm25)
f["y"] = f.exceed_epa.shift(-1)
f["today"] = f.log_pm
f["t_temp"], f["t_blh"], f["t_wind"] = f.temp_c.shift(-1), np.log(f.blh_m.shift(-1)), f.wind_kmh.shift(-1)
f["doy_s"], f["doy_c"] = np.sin(2 * np.pi * f.index.day_of_year / 365.25), np.cos(2 * np.pi * f.index.day_of_year / 365.25)
f = f.dropna(subset=["y", "today", "t_temp", "t_blh", "t_wind"])
f["y"] = f.y.astype(int)
cut = pd.Timestamp("2024-01-01")
tr, te = f[f.index < cut], f[f.index >= cut]
lg = smf.logit("y ~ today + t_temp + t_blh + t_wind + doy_s + doy_c", tr).fit(disp=0)
p_model = lg.predict(te)
clim = tr.groupby(tr.index.month).y.mean()
p_clim = te.index.month.map(clim).values
p_pers = (te.today > np.log1p(EPA)).astype(float).values
brier = lambda p: float(np.mean((np.asarray(p) - te.y.values) ** 2))
pred = p_model > 0.5
# "public" model: only inputs a resident can look up (today's PM2.5 from any app + tomorrow's weather forecast)
lp = smf.logit("y ~ today + t_temp + doy_s + doy_c", tr).fit(disp=0)
p_pub = lp.predict(te)
R["forecast"] = {
    "train": f"{tr.index.min().date()} .. {tr.index.max().date()} ({len(tr)} days)",
    "test": f"{te.index.min().date()} .. {te.index.max().date()} ({len(te)} days)",
    "brier_model": brier(p_model), "brier_climatology": brier(p_clim), "brier_persistence": brier(p_pers),
    "auc_model": auc(te.y, p_model), "auc_climatology": auc(te.y, p_clim),
    "accuracy_model": float((pred == te.y.values).mean()), "accuracy_persistence": float(((p_pers > .5) == te.y.values).mean()),
    "hit_rate": float(pred[te.y.values == 1].mean()), "false_alarm_ratio": float(1 - te.y.values[pred].mean()),
    "coef": {k: float(v) for k, v in lg.params.items()},
    "brier_public": brier(p_pub), "auc_public": auc(te.y, p_pub),
    "accuracy_public": float(((p_pub > .5) == te.y.values).mean()),
    "coef_public": {k: float(v) for k, v in lp.params.items()},
    "test_base_rate": float(te.y.mean()),
}

# ---------------------------------------------------------------- 8. model (CAMS) vs measured
c = d.dropna(subset=["cams_pm25"])
R["cams"] = {"n": int(len(c)), "corr": float(c.pm25.corr(c.cams_pm25)),
             "spearman": float(stats.spearmanr(c.pm25, c.cams_pm25).statistic),
             "mean_measured": float(c.pm25.mean()), "mean_cams": float(c.cams_pm25.mean()),
             "exceed_measured": float((c.pm25 > EPA).mean()), "exceed_cams": float((c.cams_pm25 > EPA).mean()),
             "winter_ratio": float(c[c.season == "Winter"].cams_pm25.mean() / c[c.season == "Winter"].pm25.mean())}

# ---------------------------------------------------------------- figures
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(daily.index, daily.pm25, lw=0.6, color="#33415c")
ax.axhline(EPA, color="#c0392b", ls="--", lw=1, label="U.S. EPA 24-h standard (35.4)")
ax.axhline(WHO, color="#e67e22", ls=":", lw=1, label="WHO 24-h guideline (15)")
ax.set_ylabel("Daily mean PM2.5 (µg/m³)"); ax.set_title("Almaty, U.S. Consulate monitor — every valid day, gaps left as gaps")
ax.legend(frameon=False, loc="upper left"); fig.tight_layout(); fig.savefig(FIG / "timeseries.png"); plt.close(fig)

mr = pd.DataFrame(month_rows)
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar(mr.month, mr.epa * 100, color="#c0392b", alpha=.85, label="> EPA 35.4")
ax.errorbar(mr.month, mr.epa * 100, yerr=[(mr.epa - mr.epa_lo) * 100, (mr.epa_hi - mr.epa) * 100], fmt="none", color="k", lw=1, capsize=3)
ax.plot(mr.month, mr.who * 100, "o-", color="#e67e22", label="> WHO 15")
ax.set_ylabel("% of days"); ax.set_title("Share of unhealthy days by month (95 % week-cluster bootstrap CI)")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG / "by_month.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4))
im = ax.imshow(hm_mean.values, aspect="auto", cmap="magma_r", vmin=0, vmax=110)
ax.set_yticks(range(12), MONTHS); ax.set_xticks(range(0, 24, 2)); ax.set_xlabel("Hour of day (Almaty time, UTC+5)")
ax.set_title("Average PM2.5 by month and hour at the monitor — winter smog peaks 11:00–17:00, early morning is cleanest")
fig.colorbar(im, ax=ax, label="µg/m³"); fig.tight_layout(); fig.savefig(FIG / "hour_month.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.scatter(hw.blh_m, hw.pm25, s=8, alpha=.4, c=hw.temp_c, cmap="coolwarm")
ax.set_xscale("log"); ax.axhline(EPA, color="#c0392b", ls="--", lw=1)
ax.set_xlabel("Boundary-layer (mixing) height, m — log scale"); ax.set_ylabel("Daily PM2.5 (µg/m³)")
ax.set_title("Heating season: low mixing height traps smoke"); fig.tight_layout(); fig.savefig(FIG / "blh.png"); plt.close(fig)

# ---------------------------------------------------------------- outputs
(REP / "results.json").write_text(json.dumps(R, indent=1))

recent = daily.loc[daily.index >= daily.index.max() - pd.Timedelta(days=364), ["pm25"]]
site = {
    "results": R,
    "hour_month_mean": [[None if pd.isna(x) else round(float(x), 1) for x in row] for row in hm_mean.values],
    "hour_month_p": [[None if pd.isna(x) else round(float(x), 3) for x in row] for row in hm_p.values],
    "hour_month_n": h.pivot_table(index="month", columns="hour", values="pm25", aggfunc="size").values.tolist(),
    "daily": [[str(k.date()), None if pd.isna(v) else round(float(v), 1)] for k, v in daily.pm25.items()],
    "forecast_model": {"coef": R["forecast"]["coef_public"]},
}
(SITE / "data.js").write_text("window.AIR = " + json.dumps(site, separators=(",", ":")) + ";\n")
print(json.dumps({k: R[k] for k in ["audit", "overall", "heating_season", "chi2_weekly", "hour_profile_winter",
                                    "weather_model", "blh_bands", "winters", "forecast", "cams"]}, indent=1))
