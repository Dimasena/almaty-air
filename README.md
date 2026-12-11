# Almaty Air: when is it safe to breathe?

**Five and a half years of real hourly PM2.5 measurements from Almaty, checked hour by hour and explained with careful statistics.** A public web page in English and Russian helps residents plan outdoor time, estimate tomorrow's smog risk and understand what causes it.

▶ **Live web page:** https://dimasena.github.io/almaty-air/ (source in `site/`, published from the `gh-pages` branch)

📓 **Course labs:** [`labs/`](labs/): Lab 1 (probability) and Lab 2 (inference & regression), re-run on the clean data

![Daily PM2.5](reports/figures/timeseries.png)

## Key findings

| | Result (95% CI, week-cluster bootstrap) |
|---|---|
| Days above the U.S. EPA 24-h standard (35.4 µg/m³) | **22.8%** (18.5–27.4%) |
| Days above the WHO 24-h guideline (15 µg/m³) | **53.4%** (48.0–58.5%) |
| Heating-season days (Nov–Mar) above EPA | **56.1%** (49.5–62.7%), with 97% of all bad days in Nov–Mar |
| Worst months | February 82%, December 71%, January 69% of days above EPA |
| May–September | 0 days above EPA in five years of data |
| Typical (median) vs average day | 16.2 vs 28.6 µg/m³, so the distribution is strongly right-skewed |
| Season × exceedance (weekly units) | χ²(3) = 114.2, p ≈ 10⁻²⁴, Cramér's V = 0.74 |

**What drives smog** (heating season, log-linear regression with Newey–West standard errors, R² = 0.59):
- **Mixing height halved → +37%** PM2.5 (25 to 49%). On days with a boundary layer under 100 m, 68% exceed the EPA level, compared with 13% at 100–200 m.
- **5 °C colder → +20%** (11 to 30%), from more heating and stronger inversions.
- **Rain or snow day → −20%** (−31 to −7%).
- **Weather-adjusted trend: −12% per year** (−16 to −9%). Under the same weather there is less smoke each year, consistent with the city's coal-to-gas conversion. Early winters have few measured days, so treat this as a sign, not proof.

**Time of day.** At this monitor, winter smog peaks from **11:00 to 17:00**; the cleanest hours are 04:00–07:00, with roughly 2.5× less PM2.5. We checked that this is not a clock error: New Year fireworks appear at midnight every year. A plausible cause is Almaty's mountain–valley wind circulation (see the web page). Other districts may differ.

![Hour × month](reports/figures/hour_month.png)

**Across the city (winter 2024/25, 26 low-cost sensors, each compared with the consulate monitor on the same days).** Northern, lower-city sensors read **1.06×** the consulate monitor and southern foothill sensors **0.67×**, a 1.6-fold gap (latitude vs ratio: Spearman ρ = 0.55, p = 0.003). The daily cycle **flips**: the north is worst around **20:00** and cleanest around **14:00**, while the south is worst around 16:00 and cleanest around 06:00. That fits the mountain–valley wind explanation, and it means the best time to go outside depends on where you live. Quality control drops sensors with fewer than 30 winter days, or whose mean is far from that of their three nearest neighbours. We deliberately do *not* filter on agreement with the reference monitor, because that would remove exactly the districts that behave differently. See `src/network.py`.

**Tomorrow's risk.** A logistic regression that uses today's PM2.5, tomorrow's temperature and the season was trained on 2020–2023 and tested on Jul 2024 – Nov 2025. It reaches accuracy 90%, AUC 0.95 and a Brier score of 0.068, beating "typical for this month" (0.079) and "same as today" (0.112). Adding mixing height improves the Brier score to 0.059.

**Model maps are not enough.** The CAMS global model shows only 57% of the measured winter PM2.5 here and flags 12% of days as unhealthy, against 21% measured.

## Why we rebuilt the dataset

This project started as a university statistics course project that used a ready-made Kaggle extract (*"1000 days, 0 missing"*). We checked it against the raw hourly station data:

| | Old file | Raw data |
|---|---|---|
| Days in the window with **no measurement at all** | 0 claimed | **49**, filled in, mostly by repeating an earlier day |
| Days with < 18 of 24 hours measured | not reported | **71** |
| Repeated identical daily values | 46 | 43 of them fall on empty days |
| Agreement on genuinely measured days | | r = 0.990: the real values were fine, but the gaps were hidden |
| Period | Feb 2023 – Nov 2025 | **Apr 2020 – Nov 2025** (1,407 valid days) |

The root cause is in the Kaggle dataset itself. Of its **49,076 hourly rows** for this station, **14,542 (30%) do not exist in the raw OpenAQ archive**, and 90% of those simply repeat the previous hour: gaps were forward-filled (`reports/kaggle_hourly_audit.json`).

Hidden gap-filling makes the record look more complete, and the days look more independent, than they really are. That narrows confidence intervals. This version keeps every gap as a gap.

## Data

| Source | What | Licence |
|---|---|---|
| [OpenAQ open data archive](https://docs.openaq.org/aws/about) (AWS S3, no key) | Raw hourly PM2.5 from the U.S. Consulate General monitor, Almaty (OpenAQ location 8876, U.S. Department of State AirNow) | CC BY 4.0 |
| [Open-Meteo historical weather](https://open-meteo.com/en/docs/historical-weather-api), ERA5 | Hourly temperature, humidity, wind, precipitation and boundary-layer height | CC BY 4.0 |
| [Open-Meteo air quality](https://open-meteo.com/en/docs/air-quality-api), CAMS | Modelled PM2.5, used only as a cross-check | CC BY 4.0 |

The monitor's record in the archive ends on **14 Nov 2025**. The U.S. embassy monitoring programme is being wound down, so new data may not appear.

**Quality rules**, fixed before the analysis:
- Timestamps are converted to UTC and then to UTC+5. Kazakhstan moved from UTC+6 to UTC+5 in March 2024.
- Small negative readings (≥ −5) are set to 0.
- A day counts only with at least 18 valid hours, following the EPA 75% rule.
- No interpolation.

## Methods (and why)

- **Week-cluster bootstrap CIs.** Consecutive days are strongly dependent (lag-1 autocorrelation 0.77, so 1,407 days carry about as much information as 190 independent ones). Resampling whole weeks keeps smog episodes intact.
- **Chi-square on weekly units**, not daily counts, for the same reason.
- **Log-linear regression with HAC (Newey–West) standard errors** for weather effects, with a separate level for each month.
- **Chronological train/test split** for forecasting. A random split would leak information through the autocorrelation.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/fetch_data.py   # downloads raw data (~1 min); already included in data/raw
.venv/bin/python src/clean.py        # builds data/processed/
.venv/bin/python src/analysis.py     # writes reports/results.json, figures and site/data.js
.venv/bin/python src/network.py      # district comparison (needs data/raw/network_pm25_hourly.csv.gz)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace labs/*.ipynb   # re-run the course labs
```

Then open `site/index.html`. Every number on the page and in this README comes from `reports/results.json`.

## Structure

```
src/fetch_data.py     download raw data (OpenAQ S3, Open-Meteo)
src/clean.py          quality rules → hourly and daily tables
src/analysis.py       all statistics, figures and site data
src/fetch_network.py  download the city's low-cost sensor network (OpenAQ S3)
src/network.py        district comparison → reports/network.json, site/network.js
data/raw/             raw downloads + the legacy Kaggle extract (for the audit)
data/processed/       hourly.csv.gz, daily.csv
reports/              results.json, figures/
site/                 static web page (no dependencies)
labs/                 the two course lab notebooks, rebuilt on the clean data (see labs/README.md)
```

## Limitations

- The main analysis uses **one reference monitor** in the southern part of the city. The sensor network shows the north is dirtier, with a different daily cycle, but it covers only one winter, and low-cost sensors are less accurate.
- There are large data gaps in 2021–2022, and boundary-layer height is missing for Jan–Jun 2024.
- The weather effects are associations; temperature also stands in for heating demand.
- "Below 35.4" does not mean "safe": the WHO guideline is 15 µg/m³.

## Ideas for contributors

- Add Kazhydromet stations and more winters of the sensor network to firm up the district comparison.
- Add a Kazakh translation (English and Russian are done: the page follows the browser language, and `#ru` / `#en` switch it).
- Run a live version that pulls current readings and the weather forecast for a daily risk estimate.

## Licence

Code: MIT. Data: see the sources above (CC BY 4.0). Not an official air-quality service.
