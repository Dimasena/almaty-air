# Course labs (rebuilt on clean data)

These are the two Mathematical Statistics lab notebooks behind this project (Aigerim, Yeskendir, Dilman). They have been re-run on the cleaned station data in `data/processed/daily.csv` instead of the Kaggle extract.

| Notebook | Topic |
|---|---|
| [`lab1_probability.ipynb`](lab1_probability.ipynb) | Descriptive statistics and probability: P(A), PMF/CDF, conditional probability and Bayes, Bernoulli, binomial, geometric, negative binomial, hypergeometric, Poisson, discrete uniform (Tasks 1–9) |
| [`lab2_inference_regression.ipynb`](lab2_inference_regression.ipynb) | Inference and regression: estimation, block-bootstrap CIs, Mann–Whitney, chi-square, ANOVA/Welch/Kruskal–Wallis, correlation, regression, chronological hold-out (Tasks 1–8) |

## What changed from the originals

- **Data source.** The raw OpenAQ archive replaces the Kaggle file, which had filled about 30% of this station's hourly rows forward. The original "last 1000 days" window contained 49 days with no measurement.
- **Days.** Local Almaty days instead of UTC days. A day counts only with at least 18 measured hours. Missing days stay missing.
- **Order of days.** Autocorrelation, rolling windows, gaps, episodes, block bootstrap and lag-1 all respect the calendar, so days on either side of a gap are never treated as neighbours.
- **Temperature.** ERA5 reanalysis for every day, instead of citizen sensors that covered 372 days.
- **Lab 2, Task 7** adds a model with temperature.

The tasks, methods and helper functions are otherwise the same.

## Key numbers, old vs new

| | Old (Kaggle, 1000 days) | New (clean, 1407 valid days) |
|---|---|---|
| P(daily PM2.5 > 35.4) | 19.2% | 22.8% (block-bootstrap CI 17.2–29.1%) |
| Mean / median | 24.1 / 14.5 | 28.6 / 16.2 |
| Winter exceedance | 71% | 72% |
| Lag-1 autocorrelation / effective n | 0.79 / ~120 | 0.80 / ~150 |
| Weekly chi-square, season × exceedance | χ²(3) = 77.7, V = 0.74 | χ²(3) = 112.4, V = 0.74 |
| Welch ANOVA, weekly log PM | F = 174.6 | F = 221.4 (df 3, 100.0) |
| PM2.5 vs temperature | ρ = −0.68, n = 372 | ρ = −0.72, n = 1407 |

## Run

From the repository root:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace labs/*.ipynb
```

Simulations and bootstraps use fixed seeds, so every number reproduces. Lab 2 also writes `labs/lab2_results.json`.
