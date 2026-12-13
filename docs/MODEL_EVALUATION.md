# Forecasting Experiments and Evaluation

## MP-EVData A1 station power

### Source and target

- Figshare article 29882366 v3, DOI
  [10.6084/m9.figshare.29882366.v3](https://doi.org/10.6084/m9.figshare.29882366.v3).
- Publisher-checksummed `station-level load Profile 15min.xlsx`, MD5
  `dd37b02f418562d04779ac53bdfa9131`.
- Station A1, Taxi Demonstration Station; source `power` column, reported in kW.
- Target: next 15-minute station-level power value.
- 2024 has 35,136 observations. The workbook contains 96 additional rows
  outside the target calendar year; those 2025 observations are excluded.
- Swapping station sheets use `session_count` and are not treated as kW.

### Method

The issue-time feature set contains the latest observation, 1-hour, 1-day and
1-week lags, trailing 1-hour and 24-hour means, and daily/weekly cyclic time
features. The earliest 672 targets are omitted for the one-week lookback. The
remaining 34,464 observations are split chronologically: 24,124 train, 5,170
validation, and 5,170 test.

Model selection compares previous-interval persistence, previous-day seasonal
persistence, Random Forest, Extra Trees, and a 27-configuration Histogram
Gradient Boosting search using three expanding-window validation folds. The
folds cover 45-55%, 60-70%, and 75-85% of the 2024 supervised timeline, and the
lowest mean fold MAE is selected. This uses multiple separated chronological
windows rather than repeatedly selecting on a single validation period. A2's
matching 2024 series contributes only historical training rows in each fold;
validation metrics are calculated on A1. The final deployed estimator is
refit on both 2024 station series after model selection.

The late-2024 chronological test was inspected during model development and is
not treated as an untouched final test. The final forward holdout is the next
available period, 2025-01-01: 96 observations for each station. No tuning used
these observations. This is only one day and may reflect a holiday or regime
shift, so it is a limited diagnostic, not strong evidence of generalization.
All predictions are rolling one-step-ahead forecasts with newly observed
history, not a multi-day forecast issued once.

### Measured performance

Mean MAE across the three rolling-origin folds:

| Model | Mean fold MAE (kW) |
|---|---:|
| Previous-interval persistence | 73.0930 |
| Previous-day seasonal naive | 106.6966 |
| Random Forest | 63.1959 |
| Extra Trees | 65.1368 |
| Histogram Gradient Boosting | 60.1146 |

Histogram Gradient Boosting was selected with 400 iterations, 15 leaves, and
50 minimum samples per leaf. On the separate 70-85% validation window, its MAE
was 57.2947 kW versus 67.7463 kW for persistence. The A1-only control scored
57.1760 kW on that window; the small difference does not demonstrate a benefit
from adding A2.

| Model | A1 Jan. 1 MAE (kW) | RMSE (kW) | WAPE | R² |
|---|---:|---:|---:|---:|
| Previous-interval persistence | 4.1208 | 19.2681 | 50.5172% | 0.8027 |
| Previous-day seasonal naive | 252.9229 | 312.9217 | 3100.5746% | -51.0255 |
| Histogram Gradient Boosting | 60.4557 | 81.0965 | 741.1251% | -2.4942 |

On A2's same-date holdout, previous-interval persistence achieved 9.0260 kW
MAE while the pooled model achieved 113.4730 kW MAE (152.3012 kW RMSE,
549.0628% WAPE, R² -1.7799). Both station results show that the learned model
does not beat persistence on this forward date. The large errors make this
model unsuitable for operational use without additional representative
chronological data and investigation of holiday/regime behavior.

These are real forward-held-out predictions from the acquired source for one
day and two aligned stations. They do not establish generalization to another
city, a different year or operating regime, or reliable performance across
multiple future dates.

### A1-only sensitivity check

After the pooled experiment had been evaluated, the training run was repeated
using A1 history only. This is a post-hoc sensitivity check, not an independent
test or a basis for changing the selected model. Its Histogram Gradient
Boosting candidate had mean rolling-fold MAE `60.70 kW`, slightly worse than
the pooled experiment's `60.11 kW`. On the same single forward day, the A1-only
model's MAE was `54.23 kW`, compared with `60.46 kW` for the pooled model and
`4.12 kW` for persistence. The A1-only model therefore also failed to beat the
baseline. Since the holdout had already been used to evaluate the pooled
experiment, this comparison must not be interpreted as a fresh model-selection
result or evidence of improved generalization.

## Jiaxing charging-post 77 session-start energy pilot

### Source and target

- Figshare article 28182251 v3; paper DOI
  [10.1038/s41597-025-04982-1](https://doi.org/10.1038/s41597-025-04982-1).
- Acquired `Dataset.zip`, publisher MD5
  `d2f43f19a3cfd5d364f97225e5f5d3ab`; source CSV is decoded as GB18030 without
  modifying the archived bytes.
- The source has 441,077 transactions from 2019-12-31 to 2021-12-31, 92
  charging-post IDs, and 13 distinct location-information values. Five rows
  have invalid end-before-or-equal-start intervals.
- Target for post 77: sum of each valid session's transaction kWh in the
  15-minute bin in which that session starts. Bins without session starts are
  zero-filled. This is **not** energy delivered within each bin and is not
  measured station power.

The series has 70,171 bins; 63,072 contain zero associated session energy. The
first 672 targets are omitted and the remaining 69,499 samples are split
chronologically: 48,649 train, 10,425 validation, and 10,425 test. The same
issue-time lags and three-fold rolling-origin model selection procedure are
used as in the separate MP-EVData experiment; no source rows are mixed.

### Measured performance and interpretation

Histogram Gradient Boosting was selected with mean rolling-fold MAE 2.7833 kWh
associated with starts per bin, narrowly ahead of Extra Trees at 2.7981. On the
separate chronological test period:

| Model | Test MAE (kWh/bin) | Test RMSE (kWh/bin) | WAPE | R² |
|---|---:|---:|---:|---:|
| Previous-interval persistence | 4.7482 | 10.1876 | 190.1617% | -1.1732 |
| Previous-day seasonal naive | 4.2526 | 9.4943 | 170.3134% | -0.8874 |
| Random Forest | 3.4067 | 6.7674 | 136.4371% | 0.0410 |
| Extra Trees | 3.3343 | 6.7557 | 133.5358% | 0.0444 |
| Histogram Gradient Boosting | 3.4323 | 6.6892 | 137.4602% | 0.0631 |

The validation-selected estimator remains selected even though Extra Trees has
lower test MAE; the test set is not used to change that choice. Test WAPE above
100% and R² near zero indicate weak predictive skill for this sparse,
constructed target. Treat this as a reproducible exploratory experiment, not
an operational charging-demand or station-load forecast. The generated report
is `artifacts/reports/jiaxing_post_77_evaluation.json`.

## ChargePlaceScotland recorded session-start energy

### Source and target

- Zenodo record v2, DOI [10.5281/zenodo.19645933](https://doi.org/10.5281/zenodo.19645933),
  licensed CC BY 4.0.
- Publisher-checksummed master archive, MD5
  `a8346bf6ae9dd1efd76bab11d62fc26f`.
- The source contains 3,965,772 session records associated with 3,357 CPIDs,
  from 2022-10-01 through 2025-04-30. It has 64 calendar dates without
  records, including the full month of March 2025. Of the source `Duration`
  values, 101,357 do not match the simple duration format; duration is not used
  to define this target.
- Target: sum of each session's reported `Consumed(kWh)` in the 15-minute bin
  containing its start timestamp. The target is **recorded session-start
  energy**; it is not the energy delivered during that bin, metered station
  power, or demand for an individual station.

The experiment uses one continuous source window to avoid filling absent source
days as zeros: training begins 2024-02-08 and ends 2024-12-31. The source gap
from 2024-02-04 through 2024-02-07 is therefore excluded. The untouched forward
holdout is 2025-01-01 through 2025-02-28 (5,664 quarter-hour bins); March and
April 2025 are not part of this evaluation. The full requested window is
validated for daily source coverage before aggregation. No missing calendar
dates are treated as zero-demand observations.
Within recorded calendar days, empty 15-minute bins are zero recorded
session-start energy; source publication does not independently establish that
every real charging session was captured.

The training window contains 30,816 supervised bins after the one-week feature
lookback. Three expanding chronological validation folds select the model;
the final estimator is refit on all training-window observations. The
Jan–Feb 2025 holdout is not used for model selection.

### Measured performance and interpretation

Mean MAE across the three training-window rolling-origin folds:

| Model | Mean fold MAE (kWh associated with starts/bin) |
|---|---:|
| Previous-interval persistence | 173.1244 |
| Previous-day seasonal naive | 194.4370 |
| Random Forest | 131.6260 |
| Extra Trees | 130.5851 |
| Histogram Gradient Boosting | 130.6325 |

Forward holdout results:

| Model | Test MAE (kWh/bin) | RMSE (kWh/bin) | WAPE | R² |
|---|---:|---:|---:|---:|
| Previous-interval persistence | 178.3546 | 248.4130 | 21.8854% | 0.8393 |
| Previous-day seasonal naive | 210.2553 | 315.2690 | 25.7998% | 0.7412 |
| Extra Trees | 132.3919 | 183.6853 | 16.2454% | 0.9122 |

Extra Trees was selected on rolling validation and improved on both baselines
for this two-month recorded-session target. This does **not** show that the
MP-EVData A1 model is better, that Scotland session energy is station power,
or that the result will generalize to other time periods or locations. It is a
separate research experiment and has no inference route in the A1 API. The
report is `artifacts/reports/scotland_session_start_energy.json`.

## Reproduction and limitations

Run `python scripts/run_experiment.py` for MP-EVData A1 and
`python scripts/run_jiaxing_experiment.py` or
`python scripts/run_scotland_experiment.py` for their separate transaction
experiments. Each script writes a JSON report, serialized local model, and
plots under `artifacts/`; downloaded source data and generated artifacts are
excluded from Git.

Neither experiment uses weather, price, infrastructure, or another dataset as
a feature. The MP-EVData API is only compatible with its A1 kW artifact; a
Jiaxing session-energy model is intentionally rejected by that API. The
Figshare records report no license, so users must check publisher terms before
redistribution or external reuse.
