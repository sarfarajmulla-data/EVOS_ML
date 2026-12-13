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
| Histogram Gradient Boosting | 60.1295 | 81.0335 | 737.1255% | -2.4888 |

On A2's same-date holdout, previous-interval persistence achieved 9.0260 kW
MAE while the pooled model achieved 113.3329 kW MAE (152.2950 kW RMSE,
548.3848% WAPE, R² -1.7797). Both station results show that the learned model
does not beat persistence on this forward date. The large errors make this
model unsuitable for operational use without additional representative
chronological data and investigation of holiday/regime behavior.

The original saved 0.1.0 report scored raw HGB outputs before the API's
0–5,000 kW clipping; one A1 holdout prediction was `-31.32 kW`. The corrected
0.2.0 run applies the same bounds during validation and testing as inference.
The selected algorithm and rolling-fold MAE were unchanged, but API-consistent
A1 holdout MAE is `60.1295 kW` (not the original raw `60.4557 kW`). The old
report and model artifacts were preserved; the corrected run was written to a
separate audit output root. Either score remains far worse than persistence.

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
Those historical A1-only figures use the pre-audit scoring path and have not
been recomputed with API-aligned clipping; they are retained as historical
sensitivity evidence, not directly comparable to the corrected pooled result.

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

## GridCharge daily session-start energy

### Source and target

- Hugging Face dataset `djordjebatic/GridCharge`, pinned to revision
  `fd70bf347d6cf8596b7e45d9658cb6d3fd55b7a0`, declared CC BY 4.0.
- All 33 raw monthly session files were acquired and verified against their
  immutable Git blob identifiers. The source has 4,828,929 rows and 5,448 CP
  IDs from 2022-10-01 through 2025-07-31. Exact-row deduplication removes
  27,189 records, leaving 4,801,740.
- The source contains 991 observed dates and 44 dates without records. There
  are no invalid start timestamps, missing `Consumed(kWh)` values, or negative
  energy values. The `Paid(gbp)` field has 1,466 missing values and is not used.
- A deterministic 330-event sample across the monthly files matched 256
  `(CP ID, Start, Consumed(kWh))` keys in the existing ChargePlaceScotland
  archive. This is not a full-file overlap estimate, but it confirms shared
  records; the two releases are never combined as independent training rows.
- Target: sum of source-reported `Consumed(kWh)` for sessions assigned to their
  source start calendar date. The timestamps are timezone-naive and the source
  timezone is undocumented. This is session energy by start date, not energy
  delivered during that day or measured station kW. The processed connector
  series is not used because its energy values are estimated from nominal
  charger power and duration.

### Method and measured performance

The model uses lagged daily energy, rolling means, same-weekday history, and
calendar features from only the preceding 28 consecutive observed dates.
Missing source dates split the series; they are neither treated as zero nor
crossed when generating features. Three expanding validation windows (Nov–Dec
2024, Jan–Feb 2025, and Mar–Apr 2025) select among Random Forest, Extra Trees,
Histogram Gradient Boosting, persistence, previous-week, and four-week
same-weekday baselines. The final holdout is May 1–July 31, 2025 (92 days).
The holdout is evaluated as rolling one-day-ahead predictions, with each newly
observed day available for the next forecast.
Extra Trees has the lowest mean validation MAE at `12,935.75 kWh/day`; the
next-best Random Forest is `13,153.58`.

| Model | Test MAE (kWh/day) | RMSE (kWh/day) | WAPE | R² |
|---|---:|---:|---:|---:|
| Extra Trees | 13,234.57 | 21,704.35 | 14.09% | 0.119 |
| Persistence | 18,261.57 | 33,166.40 | 19.44% | -1.058 |
| Previous-week | 15,270.22 | 30,499.86 | 16.26% | -0.741 |
| Four-week same-weekday mean | 13,534.65 | 22,976.61 | 14.41% | 0.012 |

The selected model improves test MAE by only `2.2%` over the strongest simple
baseline. Its monthly WAPE varies from `9.21%` in July to `20.77%` in June.
This is modest, unstable evidence for this one aggregate source series, not a
reliable operational forecast or a result transferable to another network.

## IEEE-associated daily session-start energy

### Source and target

- Public IEEE PES catalogue record associated with Figshare article 22495141
  v1, DOI [10.6084/m9.figshare.22495141.v1](https://doi.org/10.6084/m9.figshare.22495141.v1).
- The `ChargingRecords.csv` and companion `Code.zip` were downloaded and
  publisher-checksummed. The catalogue states CC BY 4.0, while the Figshare API
  license field is empty; check the publisher terms before redistribution.
- The CSV has 72,856 rows and no missing values in its 13 fields, spans
  2021-09-30–2022-09-30, and covers 2,119 chargers and 14 location categories.
  Its public schema does not reliably establish a city or geographic region.
- Thirteen exact duplicate rows are removed. Validity is checked using the
  full-second `StartDay`/`StartTime` and `EndDay`/`EndTime` fields: 17 intervals
  end before they start and 30 have zero duration, so 47 rows are excluded.
  Another 530 rows have equal minute-precision convenience fields; 500 of
  those have positive second-resolution durations and are retained.
- Target: sum of valid reported `Demand` values by source session `StartDay`,
  interpreted as kWh based on the publisher's accompanying code. This is
  session energy associated with starts per day, not station power or
  energy delivered during the day.

### Method and measured performance

The experiment has 366 observed daily target rows. It uses the same strictly
prior 28-day feature policy and gap handling as GridCharge, but is trained and
evaluated independently. Random Forest, Extra Trees, Histogram Gradient
Boosting, and the same three simple baselines are compared on April, May, and
June 2022 expanding validation windows. Model selection uses only those
windows. The final holdout is July 25–September 30, 2022 (68 days), evaluated
as rolling one-day-ahead predictions with each newly observed day available
for the next forecast.

| Model | Test MAE (kWh/day) | RMSE (kWh/day) | WAPE | R² |
|---|---:|---:|---:|---:|
| Random Forest | 497.56 | 733.66 | 11.83% | 0.157 |
| Persistence | 569.74 | 805.59 | 13.55% | -0.016 |
| Previous-week | 614.69 | 923.80 | 14.62% | -0.337 |
| Four-week same-weekday mean | 538.10 | 807.82 | 12.80% | -0.022 |

Random Forest had the lowest mean validation MAE (`332.42 kWh/day`; the
four-week baseline scored `353.88`). Its holdout MAE is `7.5%` lower than the
best simple baseline, but the holdout is short, the source spans one year, and
R² is only `0.157`. Treat this as a source-specific research result, not a
high-accuracy operational model or a general regional forecast.

## Audit reliability diagnostics for the daily experiments

The original chronological validation windows and selected models were
preserved. As a post-selection audit, every tree candidate was also scored on
the existing final holdout, alongside all three simple baselines. These
additional comparisons did not change model selection. Because the final
holdouts have now been inspected in more detail, future model changes require
a genuinely new future holdout rather than further tuning against these dates.

### GridCharge May–July 2025 holdout

| Candidate or baseline | MAE (kWh/day) | RMSE (kWh/day) | WAPE | R² |
|---|---:|---:|---:|---:|
| Random Forest | 13,758.36 | 22,717.36 | 14.65% | 0.034 |
| Extra Trees (selected on validation) | 13,234.57 | 21,704.35 | 14.09% | 0.119 |
| Histogram Gradient Boosting | 16,793.99 | 24,811.46 | 17.88% | -0.152 |
| Persistence | 18,261.57 | 33,166.40 | 19.44% | -1.058 |
| Previous-week | 15,270.22 | 30,499.86 | 16.26% | -0.741 |
| Four-week same-weekday mean | 13,534.65 | 22,976.61 | 14.41% | 0.012 |

Extra Trees lowers holdout MAE by only `2.2%` versus the strongest simple
baseline on this holdout. Its MAE is `11,465.11` in May, `20,234.85` in June,
and `8,229.57` in July. On weekdays the selected model has MAE `13,888.72`
(66 days); on weekends MAE is `11,574.03` (26 days). The top actual-demand
quartile has MAE `22,212.52`, versus `8,227.07` in the upper-middle quartile.
The selected model's median absolute error is `8,878.62 kWh/day`, its 95th
percentile absolute error is `34,358.58`, and its largest absolute error is
`149,237.32`. The long tail and month-to-month variation limit confidence in
the small aggregate gain.

### IEEE July–September 2022 holdout

| Candidate or baseline | MAE (kWh/day) | RMSE (kWh/day) | WAPE | R² |
|---|---:|---:|---:|---:|
| Random Forest (selected on validation) | 497.56 | 733.66 | 11.83% | 0.157 |
| Extra Trees | 462.40 | 683.06 | 11.00% | 0.269 |
| Histogram Gradient Boosting | 502.28 | 705.78 | 11.94% | 0.220 |
| Persistence | 569.74 | 805.59 | 13.55% | -0.016 |
| Previous-week | 614.69 | 923.80 | 14.62% | -0.337 |
| Four-week same-weekday mean | 538.10 | 807.82 | 12.80% | -0.022 |

Random Forest remained selected because its rolling-validation MAE (`332.42`)
was lower than Extra Trees (`337.28`); the holdout was not used to switch to
Extra Trees, even though its retrospective test MAE is lower. This ranking
change is evidence that model choice is sensitive to the period, not a reason
to retune on the same holdout. The selected Random Forest has weekday MAE
`435.98` (50 days) and weekend MAE `668.62` (18 days). Its lowest actual-demand
quartile has MAE `928.75`, versus `212.17` in the upper-middle quartile.
Its median absolute error is `329.13 kWh/day`, 95th percentile absolute error
`1,247.59`, and maximum absolute error `3,656.23`.

The generated machine-readable reports contain date-level actuals,
predictions, and residuals; candidate and baseline metrics; monthly,
weekday/weekend, and rank-based demand-quartile metrics; and error-distribution
summaries. Demand quartiles are descriptive groups formed from each holdout's
actual values; they are not features and do not influence training or
selection. Prediction intervals are not estimated because these few,
serially-correlated holdout periods cannot establish calibrated coverage.
No formal significance test is claimed. The single, short, time-dependent
holdout per source does not establish that either improvement is statistically
significant or practically stable.

## Zenodo 18727698 comparison and blocked ACN access

The additional Zenodo release is licensed CC BY 4.0 and was checksum-verified.
Its master contains 4,010,149 rows and 3,455 CPIDs over 2022-10-01–2025-04-30,
with 64 dates lacking records. The derived Glasgow modeling table contains
43,807 CPID-days for 96 CPIDs and includes daily sessions and observed weather.
A deterministic sample of 500 events from the earlier ChargePlaceScotland
archive matched 477 records in the new master after normalizing its serialized
time-of-day field. The releases are therefore not counted as independent
training data. The weather table is not used because observed daily weather is
not necessarily available when a forecast is issued.

ACN-Data's official API returned HTTP 401 without registered credentials. No
observations were acquired and no current-to-power conversion was invented.
After access is granted, it should be a separate EVSE-current/session
experiment, not merged into these daily energy targets or the A1 power target.

## Reproduction and limitations

Run `python scripts/run_experiment.py --output-root artifacts/audit_runs/new-run-name`
for MP-EVData A1 and
`python scripts/run_jiaxing_experiment.py` or
`python scripts/run_scotland_experiment.py` for their separate transaction
experiments. Run
`python scripts/run_expanded_experiments.py --output-root artifacts/audit_runs/new-run-name`
to acquire and evaluate GridCharge and IEEE independently, profile Zenodo 18727698, and
regenerate the corresponding daily session-energy artifacts. For every run,
choose an unused output root for the A1, GridCharge, and IEEE runners; they
refuse to overwrite existing benchmark files. Reports contain validation scores,
holdout predictions and metrics. Candidate and subgroup diagnostics on the
existing GridCharge and IEEE holdouts are retrospective; do not use those
periods for further tuning. The serialized inference bundles are refit on all
observed dates **after** holdout evaluation; the holdout does not influence
model selection.
Downloaded source data and generated artifacts are excluded from Git.

Neither experiment uses weather, price, infrastructure, or another dataset as
a feature. The MP-EVData API is only compatible with its A1 kW artifact; a
Jiaxing session-energy model is intentionally rejected by that API. The
source-specific daily APIs require 28 dated, consecutive observations from the
matching dataset, validate oldest-first order and end date, and return only
reported session-start energy. Never fill missing dates with zeros or
interpret these endpoints as station-kW forecasts.
Some Figshare records have incomplete license metadata; check publisher terms
before redistribution or external reuse.
