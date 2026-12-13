# Final model report: evos-mh-1.2.0

Numbers come from `artifacts/final/evaluation.json`.

**Outcome:** Random Forest beats all three baselines and Linear Regression on
November-December 2024. Its lead over a tuned mix of those baselines can be
close to nothing (see below). It is a research model and is **not** operationally
approved.

Artifact: `artifacts/final/evos_forecaster.joblib`, SHA-256
`08ef4c58592d8aa8464857ea4a5bcabfb67d4358a099ba2c710fa2a546d72c65`.
202,920 training rows, 46,816 test rows, eight stations. Selected settings:
100 trees, `min_samples_leaf=10`, `max_features=0.5`, `max_samples=0.5`.

## Selection (August-October validation)

Mean MAE ratio against persistence, lower is better:

| Random Forest | Linear Regression | Persistence | Previous day | Previous week |
|---|---|---|---|---|
| **0.688** | 0.800 | 1.000 | 1.060 | 1.092 |

## Test, all stations pooled

| Method | MAE kW | RMSE kW | WAPE % | R² | Ratio |
|---|---|---|---|---|---|
| **Random Forest** | **79.3** | **149.3** | **18.9** | **0.98** | **0.658** |
| Previous day | 103.1 | 199.6 | 24.6 | 0.96 | 1.032 |
| Linear Regression | 103.6 | 261.3 | 24.7 | 0.93 | 0.780 |
| Previous week | 105.8 | 210.9 | 25.2 | 0.95 | 1.028 |
| Persistence | 173.3 | 544.4 | 41.3 | 0.68 | 1.000 |

R² is high mostly because stations differ greatly in size; do not read it as
accuracy. Persistence is weak because the power of still-connected cars must be
assumed, so compare with "previous day" as well.

## How large is the advantage, really?

A weighted mix of the three baselines (weights chosen per station and horizon on
the validation months) scored **80.7 kW** (72.4 / 80.8 / 84.1 / 85.6 by
horizon). Random Forest's 79.3 kW is **essentially tied** with it: the difference
is -1.4 kW with a 95% interval of -4.0 to +1.4 kW (7-day block bootstrap). The
forest is clearly ahead at 15 minutes and slightly behind at 60. The mix was
devised during review, after the test months had been seen, so it is a reference
and not a candidate. Do not read "79 against 103 kW" as the whole story.

## By horizon: MAE kW

| Method | 15 min | 30 min | 45 min | 60 min |
|---|---|---|---|---|
| **Random Forest** | **66.7** | **79.0** | **84.7** | **86.7** |
| Linear Regression | 80.6 | 111.2 | 118.6 | 104.0 |
| Previous day | 103.1 | 103.1 | 103.1 | 103.1 |
| Previous week | 105.8 | 105.8 | 105.8 | 105.8 |
| Persistence | 110.4 | 156.4 | 196.1 | 230.2 |

Random Forest absolute-error percentiles: median 36 kW, 90th 205, 95th 292,
99th 577 kW.

## By station (Random Forest, test)

| Station | Type | Ratio | MAE 15 / 60 min kW | WAPE 15 / 60 min % | Held-out ratio |
|---|---|---|---|---|---|
| A1 | Taxi | 0.70 | 71.7 / 94.2 | 27 / 35 | 0.73 |
| A2 | Taxi | 0.58 | 99.2 / 128.0 | 17 / 22 | 0.64 |
| A3 | Bus depot | 0.36 | 78.6 / 89.6 | 16 / 18 | 0.70 |
| A4 | Bus depot | 0.25 | 100.5 / 126.3 | 9 / 11 | 0.40 |
| A5 | Residential | 0.87 | 3.3 / 4.5 | 36 / 50 | **1.10** |
| A6 | Residential | 0.88 | 5.0 / 6.8 | 19 / 26 | **1.02** |
| A9 | Heavy truck | 0.89 | 117.2 / 158.1 | 20 / 27 | 0.99 |
| A10 | Heavy truck | 0.74 | 57.9 / 86.0 | 24 / 36 | 0.73 |

"Held-out" means the station was left out of training. Above 1 is worse than
persistence, so transfer to unseen stations is **not** demonstrated, especially
for small ones.

## Network aggregate (sum of eight stations)

| Method | WAPE % at 15 / 30 / 45 / 60 min |
|---|---|
| **Random Forest** | **7.7 / 9.2 / 10.0 / 10.2** |
| Linear Regression | 11.0 / 17.2 / 18.3 / 14.0 |
| Previous day | 12.3 / 12.3 / 12.3 / 12.3 |
| Persistence | 18.7 / 27.9 / 36.2 / 43.7 |

This is a group of Chinese research stations, not an Indian or city total. India:
1,872 registered stations, 0 eligible, no aggregate.

## Version history of the result

| Version | Random Forest MAE | What changed |
|---|---|---|
| 1.0.0 | 73.8 kW, **withdrawn** | History looked ahead |
| 1.1.0 | 79.7 kW | History rebuilt as known at issue time |
| 1.2.0 | 79.3 kW | Values over 23 hours old use the settled record, which made the simple baselines stronger and fairer |

The test months had been seen before 1.1.0 and 1.2.0, so these are not
first-look results. Both changes were decided on validation data or as
correctness fixes.

## Previous experiments

Re-running the old A1 script gave persistence 4.12 kW and the learned model
61.3 kW (documented earlier as 60.1). Its test day, 1 January 2025, averages
about 8 kW because only the ends of 2024 sessions remain. The result is an
artifact of the test period. Older reports are in [history](history/).
