# Model card: evos-mh-1.2.0

| | |
|---|---|
| Model | scikit-learn `RandomForestRegressor`, four outputs |
| Predicts | Average station power (kW) in each of the next four 15-minute slots |
| Needs | 672 consecutive past 15-minute values of the same station, as known at issue time |
| Trained on | MP-EVData, eight Shanghai stations, January-October 2024 |
| Tested on | Same stations, November-December 2024 |
| Result | MAE 79.3 kW against 103.1 kW for the best single baseline, but only level with a weighted mix of baselines at 80.7 kW ([details](FINAL_MODEL_REPORT.md)) |
| Status | Research. Not operationally approved |

## Intended use

Coursework, demonstrations and research on short-term station-load forecasting.

## Do not use for

* Any Indian station or any national, state or city total.
* Dispatch, billing, safety or grid decisions.
* Stations or station types it was not tested on.
* History taken from completed session records after the fact: that leaks the
  future and will look better than reality.

## Limits

* The target is derived from sessions, not metered, and keeps the publisher's
  placement of energy.
* Cars still connected are assumed to draw the average of earlier sessions. A
  real meter would give different history, and the model has not been tested on it.
* Eight hand-picked stations, one city, one year, two test months. No summer in
  the test period. No festival or holiday handling.
* Errors are large at small stations (A5: WAPE 36-50%).
* No prediction intervals.
* The advantage is mainly at 15 minutes. At 60 minutes a weighted mix of the
  baselines did slightly better.
* The server cannot tell whether history was built from finished session
  records, and accepts any old timestamp. One station's history submitted under
  another station's ID is only rejected if it is far too large.
* No station-specific models were tried. Linear Regression was run with default
  settings only, so it is not the best a linear method could do.
* The data had no gaps, so gap handling is tested only on synthetic data.

## Data rights

MP-EVData is stated as CC BY 4.0 by its publisher (cite Liu et al., *Scientific
Data* 13, 924, 2026). Station records: Open Charge Map contributors, CC BY 4.0.
This repository declares no software licence.

## Safety

The model file is a Joblib pickle. Load only files you built or trust.
