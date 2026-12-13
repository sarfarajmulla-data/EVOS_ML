# Forecasting methodology

Code: `src/evos_ml/training/multi_horizon.py`.

## Target

Average charging power (kW) per station for each of the next four 15-minute
intervals. With MP-EVData this is **session-derived** average power. For real
interval energy, kW = kWh in the interval x 4. Session totals are never treated
as energy of one interval by this pipeline, and rated charger power is never
used as demand.

## Data preparation

1. Download and check the source checksum.
2. Keep 2024 only; put each station on a 15-minute grid. Missing slots stay
   missing (never zero). Duplicates, negative or non-finite values are errors.
3. A row is built only if the previous 672 slots (7 days) and the next 4 are all
   present. Rows never bridge a gap.
4. Timestamps are interval starts. The forecast is issued after slot `t` ends.

## What the history contains at issue time

`src/evos_ml/data_processing/sessions.py`. MP-EVData's published kW spreads a
session's energy over its whole connection and books each 15-minute chunk to the
slot where it starts. Both use information that arrives after the issue time, so
features and baselines do **not** read the published values. At issue time T:

* sessions that have ended: their real average power;
* sessions still connected: energy / connected hours over all sessions that had
  ended by T;
* each value sits in the slots where it physically occurs;
* slots at least 23 hours old use the published value, since their sessions have
  ended (2 sessions of about 540,000 lasted longer).

Training, validation and test all use this. The targets stay the published
values. `scripts/train_final.py` first rebuilds the published profile from the
session file (mean error under 0.03 kW per station) to prove they are the same
data.

A live client must send history built the same way, or metered power.

## Features (14)

All use that history at or before `t`: power at `t`, `t-1`, `t-4`; power one day and
one week before the first and last target; means of the last 1 h and 24 h (these
nine divided by the 7-day mean, at least 1 kW); the 7-day mean in kW; hour as
sine and cosine; day of week; weekend flag. Station IDs are not features.

The learned target is `(future kW - kW at t) / 7-day mean`. Outputs are turned
back into kW and clipped to between zero and five times the station's largest
pre-test value.

## Candidates

| Candidate | Definition |
|---|---|
| Persistence | `y(t)` for all four slots |
| Previous day | `y(t+h-96)` |
| Previous week | `y(t+h-672)` |
| Linear Regression | scikit-learn defaults |
| Random Forest | 100 trees, `max_samples=0.5`; grid `min_samples_leaf` 10/50 x `max_features` 0.5/1.0 |

One multi-output model predicts all four horizons. Separate per-horizon models
were not compared. No station-specific models were trained.

## Splits

| Role | Issue times | Training data |
|---|---|---|
| Validation 1 | August 2024 | before August |
| Validation 2 | September | before September |
| Validation 3 | October | before October |
| Test | November-December | January-October |

Training rows are kept only if their last target falls before the cut-off. All
stations share the same calendar cut-offs.

**Selection:** lowest mean, over stations and horizons, of
`MAE(model) / MAE(persistence)` across the three validation months. The test
months were not used to choose anything.

**Station eligibility:** a station is `forecast_available` when the selected
model's validation error there is no larger than that of all three baselines;
otherwise `model_not_validated`.

The eligibility rule was tightened from "beats persistence" to "beats all three"
after the test months had been seen (version 1.1.0).

**Held-out station test:** train on the other seven stations' January-October,
test on the held-out station's November-December. The forecaster still needs
that station's own last seven days.

**Final artifact:** the exact model trained on January-October that was tested.
It is not refitted on the test months.

## Aggregation

For one issue time, sum the individual predictions of eligible stations. Report
contributing and registered counts and coverage. No scaling for missing stations.
