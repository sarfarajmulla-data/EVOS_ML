# Changelog

## 1.2.0 (December 2026)

History older than 23 hours now uses the settled published values. The forest
moved little (79.7 to 79.3 kW); previous-day and previous-week improved (110 to
103 kW and 112 to 106 kW), so the comparison is fairer. Chosen on validation
months. The model file is compressed harder (57 to 53 MB).

## 1.1.0 (December 2026)

Fixed look-ahead found by the independent audit: version 1.0.0 took its history
from the published profile, which depends on when sessions end. The history is
now rebuilt as known at issue time. Scores are not comparable with 1.0.0.

Review also found that a weighted mix of the baselines nearly ties the model;
see the final report. The input limit is five times a station's largest pre-test
value (twice rejected 27% of station A10's readings).

Also: all baselines must be beaten for approval and station eligibility; India
timestamps with an offset are converted to IST and offsets are refused for
research stations (1.0.0 silently dropped them); implausibly large and future
observations are rejected; network responses include data-quality information.

## 1.0.0 (December 2026, not released)

Added: four-horizon station forecaster (baselines, Linear Regression, Random
Forest) with a saved model and evaluation; India station registry from the Open
Charge Map export (and an ID-paged API reader); generic interval-data loader;
`/v1` model, station, forecast, coverage and evaluation endpoints; new
documentation and tests.

Changed: `GET /v1/model` now describes the final forecaster (the old A1 metadata
stays at `/metadata`). `/predict`, `/v1/predict` and `/metadata` are deprecated.

Kept: earlier experiments, their scripts and tests, unchanged. Old documents
moved to `docs/history/`.

Found: the previous A1 "forward test" (60 kW against persistence's 4 kW) used
1 January 2025, which in this session-derived dataset contains only the ends of
2024 sessions. It does not measure forecasting skill.
