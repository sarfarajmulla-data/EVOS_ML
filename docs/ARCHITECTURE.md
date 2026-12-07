# EVOS ML Engine Architecture

## Data flow

```text
Public source / local environment variable
        |
        v
Source-specific adapters -- raw downloads and API snapshots (never edited)
        |
        v
Validation and profiling reports
        |
        +--> MP-EVData A1 -> 15-minute kW experiment -> A1 model/report
        |                                                    |
        |                                                    v
        |                                    FastAPI (A1 artifact only)
        |
        +--> Jiaxing -> separate session-start-energy experiment
        |
        +--> ChargePlaceScotland -> separate session-start-energy experiment
```

Each adapter keeps its own source identifiers, dates, units, and access
limitations. Raw files and generated artifacts live under `data/` and
`artifacts/`, both ignored by Git. Where the source provides them, acquisition
manifests record publisher checksums, dataset version, DOI, license metadata,
and acquisition time. The source-status report distinguishes available,
unavailable, and blocked integrations.

Beijing, Jiaxing, ChargePlaceScotland, IEEE, India, Open Charge Map, NASA
POWER, and PVGIS data are not joined with the MP-EVData table. Jiaxing and
ChargePlaceScotland have distinct session-start-energy experiments, not power
forecasts. A shared city name is not proof that two stations, chargers, or
coordinates are the same physical asset.

## Forecast experiment

The current experimental model is specific to MP-EVData station A1. Source
profile values are checked and filtered to 2024, then transformed into a
one-step-ahead data table. Features only use historical load or the target
timestamp's known calendar position. Candidate selection uses three
expanding-window chronological validation folds. A single later date is
reported as a limited forward diagnostic and is not used for model selection;
it does not yet establish operational accuracy.

The selected estimator and its provenance are stored together in one local
Joblib bundle. Only locally produced, trusted model files should be loaded:
Joblib files can execute code when loaded and must never be accepted from
untrusted users.

## API lifecycle

`scripts/start_api.py` loads local environment settings and starts Uvicorn.
FastAPI loads an existing model during application startup and keeps one cached
bundle for requests. If no trained artifact exists, the service stays available
for health checks but prediction/metadata requests return HTTP 503; it never
substitutes a fabricated forecast.

`GET /health` reports service and model-loaded state. `GET /v1/model` (also
available as `/metadata`) returns the selected model and provenance.
`POST /v1/predict` (also `/predict`) accepts one A1 history, while
`POST /predict/batch` accepts up to 100. A missing model leaves the health
route available and makes prediction/metadata routes return HTTP 503. A
present but incompatible artifact fails application startup rather than being
silently replaced. The service binds to localhost by default and has no
authentication; it must not be exposed to untrusted networks without
additional security controls.

## Future Node.js connection

The future Node.js backend can call the service over HTTP as documented in the
[integration guide](./INTEGRATION_GUIDE.md). The ML service only forecasts
load; EVOS's deterministic operational engine must still enforce physical,
availability, and safety constraints. No Node.js project files are imported
or modified here.
