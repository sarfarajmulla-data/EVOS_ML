# EVOS ML Engine

A reproducible Python service and set of experiments for electric-vehicle (EV)
charging data. Each experiment has its own source, target definition, units, and
chronological evaluation. Session energy, infrastructure listings, and modeled
weather/solar data are not treated as measured station power.

> **Research status:** this is a working forecasting prototype, not a
> production-ready or high-accuracy operational forecaster. The MP-EVData A1
> model performed substantially worse than persistence on the only available
> forward day. Results below report that limitation rather than hiding it.

## What is implemented

| Experiment | Forecast target | Chronological result | Intended use |
|---|---|---|---|
| MP-EVData A1 | Next 15-minute station-level power (`kW`) | HGB rolling-fold MAE: `60.11 kW`; API-aligned 2025-01-01 MAE `60.13 kW` vs persistence `4.12 kW` | Research baseline only; **not ready for operational use** |
| Jiaxing post 77 | Session `kWh` associated with starts in a 15-minute bin | Test WAPE `137.46%`, R² `0.063` | Weak exploratory session-start-energy pilot |
| ChargePlaceScotland | Recorded session-start `kWh` summed by 15-minute bin | Jan–Feb 2025 holdout: Extra Trees MAE `132.39 kWh/bin`, WAPE `16.25%`; persistence MAE `178.35 kWh/bin`, WAPE `21.89%` | Separate recorded-session-energy experiment; **not station load** |
| GridCharge | Reported session `kWh` summed by source start date | May–July 2025 holdout: Extra Trees MAE `13,234.57 kWh/day`, WAPE `14.09%`; four-week weekday baseline MAE `13,534.65 kWh/day` | Source-specific research model; only `2.2%` better MAE than the strongest simple test baseline |
| IEEE transactions | Reported session `kWh` summed by source start date | Jul. 25–Sep. 30, 2022 holdout: Random Forest MAE `497.56 kWh/day`, WAPE `11.83%`; four-week weekday baseline MAE `538.10 kWh/day` | Separate one-year research experiment; geography is unspecified in the CSV |

These targets are not interchangeable. The MP-EVData inference API only loads
the A1 power artifact. Session-energy routes are explicitly separate and return
daily reported session-start energy, never station power.

See [model evaluation](docs/MODEL_EVALUATION.md) for methods, splits, all
reported metrics, and limitations; [dataset notes](docs/DATASETS.md) for
provenance and source-use decisions.

## Quick start

Requires Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The
development requirements install the package in editable mode, test tools, and
the configured linter. The canonical dependency declarations live in
[`pyproject.toml`](pyproject.toml).

## Reproduce the experiments

The scripts acquire versioned source files when needed, verify published
checksums where available, and write reports/models/plots under ignored local
directories. Network access is required on a first run.

### MP-EVData A1 station power

```bash
python scripts/run_experiment.py --output-root artifacts/audit_runs/my-a1-run
```

Uses the 2024 A1 15-minute `power` profile for training and model selection,
then evaluates on the next available day, 2025-01-01. It compares persistence,
previous-day seasonal persistence, Random Forest, Extra Trees, and Histogram
Gradient Boosting using expanding chronological validation windows. A2 is used
only as aligned historical training data; it did not demonstrate a validation
improvement over A1-only training. See the [full evaluation](docs/MODEL_EVALUATION.md).
The runner refuses to overwrite an existing report or model. Choose a new
output root for each run; set `EVOS_ML_MODEL_PATH` to the new model path when
serving a non-default artifact.

### Jiaxing transaction pilot

```bash
python scripts/run_jiaxing_experiment.py
```

This independent experiment predicts the reported session energy associated
with starts in each 15-minute bin for charging post 77. It does **not** predict
energy delivered during the interval or measured station kW. Its held-out
performance is weak; it is retained as a transparent research pilot, not an
operational forecast.

### ChargePlaceScotland session-start energy

```bash
python scripts/run_scotland_experiment.py
```

Downloads the versioned 75.7 MB archive, profiles its records in chunks, and
trains a separate recorded-session-energy experiment. Training uses the
continuous source window 2024-02-08 through 2024-12-31; the untouched forward
holdout is 2025-01-01 through 2025-02-28. Dates absent from the source are
never silently filled as zero-demand days. March 2025 is absent and is excluded.
This model predicts recorded total session kWh assigned to the interval in
which sessions start—not interval-delivered energy or station power.
An empty interval means no session start was recorded in the source; it does
not prove that no real charging occurred or that every session was captured.

### Additional daily session-energy experiments

```bash
python scripts/run_expanded_experiments.py --output-root artifacts/audit_runs/my-run
```

This reproducible command acquires checksum/revision-verified GridCharge and
IEEE-associated Figshare data, profiles the datasets, runs three expanding
chronological validation windows, evaluates a separate forward holdout for
each source, then refits the selected model on all available data for its
source-specific inference artifact. It also profiles Zenodo record 18727698
and measures event overlap against the existing ChargePlaceScotland source
without treating shared events as independent training data. The older
ChargePlaceScotland archive is acquired as an overlap reference if it is not
already present. ACN-Data remains unavailable until a registered API token is
configured; the pipeline does not fabricate current-to-power conversions.

The script writes source profiles and evaluation JSON to
`<output-root>/reports/`, and separate Joblib bundles to
`<output-root>/models/`. Choose a new output-root for each run: the runner
refuses to overwrite existing reports or models so the published benchmark is
preserved. To serve models from a non-default output root, configure
`EVOS_ML_GRIDCHARGE_MODEL_PATH` and `EVOS_ML_IEEE_MODEL_PATH`.
GridCharge session energy uses the `Consumed(kWh)` field; the IEEE experiment
uses the publisher's `Demand` field. Both targets are aggregated by the source
session-start calendar date. Missing calendar dates are never zero-filled.
Their scores do not validate or improve the MP-EVData A1 kW forecast. See
[dataset notes](docs/DATASETS.md) and [full evaluations](docs/MODEL_EVALUATION.md)
for data-quality decisions and limitations.

### Source acquisition audit

```bash
python scripts/download_data.py
```

Attempts each configured source independently and writes
`artifacts/reports/source_status.json`. Some sources are reference/enrichment
only; acquisition does not imply they are valid training labels. Open Charge
Map requires a private `OPEN_CHARGE_MAP_API_KEY`; without one its unavailable
status is recorded.

## Run the prediction API

Train the MP-EVData experiment first, then start the service:

```bash
python scripts/run_experiment.py --output-root artifacts/audit_runs/my-a1-run
EVOS_ML_MODEL_PATH=artifacts/audit_runs/my-a1-run/models/mp_evdata_a1.joblib \
  python scripts/start_api.py
```

The service binds to `127.0.0.1:8000`. Interactive OpenAPI docs are at
<http://127.0.0.1:8000/docs>.

| Method and route | Purpose |
|---|---|
| `GET /health` | Service liveness and per-model availability |
| `GET /v1/model` | Model and training metadata; `/metadata` is an alias |
| `POST /v1/predict` | One next-interval A1 forecast; `/predict` is an alias |
| `POST /predict/batch` | Up to 100 A1 predictions |
| `GET /v1/session-energy/gridcharge/model` | GridCharge daily session-energy model metadata |
| `POST /v1/session-energy/gridcharge/predict` | GridCharge next-day session-start energy |
| `GET /v1/session-energy/ieee/model` | IEEE daily session-energy model metadata |
| `POST /v1/session-energy/ieee/predict` | IEEE next-day session-start energy |

The request contract requires `station_id: "A1"`, a timezone-naive local-clock
timestamp aligned to a 15-minute boundary, exactly 672 finite A1 load values
in `[0, 5000]` kW, and 672 matching timestamps, oldest first. The timestamps
must be consecutive quarter-hours and the final one must match
`last_observed_at`. These are the latest seven days of observed data; the model
forecasts the next interval only and bounds its result to `[0, 5000]` kW. The
source supplies no timezone, so this API cannot resolve daylight-saving
ambiguities. It validates the submitted times but cannot verify that the
measurements came from A1. It does not retrieve telemetry, predict other
stations, or guarantee grid safety.

Invalid requests return HTTP 422. If the model is missing, metadata and
prediction routes return HTTP 503 while health remains available and reports
`model_available: false`. A present but incompatible artifact fails
application startup explicitly. Set `EVOS_ML_MODEL_PATH` to override the
default `artifacts/models/mp_evdata_a1.joblib` path.

The session-energy endpoints require 28 dated observations from the matching
source, oldest first, each with a `date` and `session_start_energy_kwh` value.
The dates must be consecutive and end on `last_observed_date`; this allows the
API to reject gaps and misordered histories rather than trusting a numeric
array's length. The service validates caller-supplied dates and values but
cannot prove their source provenance. The endpoints forecast the next source
calendar date. Do not send another dataset's history or fill missing source
dates with zeros. These are experimental aggregate targets, not station-level
predictions. Override their artifact paths with
`EVOS_ML_GRIDCHARGE_MODEL_PATH` and `EVOS_ML_IEEE_MODEL_PATH`. All API routes
are unauthenticated and bind locally by default; do not expose them publicly
without adding appropriate access controls.

See the [integration guide](docs/INTEGRATION_GUIDE.md) for a Node.js example.
Use current A1-compatible measurements in requests; the API does not fetch or
validate that an external feed belongs to station A1.

## Data, artifacts, and credentials

- Downloaded source data is kept under `data/raw/`; generated models and
  reports are under `artifacts/`. These are ignored by Git and must be
  regenerated locally.
- Data rights vary by source. Some records do not specify a license. Check
  publisher terms before reuse or redistribution; this repository does not
  redistribute the datasets.
- No software license is declared for this repository. Obtain the project
  owner's permission before redistributing or incorporating its code.
- A new Open Charge Map credential belongs in a private environment variable
  or a local, untracked `.env` copied from [`.env.example`](.env.example). Never
  put credentials in source, reports, commits, or chat. Revoke any key already
  pasted into a recorded channel and issue a replacement privately.
- Model artifacts use Joblib and must be loaded only from trusted local
  sources.

## Development and quality checks

```bash
ruff check .
pytest -q
```

GitHub Actions runs lint and tests on Python 3.11–3.14 for pushes to `main` and
pull requests. Tests use synthetic fixtures for validation; reported model
metrics come only from the acquired real-data experiments.

## Repository map

```text
src/evos_ml/
  api/               A1 and separate daily session-energy API contracts
  data_processing/   MP-EVData workbook validation and profiling
  ingestion/         Source-specific acquisition, parsing, and validation
  training/          Chronological feature building and model evaluation
scripts/             Reproducible acquisition, experiment, and API entrypoints
tests/               Unit and API contract tests
docs/                Dataset, methodology, architecture, and integration notes
```
