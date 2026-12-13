# EVOS ML Engine

Forecasts how much power an EV charging station will draw over the next hour,
keeps a registry of Indian charging stations, and adds station forecasts together
without inventing the missing ones. It is the machine-learning side of **EVOS**
(Electric Vehicles Operations & Sustainability).

> **Status: research model.** Trained and tested on eight charging stations in a
> Chinese city, using power calculated from charging sessions. **No Indian
> station has a forecast**, because no Indian usage data was available.

## What was built

| Part | What it does |
|---|---|
| Forecasting model | Random Forest giving power (kW) for the next 15, 30, 45 and 60 minutes |
| Honest comparison | Against Linear Regression and three simple rules, on months the model never trained on |
| Station registry | 1,872 Indian stations from Open Charge Map, each with an eligibility status |
| Aggregation | Network, state or city totals of eligible stations only, with coverage |
| API | FastAPI endpoints for stations, forecasts, totals, coverage and evaluation |
| Quality | Automated tests, lint, an independent leakage audit ([report](reports/independent_evaluation_report.md)) |

## How it helps EVOS

EVOS explains depot operations: which vehicle charges where, when, and why.
Today its forecast screen relabels its own simulation; it is not a trained model.
This service adds:

* **A trained next-hour forecast** to show beside the simulation, so an operator
  can see a rise in charging load before it happens.
* **A planning input** for scheduling and energy dispatch, once a site has its
  own measured data.
* **A real station directory for India**, with connectors and power ratings.
* **Honest availability**: a station without evidence says why it has no forecast.

What it cannot do yet: forecast your depot or any Indian station. That needs
several months of 15-minute readings from that site, then retraining.

## The algorithms

**Problem type:** regression (predicting a number) on a time series.

**1. Features (clues known now).** Power now, 15 minutes and 1 hour ago; the same
times yesterday and last week; the average of the last hour, day and week; hour,
day of week, weekend. Power clues are divided by the station's weekly average, so
a 10 kW station and a 1,000 kW station can share one model.

**2. Target.** The *change* from the current power for each of the next four
slots, in the same units.

**3. Decision tree.** A chain of yes/no questions ("was yesterday's next hour
much higher than now?") ending in a predicted change. Splits are chosen to make
the examples in each group as similar as possible.

**4. Random Forest.** 100 trees, each grown on a random half of the examples and
looking at a random half of the clues at each split. The forecast is their
average, which cancels out much of each tree's error.

```
tree 1: +0.20 |
tree 2: +0.30 |-> average +0.25 -> power now + 0.25 x weekly average = forecast
tree 3: +0.25 |
```

**5. Comparisons.** Linear Regression (a weighted sum of the clues) and three
rules: same as now, same time yesterday, same time last week.

**6. Splitting by time.** Never shuffled. The model is chosen on August, September
and October, each trained only on earlier months, then tested on
November-December.

**7. Network total.** The sum of eligible station forecasts for one moment.
Missing stations are never scaled up.

New to this? Read the [beginner's guide](docs/BEGINNER_GUIDE.md).

## Results

November-December 2024, average error in kW. Lower is better.

| Method | Overall | 15 / 30 / 45 / 60 min |
|---|---|---|
| **Random Forest** | **79.3** | 67 / 79 / 85 / 87 |
| Same time yesterday | 103.1 | 103 / 103 / 103 / 103 |
| Linear Regression | 103.6 | 81 / 111 / 119 / 104 |
| Same time last week | 105.8 | 106 / 106 / 106 / 106 |
| Same as now | 173.3 | 110 / 156 / 196 / 230 |

**Read before quoting.** A weighted mix of the three simple rules, tried during
review, scored 80.7 kW: a statistical tie. The forest is clearly ahead mainly at
15 minutes. When a station is left out of training it does worse than "same as
now" at the two small residential stations. Full
[report](docs/FINAL_MODEL_REPORT.md) and [model card](docs/MODEL_CARD.md).

## System

```mermaid
flowchart TD
  A[Open Charge Map and load data] --> B[Ingestion and validation]
  B --> C[Station registry and source mapping]
  B --> D[15-minute history as known at issue time]
  D --> E[Features]
  E --> F[Random Forest]
  F --> G[Station forecasts]
  C --> G
  G --> H[Eligible-station total]
  F --> I[Evaluation]
  H --> J[FastAPI /v1]
  J --> K[EVOS web app backend]
```

## Quick start

PowerShell, Python 3.11 or newer, git.

The saved model in `artifacts/final/` was built with scikit-learn 1.10.0 and
loads only with that release line, which needs **Python 3.12 or newer**. On
Python 3.11 the code and tests work, but train your own model file first.

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python -m pip install -e ".[dev]"
```

```powershell
git clone --depth 1 --filter=blob:none --sparse https://github.com/openchargemap/ocm-export.git data/raw/open_charge_map/ocm-export
```

```powershell
git -C data/raw/open_charge_map/ocm-export sparse-checkout set data/IN
```

```powershell
.\.venv\Scripts\python scripts/sync_stations.py
```

Download the data, train and evaluate into a new folder (about 10 minutes):

```powershell
.\.venv\Scripts\python scripts/train_final.py --output-dir artifacts/audit_runs/repeat
```

Forecast with the saved model, start the API, run the checks:

```powershell
.\.venv\Scripts\python scripts/predict.py --station mpev:A3
```

```powershell
.\.venv\Scripts\python scripts/start_api.py
```

```powershell
.\.venv\Scripts\python -m pytest -q
```

```powershell
.\.venv\Scripts\python -m ruff check .
```

The API runs on `http://127.0.0.1:8000` (interactive docs at `/docs`). It has no
authentication: keep it on your machine or a private network. `predict.py` needs
the data files that training downloads.

## API

| Endpoint | Returns |
|---|---|
| `POST /v1/forecast/station` | Four forecasts for one station from its last 672 readings |
| `POST /v1/forecast/batch`, `/network` | Many stations, or their eligible total |
| `GET /v1/stations`, `/v1/coverage` | Indian station registry and forecast coverage |
| `GET /v1/replay/{station_id}` | Held-out test forecasts beside what happened (needs local training) |
| `GET /v1/model`, `/v1/evaluation`, `/health` | Model details, test results, service state |

## What is missing

Measured 15-minute load from Indian stations, a verified link between those data
and the registry, and recent readings at prediction time.
[Resource gaps](docs/RESOURCE_GAPS.md).

## Documentation

[Beginner's guide](docs/BEGINNER_GUIDE.md) ·
[Methodology](docs/FORECASTING_METHODOLOGY.md) ·
[Architecture and API](docs/ARCHITECTURE.md) ·
[Datasets](docs/DATASET_REGISTER.md) ·
[Model card](docs/MODEL_CARD.md) ·
[Final report](docs/FINAL_MODEL_REPORT.md) ·
[Reproducibility](docs/REPRODUCIBILITY.md) ·
[Changelog](docs/CHANGELOG.md) ·
[Earlier experiments](docs/history/)

## Data and licence

Station data © Open Charge Map contributors, CC BY 4.0. Load data: MP-EVData
(Liu et al., *Scientific Data* 13, 924, 2026), stated as CC BY 4.0 by its
publisher. Raw datasets are not committed. This repository declares no software
licence of its own.
