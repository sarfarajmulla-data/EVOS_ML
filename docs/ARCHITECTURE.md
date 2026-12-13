# Architecture

EVOS_ML is a standalone Python service. It is **not connected** to the EVOS web
application.

```mermaid
flowchart TD
  OCM[Open Charge Map export or API] --> SYNC[scripts/sync_stations.py]
  SYNC --> REG[(SQLite station registry)]
  MP[MP-EVData 15-minute profiles] --> VAL[Validation: grid, gaps, units]
  SES[MP-EVData sessions] --> ASOF[History as known at issue time]
  ASOF --> FEAT
  CSV[Future interval CSV with real station data] --> VAL
  VAL --> FEAT[Features from the last 7 days]
  FEAT --> TRAIN[scripts/train_final.py: baselines, Linear Regression, Random Forest]
  TRAIN --> ART[(artifacts/final)]
  ART --> API[FastAPI /v1]
  REG --> API
  API --> ONE[Station forecast: 4 x 15 min]
  ONE --> NET[Eligible-station aggregate]
```

## Modules

| Path (under `src/evos_ml/`) | Job |
|---|---|
| `ingestion/open_charge_map.py` | Read the OCM export, or page the OCM API by ascending ID |
| `registry.py` | Station table, source mappings, eligibility status, sync reports |
| `data_processing/mp_evdata.py` | Read the MP-EVData workbook |
| `data_processing/sessions.py` | History as known at issue time, from session records |
| `data_processing/intervals.py` | Generic `station_id,timestamp,power_kw` CSV, kWh conversion, time zones, gaps |
| `training/multi_horizon.py` | Features, baselines, models, evaluation |
| `forecaster.py` | Load the model, check eligibility, predict, aggregate |
| `api/forecast_routes.py` | `/v1` endpoints |

Earlier experiments (`training/forecasting.py`, `training/daily_sessions.py`,
their routes and scripts) are kept for reproducibility and are not used by the
final forecaster. `/predict`, `/v1/predict` and `/metadata` are marked
deprecated. `/v1/model` now describes the final model.

## Station identity

* India registry IDs are `evos-in-<OCM ID>`.
* Research stations are `mpev:A1` and so on. They are in Shanghai and are never
  mapped to an Indian station.
* A source station is linked to a registry station only through
  `source_mappings`. A link is `unresolved` unless someone records written
  evidence; names, operators, coordinates or power ratings are never enough.

## Endpoints

| Endpoint | Returns |
|---|---|
| `GET /health` | Service and model availability |
| `GET /v1/model` | Model metadata |
| `GET /v1/stations`, `/v1/stations/{id}` | Registry records and eligibility |
| `POST /v1/forecast/station` | Four predictions for one station |
| `POST /v1/forecast/batch` | Up to 100 stations; each succeeds or fails separately |
| `POST /v1/forecast/network` | Sum of eligible forecasts for `india` (optionally state/city) or `research` |
| `GET /v1/coverage` | Registry and forecast coverage |
| `GET /v1/evaluation` | The evaluation report saved with the model |

A request carries exactly 672 timestamps and 672 kW values, oldest first, each
timestamp being the **start** of a finished 15-minute interval. Errors come back
as `{"detail": {"code": ..., "message": ...}}`: `unknown_station` (404),
`model_unavailable` and `invalid_artifact` (503), and 422 for
`insufficient_history`, `missing_intervals`, `invalid_timestamp`,
`invalid_value` (including `NaN`), `invalid_units`, `implausible_value`,
`no_usage_data`, `mapping_unverified`, `model_not_validated`,
`misaligned_timestamps` and `duplicate_station`. Wrong JSON shapes are rejected
by request validation.

Timestamps are station-local clock time. Indian stations may send offsets, which
are converted to IST; research stations have no declared zone, so offsets are
refused. History above five times a station's largest training value is rejected.

The unit check only rejects values above 50,000 kW. A watt value below that
limit cannot be told apart from a large kW value; send kW.

## Relation to the EVOS application

The app's forecast screen currently relabels its own simulation
(`profile-baseline 0.1 (not a trained model)`). Its scheduling and energy engine
models **one depot**. A network total from this service is a different quantity
and must not be fed into one site's dispatch unless the forecast stations are
verified to belong to that site. The app's forecast covers a 24-hour day and
site load plus solar; this service covers one hour of station charging load.
Connecting them is future work.
