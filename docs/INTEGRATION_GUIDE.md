# Prediction API Integration Guide

The Python service is independent of the existing EVOS Node.js backend. Start
it after training with `python scripts/start_api.py`; by default it listens on
`http://127.0.0.1:8000`.

## Contract

- `GET /health`: service liveness, A1 model availability, and availability/model
  versions for the separate GridCharge and IEEE models.
- `GET /v1/model`: model name/version, dataset, target, forecast horizon, and
  held-out test metrics (`/metadata` is an alias). Returns `503` if the trained
  model is unavailable.
- `POST /v1/predict`: next 15-minute A1 load forecast.
- `POST /predict/batch`: up to 100 independent next-interval A1 forecasts.

The request requires:

- `station_id`: currently only `"A1"`.
- `last_observed_at`: naive local-clock ISO timestamp, aligned to a 15-minute
  boundary. The source does not provide a timezone.
- `recent_load_kw`: exactly 672 consecutive 15-minute A1 observations, oldest
  first, finite and in `[0, 5000]` kW.
- `recent_observation_timestamps`: 672 timestamps paired by array position with
  `recent_load_kw`; they must be consecutive 15-minute values, oldest first,
  and end at `last_observed_at`.

Successful predictions contain the dataset, target, forecast timestamp,
estimated kW bounded to `[0, 5000]`, model name/version, and horizon. Invalid
inputs return `422`; an absent model returns `503`. The service binds to
localhost by default and has no authentication; do not expose it to an
untrusted network without adding appropriate authentication, transport
security, and request controls.
Timestamp validation checks the submitted sequence, not that the values
actually came from the A1 station or an authoritative telemetry source.

The API is specific to the MP-EVData A1 power artifact. Jiaxing and
ChargePlaceScotland session-start-energy artifacts are not compatible with
this route. If an A1 model file is present but incompatible, application
startup fails with an explicit error rather than serving an unrelated model.

## Separate daily session-energy routes

The GridCharge and IEEE experiments have separate routes and separate model
artifacts:

- `GET /v1/session-energy/gridcharge/model` and
  `POST /v1/session-energy/gridcharge/predict`
- `GET /v1/session-energy/ieee/model` and
  `POST /v1/session-energy/ieee/predict`

Each prediction request requires `last_observed_date` and exactly 28
`recent_observations`, each containing a `date` and
`session_start_energy_kwh`. The dates must be consecutive, oldest first, and
the final date must equal `last_observed_date`; values must be finite and
non-negative. This lets the API reject a supplied history with a gap, duplicate
date, reversed order, or mismatched end date instead of assuming continuity.
The API validates the dates and numeric values supplied by the caller; it
cannot independently prove that the values came from the named dataset.
Missing calendar dates must not be zero-filled. The response is for the next
calendar date and reports daily session-start energy, not station power or
energy delivered during the day. The GridCharge and IEEE endpoints must not be
substituted for each other or the A1 endpoint.

Example for GridCharge:

```js
const response = await fetch(
  "http://127.0.0.1:8000/v1/session-energy/gridcharge/predict",
  {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      last_observed_date: "2025-07-31",
      recent_observations: last28GridChargeDailyObservations.map(
        ({ date, sessionStartEnergyKwh }) => ({
          date,
          session_start_energy_kwh: sessionStartEnergyKwh,
        }),
      ),
    }),
  },
);

if (!response.ok) {
  throw new Error(`Forecast service returned HTTP ${response.status}`);
}

const forecast = await response.json();
console.log(
  forecast.predicted_session_start_energy_kwh,
  forecast.forecast_for,
);
```

`last28GridChargeDailyObservations` must contain the 28 consecutive daily
observations from the GridCharge series, oldest first and ending on the date in
`last_observed_date`. The IEEE endpoint requires the matching IEEE series
instead. These endpoints are research demonstrations with modest held-out
skill, not high-accuracy operational forecasts. The artifacts are refit on all
observed dates after their holdout evaluation; metrics remain based on
chronological holdouts selected without using the holdout for model selection.

## Node.js example

```js
const response = await fetch("http://127.0.0.1:8000/v1/predict", {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({
    station_id: "A1",
    last_observed_at: "2024-12-31T23:45:00",
    recent_load_kw: last672A1Observations.map(({ loadKw }) => loadKw),
    recent_observation_timestamps: last672A1Observations.map(
      ({ observedAt }) => observedAt,
    ),
  }),
});

if (!response.ok) {
  throw new Error(`Forecast service returned HTTP ${response.status}`);
}

const forecast = await response.json();
console.log(forecast.predicted_load_kw, forecast.forecast_for);
```

`last672A1Observations` must be the latest 672 A1-compatible observations,
oldest first, with one timestamp per load value. The final timestamp must match
`last_observed_at`. This API does not fetch station telemetry or verify the
identity of an external source. Do not send values from a different station or
incompatible measurement series. This is a one-step, rolling forecast: update
the history with each newly observed interval before requesting the next
prediction.

This contract is experimental and station-specific. It is not a real-time
availability service, a multi-step forecast, or evidence that the A1 model
generalizes to other locations.
