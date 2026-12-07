# Prediction API Integration Guide

The Python service is independent of the existing EVOS Node.js backend. Start
it after training with `python scripts/start_api.py`; by default it listens on
`http://127.0.0.1:8000`.

## Contract

- `GET /health`: service status and whether a model artifact is available.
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
  first, finite and non-negative.

Successful predictions contain the dataset, target, forecast timestamp,
estimated kW, model name/version, and horizon. Invalid inputs return `422`; an
absent model returns `503`. The service binds to localhost by default and has
no authentication; do not expose it to an untrusted network without adding
appropriate authentication, transport security, and request controls.

The API is specific to the MP-EVData A1 power artifact. Jiaxing and
ChargePlaceScotland session-start-energy artifacts are not compatible with
this route. If a model file is present but incompatible, application startup
fails with an explicit error rather than serving an unrelated model.

## Node.js example

```js
const response = await fetch("http://127.0.0.1:8000/v1/predict", {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({
    station_id: "A1",
    last_observed_at: "2024-12-31T23:45:00",
    recent_load_kw: last672ObservedLoads, // chronological array from your data source
  }),
});

if (!response.ok) {
  throw new Error(`Forecast service returned HTTP ${response.status}`);
}

const forecast = await response.json();
console.log(forecast.predicted_load_kw, forecast.forecast_for);
```

`last672ObservedLoads` must come from an appropriate A1-compatible observation
source; this API does not fetch station telemetry. Do not send values from a
different station or incompatible measurement series. This is a one-step,
rolling forecast: update the history with each newly observed interval before
requesting the next prediction.

This contract is experimental and station-specific. It is not a real-time
availability service, a multi-step forecast, or evidence that the A1 model
generalizes to other locations.
