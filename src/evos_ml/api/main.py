"""FastAPI application: station forecasts plus the earlier research experiments."""

from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from evos_ml import forecaster
from evos_ml.api.forecast_routes import router as forecast_router
from evos_ml.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequest,
    PredictionResponse,
)
from evos_ml.api.session_energy import (
    MODEL_PATHS as SESSION_ENERGY_MODEL_PATHS,
)
from evos_ml.api.session_energy import (
    load_model_bundle as load_session_energy_model_bundle,
)
from evos_ml.api.session_energy import router as session_energy_router
from evos_ml.data_processing.mp_evdata import PROFILE_INTERVAL
from evos_ml.training.forecasting import (
    FEATURE_COLUMNS,
    bound_load_prediction,
    build_api_features,
)

MODEL_PATH = Path(
    os.environ.get("EVOS_ML_MODEL_PATH", "artifacts/models/mp_evdata_a1.joblib")
)

@asynccontextmanager
async def lifespan(_: FastAPI):
    if MODEL_PATH.is_file():
        load_model_bundle()
    yield


app = FastAPI(
    title="EVOS ML Engine",
    version="1.0.0",
    description=(
        "Next-hour station charging-power forecasts and a station registry. "
        "The /predict and session-energy routes are earlier research experiments."
    ),
    lifespan=lifespan,
)
app.include_router(session_energy_router)
app.include_router(forecast_router)


@lru_cache(maxsize=1)
def load_model_bundle() -> dict[str, Any]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model artifact not found at {MODEL_PATH}")
    bundle = joblib.load(MODEL_PATH)
    if (
        not isinstance(bundle, dict)
        or bundle.get("experiment_id") != "mp_evdata_a1"
        or bundle.get("station_id") != "A1"
        or not isinstance(bundle.get("feature_columns"), list)
        or not all(
            isinstance(name, str) for name in bundle.get("feature_columns", [])
        )
        or len(set(bundle.get("feature_columns", [])))
        != len(bundle.get("feature_columns", []))
        or not set(FEATURE_COLUMNS).issubset(bundle.get("feature_columns", []))
        or any(
            not name.startswith("station_")
            for name in set(bundle.get("feature_columns", [])) - set(FEATURE_COLUMNS)
        )
        or (
            any(name.startswith("station_") for name in bundle["feature_columns"])
            and "station_A1" not in bundle["feature_columns"]
        )
    ):
        raise RuntimeError("Configured model artifact is incompatible with the A1 API")
    return bundle


def _require_bundle() -> dict[str, Any]:
    try:
        return load_model_bundle()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail="Forecast model is not available") from error
    except RuntimeError as error:
        raise HTTPException(
            status_code=503, detail="Configured model is not compatible with this API"
        ) from error


@app.get("/health")
def health() -> dict[str, object]:
    return {**_legacy_health(), "forecaster": _forecaster_health()}


def _forecaster_health() -> dict[str, object]:
    try:
        bundle = forecaster.load_bundle()
    except forecaster.ForecastError as error:
        return {"model_available": False, "reason": error.code}
    return {
        "model_available": True,
        "model_name": bundle["model_name"],
        "model_version": bundle["model_version"],
        "operationally_validated": bundle["approval"]["operational"],
    }


def _legacy_health() -> dict[str, object]:
    session_energy_status = {
        dataset: _session_energy_model_health(dataset)
        for dataset in SESSION_ENERGY_MODEL_PATHS
    }
    try:
        bundle = load_model_bundle()
    except FileNotFoundError:
        return {
            "status": "ok",
            "model_available": False,
            "model_loaded": False,
            "session_energy_models": session_energy_status,
        }
    except RuntimeError:
        return {
            "status": "ok",
            "model_available": False,
            "model_loaded": False,
            "session_energy_models": session_energy_status,
        }
    return {
        "status": "ok",
        "model_available": True,
        "model_loaded": load_model_bundle.cache_info().currsize > 0,
        "station_id": bundle["station_id"],
        "selected_model": bundle["selected_model"],
        "session_energy_models": session_energy_status,
    }


def _session_energy_model_health(dataset: str) -> dict[str, object]:
    try:
        bundle = load_session_energy_model_bundle(dataset)
    except FileNotFoundError:
        return {"model_available": False, "reason": "artifact_missing"}
    except RuntimeError:
        return {"model_available": False, "reason": "artifact_incompatible"}
    return {
        "model_available": True,
        "model_name": bundle["selected_model"],
        "model_version": bundle["model_version"],
    }


@app.get("/metadata", deprecated=True)
def model_metadata() -> dict[str, object]:
    bundle = _require_bundle()
    return {
        "model_name": bundle["selected_model"],
        "model_version": bundle["model_version"],
        "training_timestamp": bundle["trained_at_utc"],
        "station_id": bundle["station_id"],
        "dataset": bundle["training_data"]["dataset"],
        "doi": bundle["training_data"]["doi"],
        "target": bundle["target"],
        "unit": bundle["unit"],
        "forecast_horizon_minutes": bundle["forecast_horizon_minutes"],
        "supported_prediction_input_fields": {
            "station_id": "A1 only",
            "last_observed_at": "timezone-naive local timestamp on a 15-minute boundary",
            "recent_load_kw": "exactly 672 finite values in [0, 5000], oldest first",
            "recent_observation_timestamps": (
                "exactly 672 matching, consecutive 15-minute timestamps ending "
                "at last_observed_at"
            ),
        },
        "prediction_output_bounds_kw": bundle.get(
            "prediction_output_bounds_kw",
            {"minimum": 0.0, "maximum": 5000.0},
        ),
        "test_metrics": bundle["test_metrics"],
    }


@app.post("/v1/predict", response_model=PredictionResponse, deprecated=True)
@app.post("/predict", response_model=PredictionResponse, deprecated=True)
def predict(request: PredictionRequest) -> PredictionResponse:
    bundle = _require_bundle()
    return _predict_one(request, bundle)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest) -> BatchPredictionResponse:
    bundle = _require_bundle()
    return BatchPredictionResponse(
        predictions=[_predict_one(item, bundle) for item in request.predictions]
    )


def _predict_one(
    request: PredictionRequest, bundle: dict[str, Any]
) -> PredictionResponse:
    forecast_for = request.last_observed_at + PROFILE_INTERVAL
    features = build_api_features(
        request.recent_load_kw, pd.Timestamp(forecast_for)
    )
    feature_columns = bundle.get("feature_columns", list(features.columns))
    for column in feature_columns:
        if column.startswith("station_"):
            features[column] = float(column == f"station_{request.station_id}")
    features = features[feature_columns]
    model_name = bundle["selected_model"]
    if model_name == "naive_persistence":
        prediction = float(features["lag_1"].iloc[0])
    elif model_name == "previous_day_seasonal":
        prediction = float(features["lag_96"].iloc[0])
    elif model_name == "random_forest":
        prediction = float(bundle["model"].predict(features)[0])
    elif model_name == "extra_trees":
        prediction = float(bundle["model"].predict(features)[0])
    elif model_name == "hist_gradient_boosting":
        prediction = float(bundle["model"].predict(features)[0])
    else:
        raise RuntimeError(f"Unsupported serialized model selection: {model_name}")

    if not math.isfinite(prediction):
        raise RuntimeError("A1 model returned a non-finite prediction")

    return PredictionResponse(
        station_id=request.station_id,
        dataset=bundle["training_data"]["dataset"],
        target=bundle["target"],
        forecast_for=forecast_for,
        predicted_load_kw=bound_load_prediction(prediction),
        unit="kW",
        model_name=model_name,
        model_version=bundle["model_version"],
        forecast_horizon_minutes=15,
    )
