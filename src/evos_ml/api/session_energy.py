"""Inference routes for independently trained daily session-energy models."""

from __future__ import annotations

import math
import os
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException

from evos_ml.api.session_energy_schemas import (
    SessionEnergyPredictionRequest,
    SessionEnergyPredictionResponse,
)
from evos_ml.training.daily_sessions import (
    FEATURE_COLUMNS,
    build_daily_api_features,
)

MODEL_PATHS = {
    "gridcharge": Path(
        os.environ.get(
            "EVOS_ML_GRIDCHARGE_MODEL_PATH",
            "artifacts/models/gridcharge_daily_session_energy.joblib",
        )
    ),
    "ieee": Path(
        os.environ.get(
            "EVOS_ML_IEEE_MODEL_PATH",
            "artifacts/models/ieee_daily_session_energy.joblib",
        )
    ),
}
EXPERIMENT_IDS = {
    "gridcharge": "gridcharge_daily_session_energy",
    "ieee": "ieee_daily_session_energy",
}
SUPPORTED_MODELS = {
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
    "persistence",
    "previous_week",
    "four_week_same_weekday_mean",
}
REGRESSOR_MODELS = {
    "random_forest",
    "extra_trees",
    "hist_gradient_boosting",
}
BASELINE_MODELS = SUPPORTED_MODELS - REGRESSOR_MODELS
router = APIRouter(prefix="/v1/session-energy", tags=["session-energy"])


@lru_cache(maxsize=2)
def load_model_bundle(dataset: str) -> dict[str, Any]:
    if dataset not in MODEL_PATHS:
        raise ValueError(f"Unknown session-energy dataset: {dataset}")
    model_path = MODEL_PATHS[dataset]
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found at {model_path}")
    bundle = joblib.load(model_path)
    if (
        not isinstance(bundle, dict)
        or bundle.get("experiment_id") != EXPERIMENT_IDS[dataset]
        or bundle.get("selected_model") not in SUPPORTED_MODELS
        or bundle.get("feature_columns") != FEATURE_COLUMNS
        or not isinstance(bundle.get("source"), dict)
        or not isinstance(bundle.get("source", {}).get("name"), str)
        or not isinstance(bundle.get("target_definition"), str)
        or not isinstance(bundle.get("unit"), str)
        or not isinstance(bundle.get("model_version"), str)
        or (
            bundle.get("selected_model") in REGRESSOR_MODELS
            and bundle.get("model") is None
        )
        or (
            bundle.get("selected_model") in BASELINE_MODELS
            and bundle.get("model") is not None
        )
    ):
        raise RuntimeError(
            f"Configured {dataset} session-energy model is incompatible with this API"
        )
    return bundle


def _require_bundle(dataset: str) -> dict[str, Any]:
    try:
        return load_model_bundle(dataset)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503, detail="Session-energy model is not available"
        ) from error
    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail="Configured session-energy model is not compatible with this API",
        ) from error


@router.get("/gridcharge/model")
def gridcharge_model_metadata() -> dict[str, Any]:
    return _model_metadata(_require_bundle("gridcharge"))


@router.get("/ieee/model")
def ieee_model_metadata() -> dict[str, Any]:
    return _model_metadata(_require_bundle("ieee"))


@router.post(
    "/gridcharge/predict",
    response_model=SessionEnergyPredictionResponse,
)
def predict_gridcharge(
    request: SessionEnergyPredictionRequest,
) -> SessionEnergyPredictionResponse:
    return _predict_one(request, _require_bundle("gridcharge"))


@router.post(
    "/ieee/predict",
    response_model=SessionEnergyPredictionResponse,
)
def predict_ieee(
    request: SessionEnergyPredictionRequest,
) -> SessionEnergyPredictionResponse:
    return _predict_one(request, _require_bundle("ieee"))


def _model_metadata(bundle: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment_id": bundle["experiment_id"],
        "source": bundle["source"],
        "target_definition": bundle["target_definition"],
        "unit": bundle["unit"],
        "model_name": bundle["selected_model"],
        "model_version": bundle["model_version"],
        "training_timestamp": bundle["trained_at_utc"],
        "forecast_horizon_days": bundle["forecast_horizon_days"],
        "required_history": (
            "28 dated, consecutive calendar observations from this source; "
            "oldest first and ending on last_observed_date"
        ),
        "test_metrics": bundle["test_metrics"],
        "interpretation_limit": (
            "This is reported session energy by session-start date, not station "
            "power or energy delivered during the forecast day."
        ),
    }


def _predict_one(
    request: SessionEnergyPredictionRequest, bundle: dict[str, Any]
) -> SessionEnergyPredictionResponse:
    forecast_for = request.last_observed_date + timedelta(days=1)
    recent_values = [
        observation.session_start_energy_kwh
        for observation in request.recent_observations
    ]
    features = build_daily_api_features(
        recent_values, pd.Timestamp(forecast_for)
    )
    selected_model = bundle["selected_model"]
    if selected_model == "persistence":
        prediction = float(features["lag_1"].iloc[0])
    elif selected_model == "previous_week":
        prediction = float(features["lag_7"].iloc[0])
    elif selected_model == "four_week_same_weekday_mean":
        prediction = float(features["weekday_4week_mean"].iloc[0])
    else:
        prediction = float(bundle["model"].predict(features[FEATURE_COLUMNS])[0])
    if not math.isfinite(prediction):
        raise RuntimeError("Session-energy model returned a non-finite prediction")
    return SessionEnergyPredictionResponse(
        source_dataset=str(bundle["source"]["name"]),
        target_definition=bundle["target_definition"],
        forecast_for=forecast_for,
        predicted_session_start_energy_kwh=max(0.0, prediction),
        unit=bundle["unit"],
        model_name=selected_model,
        model_version=bundle["model_version"],
        forecast_horizon_days=1,
    )
