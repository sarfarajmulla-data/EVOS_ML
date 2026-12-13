"""Load the saved forecaster, check eligibility, predict and aggregate."""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from evos_ml.training import multi_horizon as mh

DEFAULT_BUNDLE = "artifacts/final/evos_forecaster.joblib"
# Guards against watt or watt-hour values being sent as kW.
MAX_INPUT_KW = 50_000.0
INDIA = ZoneInfo("Asia/Kolkata")


class ForecastError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def bundle_path() -> Path:
    return Path(os.environ.get("EVOS_ML_FINAL_MODEL_PATH", DEFAULT_BUNDLE))


def load_bundle(path: Path | None = None) -> dict[str, Any]:
    """Load a trusted Joblib bundle (Joblib can execute code: never load unknown files)."""
    return _load(path or bundle_path())


@lru_cache(maxsize=4)
def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ForecastError("model_unavailable", "No trained forecasting model found")
    try:
        bundle = joblib.load(path)
    except Exception as error:
        raise ForecastError("invalid_artifact", "Model file cannot be read") from error
    if (
        not isinstance(bundle, dict)
        or bundle.get("feature_names") != list(mh.FEATURE_NAMES)
        or bundle.get("history_intervals") != mh.HISTORY
        or not isinstance(bundle.get("stations"), dict)
        or (bundle.get("model_name") not in mh.BASELINES and bundle.get("model") is None)
    ):
        raise ForecastError("invalid_artifact", "Model file does not match this code")
    return bundle


def local_timestamps(station_id: str, timestamps: list[datetime]) -> list[datetime]:
    """Station-local clock times. The features depend on the local hour.

    Indian stations: offsets are converted to India time. Research stations have
    no declared zone, so an offset cannot be converted and is rejected.
    """
    aware = [stamp.tzinfo is not None for stamp in timestamps]
    if not any(aware):
        return timestamps
    if not all(aware):
        raise ForecastError("invalid_timestamp", "Mix of offset and plain timestamps")
    if not station_id.startswith("evos-in-"):
        raise ForecastError(
            "invalid_timestamp",
            "Send this station's local clock time without a UTC offset",
        )
    return [stamp.astimezone(INDIA) for stamp in timestamps]


def history_series(timestamps: list[datetime], power_kw: list[float]) -> pd.Series:
    """Turn request history into the 672-interval series the features expect."""
    if len(timestamps) != mh.HISTORY or len(power_kw) != mh.HISTORY:
        raise ForecastError(
            "insufficient_history",
            f"Exactly {mh.HISTORY} timestamped observations (seven days) are required",
        )
    values = np.asarray(power_kw, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ForecastError("invalid_value", "Power must be finite and non-negative")
    if values.max() > MAX_INPUT_KW:
        raise ForecastError(
            "invalid_units", f"Power above {MAX_INPUT_KW:g} kW; send kW, not W"
        )
    index = pd.DatetimeIndex([stamp.replace(tzinfo=None) for stamp in timestamps])
    if (index[0].minute % 15) or index[0].second or index[0].microsecond:
        raise ForecastError("invalid_timestamp", "Timestamps must be on 15-minute marks")
    if not (np.diff(index.values) == np.timedelta64(15, "m")).all():
        raise ForecastError(
            "missing_intervals",
            "Timestamps must be consecutive 15-minute intervals, oldest first",
        )
    return pd.Series(values, index=index)


def forecast_station(
    bundle: dict[str, Any],
    station_id: str,
    timestamps: list[datetime],
    power_kw: list[float],
) -> dict[str, Any]:
    info = bundle["stations"].get(station_id)
    if info is None:
        raise ForecastError(
            "unknown_station", f"No trained history exists for {station_id}"
        )
    if info["forecast_status"] != "forecast_available":
        raise ForecastError(
            info["forecast_status"], f"No validated forecast for {station_id}"
        )
    timestamps = local_timestamps(station_id, timestamps)
    series = history_series(timestamps, power_kw)
    now = datetime.now(timestamps[-1].tzinfo)
    if timestamps[-1] > now + timedelta(days=1):
        raise ForecastError("invalid_timestamp", "Observations are in the future")
    limit = info.get("max_plausible_kw")
    if limit is not None and series.max() > limit:
        raise ForecastError(
            "implausible_value",
            f"{station_id} history exceeds {limit:.0f} kW; check units and station",
        )
    row = mh.feature_frame(series).iloc[-1:]
    values = mh.predict(bundle["model_name"], bundle["model"], row)[0]
    if not np.isfinite(values).all():
        raise ForecastError("non_finite_prediction", "Model output was not a number")
    if limit is not None:
        values = np.minimum(values, limit)
    last = timestamps[-1]
    return {
        "station_id": station_id,
        "last_observed_at": last.isoformat(),
        "predictions": [
            {
                "horizon_minutes": 15 * h,
                "interval_start": (last + h * mh.INTERVAL).isoformat(),
                "power_kw": float(value),
            }
            for h, value in zip(mh.HORIZONS, values)
        ],
        "unit": "kW",
        "model_name": bundle["model_name"],
        "model_version": bundle["model_version"],
        "target": bundle["target"],
        "operationally_validated": bundle["approval"]["operational"],
    }


def aggregate(
    forecasts: list[dict[str, Any]],
    *,
    scope: dict[str, str | None],
    registered_stations: int,
    model_version: str,
    excluded: list[dict[str, str]],
    data_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sum individual forecasts for one issue time; nothing is scaled up."""
    ids = [f["station_id"] for f in forecasts]
    if len(set(ids)) != len(ids):
        raise ForecastError("duplicate_station", "A station was submitted twice")
    if len({f["last_observed_at"] for f in forecasts}) > 1:
        raise ForecastError(
            "misaligned_timestamps", "All stations must share last_observed_at"
        )
    horizons = []
    if forecasts:
        for position, first in enumerate(forecasts[0]["predictions"]):
            horizons.append(
                {
                    "horizon_minutes": first["horizon_minutes"],
                    "interval_start": first["interval_start"],
                    "total_power_kw": sum(
                        f["predictions"][position]["power_kw"] for f in forecasts
                    ),
                }
            )
    return {
        "label": "eligible-station aggregate (not total regional or national demand)",
        "scope": scope,
        "predictions": horizons,
        "contributing_stations": len(forecasts),
        "contributing_station_ids": ids,
        "registered_stations": registered_stations,
        "coverage_percent": (
            100 * len(forecasts) / registered_stations if registered_stations else 0.0
        ),
        "excluded": excluded,
        "data_quality": data_quality or {},
        "model_version": model_version,
        "aggregation_method": "sum of individual station predictions",
        "station_forecasts": forecasts,
    }
