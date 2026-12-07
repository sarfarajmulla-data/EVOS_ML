"""NASA POWER hourly point data; environmental context, not charging telemetry."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any

from evos_ml.ingestion.http import JsonCache, get_json

BASE_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"


def get_hourly_weather(
    cache_dir: Path,
    *,
    latitude: float,
    longitude: float,
    start: date,
    end: date,
    parameters: tuple[str, ...] = ("T2M", "ALLSKY_SFC_SW_DWN"),
    community: str = "RE",
) -> dict[str, Any]:
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Latitude or longitude is out of range")
    if end < start:
        raise ValueError("end must be on or after start")
    if not parameters or any(not re.fullmatch(r"[A-Z0-9_]+", item) for item in parameters):
        raise ValueError("parameters must be non-empty NASA POWER names")
    params: dict[str, object] = {
        "parameters": ",".join(parameters),
        "community": community,
        "longitude": longitude,
        "latitude": latitude,
        "start": start.strftime("%Y%m%d"),
        "end": end.strftime("%Y%m%d"),
        "format": "JSON",
    }
    cache = JsonCache(cache_dir)
    identity = f"{BASE_URL}?{sorted(params.items())}"
    result = cache.get(identity)
    if result is None:
        result = get_json(BASE_URL, params=params)
        cache.put(identity, result)
    if not isinstance(result, dict):
        raise ValueError("NASA POWER response must be a JSON object")
    properties = result.get("properties")
    parameter_data = properties.get("parameter") if isinstance(properties, dict) else None
    if not isinstance(parameter_data, dict) or any(
        name not in parameter_data for name in parameters
    ):
        raise ValueError("NASA POWER response is missing requested parameters")
    header = result.get("header", {})
    parameter_metadata = header.get("parameters", {}) if isinstance(header, dict) else {}
    return {
        "source": "NASA POWER",
        "data_type": "gridded environmental estimates",
        "coordinates": {"latitude": latitude, "longitude": longitude},
        "requested_period": {"start": start.isoformat(), "end": end.isoformat()},
        "timezone": "UTC (POWER hourly timestamp convention)",
        "parameters": parameter_data,
        "parameter_metadata": parameter_metadata,
        "raw_response": result,
    }
