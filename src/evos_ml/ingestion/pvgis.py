"""PVGIS modelled hourly photovoltaic output for scenario context."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evos_ml.ingestion.http import JsonCache, get_json

BASE_URL = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc"


def get_hourly_pv_estimate(
    cache_dir: Path,
    *,
    latitude: float,
    longitude: float,
    start_year: int,
    end_year: int,
    peak_power_kwp: float = 1.0,
    system_loss_percent: float = 14.0,
    angle_degrees: float = 0.0,
    aspect_degrees: float = 0.0,
) -> dict[str, Any]:
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Latitude or longitude is out of range")
    if start_year < 2005 or end_year < start_year or end_year > 2023:
        raise ValueError("PVGIS series years must satisfy 2005 <= start <= end <= 2023")
    if peak_power_kwp <= 0 or not 0 <= system_loss_percent < 100:
        raise ValueError("PV system power or loss is out of range")
    if not -90 <= angle_degrees <= 90 or not -180 <= aspect_degrees <= 180:
        raise ValueError("PV mounting angles are out of range")
    params: dict[str, object] = {
        "lat": latitude,
        "lon": longitude,
        "outputformat": "json",
        "startyear": start_year,
        "endyear": end_year,
        "pvcalculation": 1,
        "peakpower": peak_power_kwp,
        "loss": system_loss_percent,
        "angle": angle_degrees,
        "aspect": aspect_degrees,
    }
    cache = JsonCache(cache_dir)
    identity = f"{BASE_URL}?{sorted(params.items())}"
    result = cache.get(identity)
    if result is None:
        result = get_json(BASE_URL, params=params)
        cache.put(identity, result)
    if not isinstance(result, dict):
        raise ValueError("PVGIS response must be a JSON object")
    hourly = result.get("outputs", {}).get("hourly")
    if not isinstance(hourly, list) or any(
        not isinstance(row, dict) or "time" not in row or "P" not in row
        for row in hourly[:10]
    ):
        raise ValueError("PVGIS response does not contain hourly power estimates")
    return {
        "source": "PVGIS",
        "data_type": "modelled PV output estimate",
        "coordinates": {"latitude": latitude, "longitude": longitude},
        "requested_years": {"start": start_year, "end": end_year},
        "peak_power_kwp": peak_power_kwp,
        "system_loss_percent": system_loss_percent,
        "power_unit": "W (PVGIS seriescalc hourly P output)",
        "timezone": "PVGIS local solar time (timestamp suffix required for interpretation)",
        "outputs": result["outputs"],
        "inputs": result.get("inputs"),
    }
