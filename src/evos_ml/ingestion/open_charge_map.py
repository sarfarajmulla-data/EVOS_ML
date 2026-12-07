"""Rate-limited, cached Open Charge Map API access."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

from evos_ml.ingestion.http import JsonCache, get_json

BASE_URL = "https://api.openchargemap.io/v3"
USER_AGENT = "EVOS-ML-Engine/0.1 (charging-station enrichment)"
MAX_RESULTS = 100
MIN_REQUEST_INTERVAL_SECONDS = 1.0
_last_request_at = 0.0
_request_lock = threading.Lock()


def _api_key() -> str:
    value = os.environ.get("OPEN_CHARGE_MAP_API_KEY", "").strip()
    if not value:
        raise RuntimeError(
            "OPEN_CHARGE_MAP_API_KEY is not configured in the process environment"
        )
    return value


def _cached_request(
    cache_dir: Path, endpoint: str, params: dict[str, object]
) -> Any:
    cache = JsonCache(cache_dir, ttl_seconds=86400)
    identity = f"{BASE_URL}/{endpoint}?{sorted(params.items())}"
    cached = cache.get(identity)
    if cached is not None:
        return cached
    global _last_request_at
    with _request_lock:
        wait = MIN_REQUEST_INTERVAL_SECONDS - (time.monotonic() - _last_request_at)
        if wait > 0:
            time.sleep(wait)
        result = get_json(
            f"{BASE_URL}/{endpoint}",
            params=params,
            headers={
                "x-api-key": _api_key(),
                "User-Agent": USER_AGENT,
            },
        )
        _last_request_at = time.monotonic()
    if not isinstance(result, (dict, list)):
        raise ValueError("Open Charge Map returned an unsupported JSON response")
    cache.put(identity, result)
    return result


def get_pois(
    cache_dir: Path,
    *,
    country_code: str,
    latitude: float,
    longitude: float,
    distance_km: float = 25,
    max_results: int = 50,
) -> list[dict[str, Any]]:
    if not country_code or len(country_code) != 2:
        raise ValueError("country_code must be a two-letter ISO country code")
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Latitude or longitude is out of range")
    if not 0 < distance_km <= 100:
        raise ValueError("distance_km must be greater than zero and at most 100")
    if not 1 <= max_results <= MAX_RESULTS:
        raise ValueError(f"max_results must be between 1 and {MAX_RESULTS}")
    response = _cached_request(
        cache_dir,
        "poi",
        {
            "output": "json",
            "countrycode": country_code.upper(),
            "latitude": latitude,
            "longitude": longitude,
            "distance": distance_km,
            "distanceunit": "KM",
            "maxresults": max_results,
        },
    )
    if not isinstance(response, list) or any(
        not isinstance(item, dict) or "ID" not in item for item in response
    ):
        raise ValueError("Open Charge Map returned an invalid POI structure")
    return response


def get_reference_data(cache_dir: Path) -> dict[str, Any] | list[Any]:
    response = _cached_request(cache_dir, "referencedata", {"output": "json"})
    if not isinstance(response, (dict, list)):
        raise ValueError("Open Charge Map returned invalid reference data")
    return response
