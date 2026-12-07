"""Cached access to the third-party BEE-derived India station directory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evos_ml.ingestion.http import JsonCache, get_json

BASE_URL = "https://ev-charging-stations-api.vercel.app"
DATASET_URL = f"{BASE_URL}/v1/stations"
DOCS_URL = f"{BASE_URL}/docs"
SNAPSHOT = "2025-10-26"
MAX_PAGE_SIZE = 100


def get_station_page(
    cache_dir: Path,
    *,
    page: int = 1,
    limit: int = 100,
    filters: dict[str, str | int | float] | None = None,
) -> dict[str, Any]:
    if page < 1:
        raise ValueError("page must be a positive integer")
    if not 1 <= limit <= MAX_PAGE_SIZE:
        raise ValueError(f"limit must be between 1 and {MAX_PAGE_SIZE}")
    params: dict[str, object] = {"page": page, "limit": limit}
    if filters:
        params.update(filters)
    cache = JsonCache(cache_dir)
    identity = f"{DATASET_URL}?{sorted(params.items())}"
    cached = cache.get(identity)
    if cached is not None:
        return cached
    result = get_json(DATASET_URL, params=params)
    if not isinstance(result, dict) or result.get("success") is not True:
        raise ValueError("India station API returned an unsuccessful response")
    rows = result.get("data")
    meta = result.get("meta")
    if not isinstance(rows, list) or not isinstance(meta, dict):
        raise ValueError("India station API response is missing data or meta")
    for station in rows:
        if not isinstance(station, dict) or not isinstance(station.get("id"), str):
            raise ValueError("India station API returned an invalid station record")
    source = meta.get("source", {})
    if source.get("snapshot_label") != "till 26th October 2025":
        raise ValueError("India station API snapshot metadata changed unexpectedly")
    cache.put(identity, result)
    return result
