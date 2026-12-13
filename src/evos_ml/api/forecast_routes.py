"""Station registry and four-horizon forecast endpoints."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from evos_ml import forecaster, registry, replay

router = APIRouter(prefix="/v1")
DEFAULT_REGISTRY = "data/processed/stations.db"
MAX_BATCH = 100
_STATUS_CODES = {
    "unknown_station": 404,
    "model_unavailable": 503,
    "invalid_artifact": 503,
    "replay_unavailable": 503,
}


class StationHistory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    station_id: str = Field(min_length=1, max_length=64)
    timestamps: list[datetime] = Field(max_length=672)
    power_kw: list[float] = Field(max_length=672)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stations: list[StationHistory] = Field(min_length=1, max_length=MAX_BATCH)


class NetworkRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: Literal["india", "research"] = "india"
    state: str | None = None
    city: str | None = None
    stations: list[StationHistory] = Field(default_factory=list, max_length=MAX_BATCH)


def _registry_path() -> Path:
    return Path(os.environ.get("EVOS_ML_REGISTRY_PATH", DEFAULT_REGISTRY))


def _connect() -> closing[sqlite3.Connection]:
    path = _registry_path()
    if not path.is_file():
        raise HTTPException(
            503, detail={"code": "registry_unavailable", "message": "Run sync_stations"}
        )
    return closing(registry.connect(path))


def _http(error: forecaster.ForecastError) -> HTTPException:
    return HTTPException(
        _STATUS_CODES.get(error.code, 422),
        detail={"code": error.code, "message": error.message},
    )


def _bundle() -> dict[str, Any]:
    try:
        return forecaster.load_bundle()
    except forecaster.ForecastError as error:
        raise _http(error) from error


def _registry_station(station_id: str) -> dict[str, Any] | None:
    if not _registry_path().is_file():
        return None
    with _connect() as connection:
        return registry.get_station(connection, station_id)


def _forecast(bundle: dict[str, Any], item: StationHistory) -> dict[str, Any]:
    if item.station_id not in bundle["stations"]:
        station = _registry_station(item.station_id)
        if station is not None:
            raise forecaster.ForecastError(
                station["forecast_status"],
                f"No forecast for {item.station_id}: {station['forecast_status']}",
            )
    return forecaster.forecast_station(
        bundle, item.station_id, item.timestamps, item.power_kw
    )


@router.get("/model")
def model() -> dict[str, Any]:
    return {k: v for k, v in _bundle().items() if k != "model"}


@router.get("/stations")
def stations(
    state: str | None = None,
    city: str | None = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    with _connect() as connection:
        rows = registry.list_stations(
            connection, state=state, city=city, limit=limit, offset=offset
        )
        counts = registry.status_counts(connection, state=state, city=city)
    return {"total": sum(counts.values()), "offset": offset, "stations": rows}


@router.get("/stations/{station_id}")
def station(station_id: str) -> dict[str, Any]:
    research = _research_stations()
    if station_id in research:
        return {"station_id": station_id, "scope": "research", **research[station_id]}
    with _connect() as connection:
        found = registry.get_station(connection, station_id)
    if found is None:
        raise HTTPException(
            404, detail={"code": "unknown_station", "message": "Station not found"}
        )
    return {**found, "scope": "india"}


def _research_stations() -> dict[str, Any]:
    try:
        stations = forecaster.load_bundle()["stations"]
    except forecaster.ForecastError:
        return {}
    return {k: v for k, v in stations.items() if not k.startswith("evos-in-")}


@router.post("/forecast/station")
def forecast_one(request: StationHistory) -> dict[str, Any]:
    try:
        return _forecast(_bundle(), request)
    except forecaster.ForecastError as error:
        raise _http(error) from error


@router.post("/forecast/batch")
def forecast_batch(request: BatchRequest) -> dict[str, Any]:
    bundle = _bundle()
    results = []
    for item in request.stations:
        try:
            results.append({"ok": True, "forecast": _forecast(bundle, item)})
        except forecaster.ForecastError as error:
            results.append(
                {
                    "ok": False,
                    "station_id": item.station_id,
                    "error": {"code": error.code, "message": error.message},
                }
            )
    return {"results": results}


@router.post("/forecast/network")
def forecast_network(request: NetworkRequest) -> dict[str, Any]:
    bundle = _bundle()
    if request.scope == "research":
        if request.state or request.city:
            raise HTTPException(
                422,
                detail={
                    "code": "unsupported_scope",
                    "message": "Research stations have no state or city",
                },
            )
        members = set(_research_stations())
    else:
        with _connect() as connection:
            total = sum(
                registry.status_counts(
                    connection, state=request.state, city=request.city
                ).values()
            )
            members = {
                row["station_id"]
                for row in registry.list_stations(
                    connection, state=request.state, city=request.city, limit=total
                )
            }
    forecasts, excluded = [], []
    for item in request.stations:
        if item.station_id not in members:
            excluded.append({"station_id": item.station_id, "reason": "outside_scope"})
            continue
        try:
            forecasts.append(_forecast(bundle, item))
        except forecaster.ForecastError as error:
            excluded.append({"station_id": item.station_id, "reason": error.code})
    try:
        return forecaster.aggregate(
            forecasts,
            scope={"name": request.scope, "state": request.state, "city": request.city},
            registered_stations=len(members),
            model_version=bundle["model_version"],
            excluded=excluded,
            data_quality={
                "operationally_validated": bundle["approval"]["operational"],
                "target": bundle["target"],
                "station_training_data": {
                    f["station_id"]: bundle["stations"][f["station_id"]].get(
                        "data_quality"
                    )
                    for f in forecasts
                },
            },
        )
    except forecaster.ForecastError as error:
        raise _http(error) from error


@router.get("/coverage")
def coverage() -> dict[str, Any]:
    research = _research_stations()
    with _connect() as connection:
        counts = registry.status_counts(connection)
        by_state = dict(
            connection.execute(
                "SELECT COALESCE(state, 'unresolved'), COUNT(*) FROM stations GROUP BY 1"
            ).fetchall()
        )
        run = connection.execute(
            "SELECT report_json FROM sync_runs ORDER BY synced_at DESC LIMIT 1"
        ).fetchone()
    registered = sum(counts.values())
    available = counts.get("forecast_available", 0)
    return {
        "india": {
            "registered_stations": registered,
            "forecast_status_counts": counts,
            "coverage_percent": 100 * available / registered if registered else 0.0,
            "by_state": by_state,
            "last_sync": json.loads(run[0]) if run else None,
        },
        "research": {
            "note": "Non-Indian research stations; never counted as Indian coverage",
            "stations": {k: v["forecast_status"] for k, v in research.items()},
        },
    }


@router.get("/replay/{station_id}")
def replay_station(
    station_id: str, at: datetime | None = None, hours: int = Query(24, ge=1, le=168)
) -> dict[str, Any]:
    """Saved held-out test forecasts beside what was actually measured."""
    path = forecaster.bundle_path().with_name("test_predictions.parquet")
    try:
        return replay.replay(path, station_id, at, hours)
    except forecaster.ForecastError as error:
        raise _http(error) from error


@router.get("/evaluation")
def evaluation() -> dict[str, Any]:
    path = forecaster.bundle_path().with_name("evaluation.json")
    if not path.is_file():
        raise HTTPException(
            503, detail={"code": "evaluation_unavailable", "message": "Not trained yet"}
        )
    return json.loads(path.read_text(encoding="utf-8"))
