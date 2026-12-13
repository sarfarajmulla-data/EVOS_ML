"""SQLite registry of Indian charging stations discovered through Open Charge Map."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

FORECAST_STATUSES = (
    "forecast_available",
    "insufficient_history",
    "no_usage_data",
    "mapping_unverified",
    "data_quality_failed",
    "model_not_validated",
)
MAPPING_STATUSES = ("verified", "unresolved", "rejected")
INDIA_COUNTRY_ID = 106

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS stations (
    station_id TEXT PRIMARY KEY,
    ocm_id INTEGER NOT NULL UNIQUE,
    ocm_uuid TEXT,
    name TEXT,
    latitude REAL,
    longitude REAL,
    state TEXT,
    state_raw TEXT,
    city TEXT,
    city_raw TEXT,
    operator TEXT,
    connectors_json TEXT NOT NULL,
    max_rated_power_kw REAL,
    provider TEXT,
    attribution TEXT,
    licence TEXT,
    source_metadata_json TEXT NOT NULL,
    source_last_update TEXT,
    synced_at TEXT NOT NULL,
    sync_status TEXT NOT NULL,
    forecast_status TEXT NOT NULL DEFAULT 'no_usage_data'
        CHECK (forecast_status IN {FORECAST_STATUSES})
);
CREATE TABLE IF NOT EXISTS source_mappings (
    source TEXT NOT NULL,
    source_station_id TEXT NOT NULL,
    station_id TEXT NOT NULL REFERENCES stations(station_id),
    status TEXT NOT NULL DEFAULT 'unresolved' CHECK (status IN {MAPPING_STATUSES}),
    evidence TEXT,
    PRIMARY KEY (source, source_station_id)
);
CREATE TABLE IF NOT EXISTS sync_runs (
    synced_at TEXT NOT NULL,
    report_json TEXT NOT NULL
);
"""

_STATES = (
    "Andaman and Nicobar Islands",
    "Andhra Pradesh",
    "Arunachal Pradesh",
    "Assam",
    "Bihar",
    "Chandigarh",
    "Chhattisgarh",
    "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi",
    "Goa",
    "Gujarat",
    "Haryana",
    "Himachal Pradesh",
    "Jammu and Kashmir",
    "Jharkhand",
    "Karnataka",
    "Kerala",
    "Ladakh",
    "Lakshadweep",
    "Madhya Pradesh",
    "Maharashtra",
    "Manipur",
    "Meghalaya",
    "Mizoram",
    "Nagaland",
    "Odisha",
    "Puducherry",
    "Punjab",
    "Rajasthan",
    "Sikkim",
    "Tamil Nadu",
    "Telangana",
    "Tripura",
    "Uttar Pradesh",
    "Uttarakhand",
    "West Bengal",
)
# Spellings seen in the OCM export. Unknown values stay unmapped rather than guessed.
_STATE_ALIASES = {
    **{name.lower().replace(" ", ""): name for name in _STATES},
    "tamilnasdu": "Tamil Nadu",
    "chennai": "Tamil Nadu",
    "villupuram": "Tamil Nadu",
    "keral": "Kerala",
    "lerala": "Kerala",
    "keraka": "Kerala",
    "karnatak": "Karnataka",
    "bangaloreurban": "Karnataka",
    "ka": "Karnataka",
    "mahrashtra": "Maharashtra",
    "mh": "Maharashtra",
    "gj": "Gujarat",
    "rj": "Rajasthan",
    "mp": "Madhya Pradesh",
    "uttarakhnad": "Uttarakhand",
    "newdehi": "Delhi",
    "newdelhi": "Delhi",
}
_CITY_ALIASES = {"bangalore": "Bengaluru", "gurgaon": "Gurugram"}


def normalise_state(raw: str | None) -> str | None:
    return _STATE_ALIASES.get("".join((raw or "").split()).lower())


def normalise_city(raw: str | None) -> str | None:
    city = " ".join((raw or "").split())
    if not city:
        return None
    return _CITY_ALIASES.get(city.lower(), city.title())


def connect(path: Path | str) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    # One connection per request; FastAPI may run sync routes on worker threads.
    connection = sqlite3.connect(path, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


def _titles(reference: dict[str, Any], key: str) -> dict[int, dict[str, Any]]:
    return {item["ID"]: item for item in reference.get(key, [])}


def station_from_poi(
    poi: dict[str, Any], reference: dict[str, Any], synced_at: str
) -> dict[str, Any]:
    """Convert one OCM POI (export or API shape) into a registry row."""
    address = poi.get("AddressInfo") or {}
    ocm_id = poi.get("ID")
    if not isinstance(ocm_id, int):
        raise ValueError("OCM record has no integer ID")
    latitude, longitude = address.get("Latitude"), address.get("Longitude")
    if latitude is not None and not -90 <= latitude <= 90:
        raise ValueError(f"OCM {ocm_id}: latitude out of range")
    if longitude is not None and not -180 <= longitude <= 180:
        raise ValueError(f"OCM {ocm_id}: longitude out of range")

    providers = _titles(reference, "DataProviders")
    operators = _titles(reference, "Operators")
    connector_types = _titles(reference, "ConnectionTypes")
    provider = poi.get("DataProvider") or providers.get(poi.get("DataProviderID"), {})
    operator = poi.get("OperatorInfo") or operators.get(poi.get("OperatorID"), {})
    connectors = []
    for item in poi.get("Connections") or []:
        kind = item.get("ConnectionType") or connector_types.get(
            item.get("ConnectionTypeID"), {}
        )
        connectors.append(
            {
                "type": kind.get("Title"),
                "rated_power_kw": item.get("PowerKW"),
                "quantity": item.get("Quantity"),
            }
        )
    rated = [c["rated_power_kw"] for c in connectors if c["rated_power_kw"]]
    return {
        "station_id": f"evos-in-{ocm_id}",
        "ocm_id": ocm_id,
        "ocm_uuid": poi.get("UUID"),
        "name": address.get("Title"),
        "latitude": latitude,
        "longitude": longitude,
        "state": normalise_state(address.get("StateOrProvince")),
        "state_raw": address.get("StateOrProvince"),
        "city": normalise_city(address.get("Town")),
        "city_raw": address.get("Town"),
        "operator": operator.get("Title"),
        "connectors_json": json.dumps(connectors),
        "max_rated_power_kw": max(rated) if rated else None,
        "provider": provider.get("Title"),
        "attribution": f"Open Charge Map; data provider: {provider.get('Title')}",
        "licence": provider.get("License"),
        "source_metadata_json": json.dumps(poi, ensure_ascii=False),
        "source_last_update": poi.get("DateLastStatusUpdate")
        or poi.get("DateCreated"),
        "synced_at": synced_at,
        "sync_status": "present_in_last_sync",
    }


def sync(
    connection: sqlite3.Connection,
    pois: Iterable[dict[str, Any]],
    reference: dict[str, Any],
    run_info: dict[str, Any],
) -> dict[str, Any]:
    """Upsert POIs by OCM ID. Stations absent from this run are kept and flagged."""
    synced_at = datetime.now(UTC).isoformat()
    rows: dict[int, dict[str, Any]] = {}
    retrieved, failed = 0, []
    for poi in pois:
        retrieved += 1
        country = (poi.get("AddressInfo") or {}).get("CountryID", INDIA_COUNTRY_ID)
        try:
            if country != INDIA_COUNTRY_ID:
                raise ValueError(f"OCM {poi.get('ID')}: not an Indian record")
            row = station_from_poi(poi, reference, synced_at)
        except (ValueError, TypeError, KeyError) as error:
            failed.append(str(error))
            continue
        rows[row["ocm_id"]] = row
    if not rows:
        raise ValueError("Sync produced no valid stations; registry left unchanged")

    columns = list(next(iter(rows.values())))
    updates = ", ".join(f"{c}=excluded.{c}" for c in columns if c != "station_id")
    with connection:
        connection.execute("UPDATE stations SET sync_status='missing_from_last_sync'")
        connection.executemany(
            f"INSERT INTO stations ({', '.join(columns)}) "
            f"VALUES ({', '.join(':' + c for c in columns)}) "
            f"ON CONFLICT(station_id) DO UPDATE SET {updates}",
            list(rows.values()),
        )
        positions = Counter(
            (r["latitude"], r["longitude"])
            for r in rows.values()
            if r["latitude"] is not None
        )
        report = {
            **run_info,
            "synced_at": synced_at,
            "records_retrieved": retrieved,
            "unique_station_ids": len(rows),
            "duplicate_ids": retrieved - len(failed) - len(rows),
            "failed_records": len(failed),
            "failure_examples": failed[:10],
            # Reported for review only: coordinates alone never merge stations.
            "shared_coordinate_groups": sum(1 for n in positions.values() if n > 1),
            "state_unresolved": sum(1 for r in rows.values() if r["state"] is None),
            "city_missing": sum(1 for r in rows.values() if r["city"] is None),
            "completeness_established": False,
        }
        connection.execute(
            "INSERT INTO sync_runs VALUES (?, ?)", (synced_at, json.dumps(report))
        )
    return report


def add_mapping(
    connection: sqlite3.Connection,
    source: str,
    source_station_id: str,
    station_id: str,
    *,
    status: str = "unresolved",
    evidence: str | None = None,
) -> None:
    """Record a source-to-OCM identity link; only documented evidence verifies it."""
    if status not in MAPPING_STATUSES:
        raise ValueError(f"Unknown mapping status: {status}")
    if status == "verified" and not (evidence or "").strip():
        raise ValueError("A verified mapping requires written evidence")
    if get_station(connection, station_id) is None:
        raise ValueError(f"Unknown station: {station_id}")
    with connection:
        connection.execute(
            "INSERT OR REPLACE INTO source_mappings VALUES (?, ?, ?, ?, ?)",
            (source, source_station_id, station_id, status, evidence),
        )
        if status == "unresolved":
            connection.execute(
                "UPDATE stations SET forecast_status='mapping_unverified' "
                "WHERE station_id=? AND forecast_status='no_usage_data'",
                (station_id,),
            )


def get_station(
    connection: sqlite3.Connection, station_id: str
) -> dict[str, Any] | None:
    row = connection.execute(
        "SELECT * FROM stations WHERE station_id=?", (station_id,)
    ).fetchone()
    return _public(row, with_metadata=True) if row else None


def _where(state: str | None, city: str | None) -> tuple[str, list[str]]:
    clauses, values = [], []
    if state:
        clauses.append("state=?")
        values.append(normalise_state(state) or state)
    if city:
        clauses.append("city=?")
        values.append(normalise_city(city) or city)
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), values


def list_stations(
    connection: sqlite3.Connection,
    *,
    state: str | None = None,
    city: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[dict[str, Any]]:
    where, values = _where(state, city)
    rows = connection.execute(
        f"SELECT * FROM stations{where} ORDER BY ocm_id LIMIT ? OFFSET ?",
        [*values, limit, offset],
    )
    return [_public(row) for row in rows]


def status_counts(
    connection: sqlite3.Connection,
    *,
    state: str | None = None,
    city: str | None = None,
) -> dict[str, int]:
    where, values = _where(state, city)
    return dict(
        connection.execute(
            f"SELECT forecast_status, COUNT(*) FROM stations{where} "
            "GROUP BY forecast_status",
            values,
        ).fetchall()
    )


def _public(row: sqlite3.Row, *, with_metadata: bool = False) -> dict[str, Any]:
    station = dict(row)
    station["connectors"] = json.loads(station.pop("connectors_json"))
    metadata = station.pop("source_metadata_json")
    if with_metadata:
        station["source_metadata"] = json.loads(metadata)
    return station
