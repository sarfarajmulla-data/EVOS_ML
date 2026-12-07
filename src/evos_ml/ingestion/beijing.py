"""Versioned acquisition and safe parquet inspection for the Beijing dataset."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import pyarrow.parquet as pq

from evos_ml.ingestion.figshare import (
    discover_figshare_article,
    download_figshare_file,
)

ARTICLE_ID = 31952289
ARTICLE_VERSION = 2
SUPPORTED_ORDER_FILES = {
    "2025-01": "orders_2025-01_public.parquet",
    "2025-07": "orders_2025-07_public.parquet",
}
REQUIRED_ORDER_COLUMNS = (
    "station_id",
    "pile_id",
    "duration_min",
    "charge_start_time",
    "charge_end_time",
    "total_elec_kwh",
)


def profile_beijing_parquet(path: Path) -> dict[str, object]:
    parquet = pq.ParquetFile(path)
    if "total_elec_kwh" not in parquet.schema_arrow.names:
        return {
            "row_count": parquet.metadata.num_rows,
            "schema": str(parquet.schema_arrow),
            "profile_status": "station_attribute_table_not_transactions",
        }
    missing_columns = set(REQUIRED_ORDER_COLUMNS) - set(parquet.schema_arrow.names)
    if missing_columns:
        raise ValueError(f"Beijing order file missing columns: {sorted(missing_columns)}")

    row_count = 0
    missing = {column: 0 for column in REQUIRED_ORDER_COLUMNS}
    invalid_duration = 0
    invalid_energy = 0
    unique_stations: set[str] = set()
    unique_piles: set[str] = set()
    min_start = None
    max_end = None
    min_energy = float("inf")
    max_energy = float("-inf")
    min_duration = float("inf")
    max_duration = float("-inf")
    max_energy_record: dict[str, object] | None = None
    columns_to_read = list(REQUIRED_ORDER_COLUMNS)
    if "rated_gun_power_kw" in parquet.schema_arrow.names:
        columns_to_read.append("rated_gun_power_kw")
    for batch in parquet.iter_batches(
        columns=columns_to_read, batch_size=65_536
    ):
        row_count += batch.num_rows
        columns = {name: batch.column(name) for name in REQUIRED_ORDER_COLUMNS}
        for name, array in columns.items():
            missing[name] += array.null_count
        starts = columns["charge_start_time"].to_pylist()
        ends = columns["charge_end_time"].to_pylist()
        durations = columns["duration_min"].to_pylist()
        energies = columns["total_elec_kwh"].to_pylist()
        station_ids = columns["station_id"].to_pylist()
        pile_ids = columns["pile_id"].to_pylist()
        rated_power = (
            batch.column("rated_gun_power_kw").to_pylist()
            if "rated_gun_power_kw" in columns_to_read
            else [None] * batch.num_rows
        )
        for start, end, duration, energy, station_id, pile_id, rated_kw in zip(
            starts, ends, durations, energies, station_ids, pile_ids, rated_power
        ):
            if start is not None and (min_start is None or start < min_start):
                min_start = start
            if end is not None and (max_end is None or end > max_end):
                max_end = end
            if start is None or end is None or duration is None or duration <= 0 or end <= start:
                invalid_duration += 1
            if energy is None or energy < 0:
                invalid_energy += 1
            if duration is not None:
                min_duration = min(min_duration, duration)
                max_duration = max(max_duration, duration)
            if energy is not None and math.isfinite(energy):
                min_energy = min(min_energy, energy)
                if energy > max_energy:
                    max_energy = energy
                    max_energy_record = {
                        "station_id": station_id,
                        "pile_id": pile_id,
                        "charge_start_time": start.isoformat() if start else None,
                        "charge_end_time": end.isoformat() if end else None,
                        "duration_min": duration,
                        "total_elec_kwh": energy,
                        "rated_gun_power_kw": rated_kw,
                    }
        unique_stations.update(
            value for value in columns["station_id"].to_pylist() if value is not None
        )
        unique_piles.update(
            value for value in columns["pile_id"].to_pylist() if value is not None
        )
    return {
        "row_count": row_count,
        "missing_values": missing,
        "invalid_duration_or_time_order": invalid_duration,
        "negative_or_missing_energy": invalid_energy,
        "unique_station_ids": len(unique_stations),
        "unique_pile_ids": len(unique_piles),
        "start_time_min": min_start.isoformat() if min_start is not None else None,
        "end_time_max": max_end.isoformat() if max_end is not None else None,
        "total_elec_kwh_min": min_energy if min_energy != float("inf") else None,
        "total_elec_kwh_max": max_energy if max_energy != float("-inf") else None,
        "max_energy_record": max_energy_record,
        "duration_min_min": min_duration if min_duration != float("inf") else None,
        "duration_min_max": max_duration if max_duration != float("-inf") else None,
        "station_level_kw_target": (
            "not directly observed; session energy and duration support only a "
            "session-average-power estimate, not measured interval station load"
        ),
    }


def acquire_beijing(
    output_dir: Path,
    months: Iterable[str] = ("2025-01",),
    include_stations: bool = True,
) -> list[dict[str, object]]:
    article = discover_figshare_article(ARTICLE_ID, ARTICLE_VERSION)
    requested_names = {SUPPORTED_ORDER_FILES[month] for month in months}
    if include_stations:
        requested_names.add("stations_public.parquet")
    available = {record["name"]: record for record in article["files"]}
    absent = requested_names - available.keys()
    if absent:
        raise ValueError(f"Figshare record is missing requested files: {sorted(absent)}")
    entries = []
    for name in sorted(requested_names):
        path, entry = download_figshare_file(
            ARTICLE_ID, available[name], output_dir
        )
        parquet = pq.ParquetFile(path)
        entry.update(
            {
                "doi": article["doi"],
                "article_version": article["version"],
                "license": article.get("license"),
                "source_url": article["url"],
                "row_count": parquet.metadata.num_rows,
                "row_group_count": parquet.metadata.num_row_groups,
                "schema": str(parquet.schema_arrow),
                "file_metadata": json.loads(parquet.metadata.metadata.get(b"pandas", b"{}")),
                "profile": profile_beijing_parquet(path),
            }
        )
        entries.append(entry)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "acquisition.json").write_text(
        json.dumps(entries, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return entries
