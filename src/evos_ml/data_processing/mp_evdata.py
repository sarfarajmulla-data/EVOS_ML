"""Load and inspect the publisher-provided MP-EVData profile workbook."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROFILE_INTERVAL = pd.Timedelta(minutes=15)
TARGET_YEAR = 2024
POWER_COLUMN = "power"
TIME_COLUMN = "datetime"


def _as_timestamp(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values):
        return pd.to_datetime(values, unit="D", origin="1899-12-30")
    return pd.to_datetime(values, errors="raise")


def load_station_metadata(workbook: Path) -> dict[str, dict[str, object]]:
    metadata = pd.read_excel(workbook, sheet_name=0)
    required = {"ID", "Charging Prototypes"}
    if not required.issubset(metadata.columns):
        raise ValueError(f"Station metadata must contain columns {sorted(required)}")
    metadata = metadata.dropna(subset=["ID", "Charging Prototypes"])
    return {
        str(row["ID"]): {
            "prototype": str(row["Charging Prototypes"]),
            "single_pile_power_kw": row.get("Single-pile Power（kW）"),
            "capacity_kw": row.get("Capacity（kW）"),
            "equipment_type": row.get("Equipment Type"),
            "price_type": row.get("Price"),
        }
        for _, row in metadata.iterrows()
    }


def load_power_series(
    workbook: Path,
    station_id: str = "A1",
    year: int = TARGET_YEAR,
) -> pd.Series:
    """Return one station's power profile, restricted to the reported year."""
    excel = pd.ExcelFile(workbook)
    if station_id not in excel.sheet_names:
        raise ValueError(f"Station sheet {station_id!r} is not present in the workbook")

    frame = pd.read_excel(workbook, sheet_name=station_id)
    if POWER_COLUMN not in frame.columns:
        available = [column for column in frame.columns if column != TIME_COLUMN]
        raise ValueError(
            f"Station {station_id} is not a power profile; "
            f"available measurement columns: {available}"
        )
    if TIME_COLUMN not in frame.columns:
        raise ValueError(f"Station {station_id} has no {TIME_COLUMN!r} column")

    timestamps = _as_timestamp(frame[TIME_COLUMN])
    if timestamps.isna().any():
        raise ValueError(f"Station {station_id} contains invalid timestamps")
    values = pd.to_numeric(frame[POWER_COLUMN], errors="coerce")
    profile = pd.Series(values.to_numpy(dtype=float), index=timestamps, name="load_kw")
    if profile.index.has_duplicates:
        raise ValueError(f"Station {station_id} contains duplicate timestamps")
    profile = profile.sort_index()
    start = pd.Timestamp(year=year, month=1, day=1)
    end = pd.Timestamp(year=year + 1, month=1, day=1)
    profile = profile.loc[(profile.index >= start) & (profile.index < end)]
    if profile.empty:
        raise ValueError(f"Station {station_id} has no data in {year}")

    if profile.isna().any() or not np.isfinite(profile.dropna()).all():
        raise ValueError(f"Station {station_id} contains missing or non-finite power")
    if (profile < 0).any():
        raise ValueError(f"Station {station_id} contains negative power")
    if not ((profile.index.minute % 15 == 0) & (profile.index.second == 0)).all():
        raise ValueError(f"Station {station_id} has timestamps off the 15-minute grid")
    expected = pd.date_range(profile.index.min(), profile.index.max(), freq=PROFILE_INTERVAL)
    return profile.reindex(expected)


def inspect_workbook(workbook: Path) -> dict[str, object]:
    excel = pd.ExcelFile(workbook)
    stations = load_station_metadata(workbook)
    station_reports = []
    for station_id in excel.sheet_names[1:]:
        frame = pd.read_excel(workbook, sheet_name=station_id)
        measurement_columns = [column for column in frame if column != TIME_COLUMN]
        measurement = measurement_columns[0] if measurement_columns else None
        timestamps = _as_timestamp(frame[TIME_COLUMN])
        deltas = timestamps.sort_values().diff().dropna()
        year_start = pd.Timestamp(year=TARGET_YEAR, month=1, day=1)
        year_end = pd.Timestamp(year=TARGET_YEAR + 1, month=1, day=1)
        station_reports.append(
            {
                "station_id": station_id,
                "prototype": stations.get(station_id, {}).get("prototype"),
                "measurement_column": measurement,
                "unit": "kW (profile column 'power')" if measurement == POWER_COLUMN else "count",
                "row_count": int(len(frame)),
                "target_year_row_count": int(
                    ((timestamps >= year_start) & (timestamps < year_end)).sum()
                ),
                "outside_target_year_rows": int(
                    ((timestamps < year_start) | (timestamps >= year_end)).sum()
                ),
                "missing_measurements": (
                    int(frame[measurement].isna().sum()) if measurement is not None else None
                ),
                "duplicate_timestamps": int(timestamps.duplicated().sum()),
                "start": timestamps.min().isoformat(),
                "end": timestamps.max().isoformat(),
                "non_15_minute_steps": int((deltas != PROFILE_INTERVAL).sum()),
            }
        )
    return {
        "workbook": workbook.name,
        "source_doi": "10.6084/m9.figshare.29882366.v3",
        "profile_interval_minutes": 15,
        "target_year": TARGET_YEAR,
        "station_count_in_metadata": len(stations),
        "stations": station_reports,
    }
