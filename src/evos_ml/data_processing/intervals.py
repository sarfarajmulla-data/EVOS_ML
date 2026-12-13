"""Validated 15-minute station-interval data: units, time zones and gaps."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

INTERVAL = pd.Timedelta(minutes=15)
VALUE_COLUMNS = {"power_kw": 1.0, "interval_energy_kwh": 4.0}
INDIA = ZoneInfo("Asia/Kolkata")


def energy_to_power_kw(interval_energy_kwh: float) -> float:
    """Average kW over 15 minutes. Only valid for energy delivered in that interval."""
    return interval_energy_kwh * VALUE_COLUMNS["interval_energy_kwh"]


def normalise_timestamp(original: str, source_timezone: str | None) -> dict[str, object]:
    """Keep the original value; convert only when a time zone is actually known."""
    parsed = datetime.fromisoformat(original)
    if parsed.tzinfo is None and source_timezone:
        parsed = parsed.replace(tzinfo=ZoneInfo(source_timezone))
    known = parsed.tzinfo is not None
    return {
        "original": original,
        "source_timezone": source_timezone,
        "utc": parsed.astimezone(ZoneInfo("UTC")).isoformat() if known else None,
        "india_local": parsed.astimezone(INDIA).isoformat() if known else None,
    }


def regular_series(values: pd.Series, name: str = "station") -> pd.Series:
    """Validate a power series and put it on a full grid; gaps stay NaN, never zero."""
    if not isinstance(values.index, pd.DatetimeIndex) or values.index.hasnans:
        raise ValueError(f"{name}: timestamps are missing or invalid")
    values = values.astype(float).sort_index()
    if values.index.has_duplicates:
        raise ValueError(f"{name}: duplicate timestamps")
    on_grid = (values.index.minute % 15 == 0) & (values.index.second == 0)
    if not on_grid.all():
        raise ValueError(f"{name}: timestamps off the 15-minute grid")
    present = values.dropna()
    if not np.isfinite(present).all() or (present < 0).any():
        raise ValueError(f"{name}: values must be finite and non-negative")
    grid = pd.date_range(values.index[0], values.index[-1], freq=INTERVAL)
    return values.reindex(grid)


def load_interval_csv(
    path: Path, value_column: str = "power_kw"
) -> dict[str, pd.Series]:
    """Read `station_id,timestamp,<value_column>` rows into one series per station.

    Timestamps are interval starts. Mixed or partial time-zone offsets are rejected.
    """
    if value_column not in VALUE_COLUMNS:
        raise ValueError(f"value_column must be one of {sorted(VALUE_COLUMNS)}")
    frame = pd.read_csv(path, dtype={"station_id": str})
    missing = {"station_id", "timestamp", value_column} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame["station_id"].isna().any():
        raise ValueError("Every row needs a station_id")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="ISO8601")
    power = pd.to_numeric(frame[value_column], errors="raise")
    frame["power_kw"] = power * VALUE_COLUMNS[value_column]
    return {
        station_id: regular_series(
            rows.set_index("timestamp")["power_kw"], station_id
        )
        for station_id, rows in frame.groupby("station_id")
    }


def quality_report(series: pd.Series) -> dict[str, object]:
    return {
        "start": series.index[0].isoformat(),
        "end": series.index[-1].isoformat(),
        "intervals": int(len(series)),
        "missing_intervals": int(series.isna().sum()),
        "observed_zero_intervals": int((series == 0).sum()),
        "mean_kw": float(series.mean()),
        "max_kw": float(series.max()),
    }
