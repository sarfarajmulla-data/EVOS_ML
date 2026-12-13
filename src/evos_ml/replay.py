"""Replay of held-out test forecasts, so a UI can show forecast against actual."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from evos_ml.forecaster import ForecastError

HORIZONS = (15, 30, 45, 60)
STEP = pd.Timedelta(minutes=15)


@lru_cache(maxsize=2)
def _load(path: str, modified: int) -> pd.DataFrame:
    return pd.read_parquet(path)


def replay(path: Path, station_id: str, at: datetime | None, hours: int) -> dict[str, Any]:
    if not path.is_file():
        raise ForecastError("replay_unavailable", "Run scripts/train_final.py first")
    table = _load(str(path), path.stat().st_mtime_ns)
    rows = table[table["station_id"] == station_id].sort_values("issue_time")
    if rows.empty:
        raise ForecastError("unknown_station", "No held-out results for this station")
    issued = pd.DatetimeIndex(rows["issue_time"])
    if at is None:
        position = len(rows) - 1
    else:
        moment = pd.Timestamp(at)
        if moment.tzinfo is not None:
            raise ForecastError("bad_timestamp", "Research times carry no timezone")
        position = issued.searchsorted(moment, side="right") - 1
    if position < 0:
        raise ForecastError("outside_replay", "Time is before the held-out period")
    row, now = rows.iloc[position], issued[position]
    # Actual power in a slot is the 15-minute target of the issue time before it.
    start = now - pd.Timedelta(hours=hours)
    past = rows[(issued + STEP > start) & (issued + STEP <= now)]
    return {
        "station_id": station_id,
        "dataset": "MP-EVData, held-out test period (not live data)",
        "issue_time": now.isoformat(),
        "available": {"from": issued[0].isoformat(), "to": issued[-1].isoformat()},
        "history": [
            {"interval_start": (t + STEP).isoformat(), "power_kw": float(v)}
            for t, v in zip(past["issue_time"], past["target_1"])
        ],
        "forecast": [
            {
                "horizon_minutes": h,
                "interval_start": (now + pd.Timedelta(minutes=h)).isoformat(),
                "power_kw": float(row[f"random_forest_{step}"]),
                "actual_kw": float(row[f"target_{step}"]),
                "previous_day_kw": float(row[f"previous_day_{step}"]),
            }
            for step, h in enumerate(HORIZONS, 1)
        ],
    }
