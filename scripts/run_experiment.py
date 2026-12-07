"""Acquire MP-EVData, inspect its schema, and run the A1 forecasting experiment."""

from __future__ import annotations

import json
from pathlib import Path

from evos_ml.data_processing.mp_evdata import inspect_workbook, load_power_series
from evos_ml.ingestion.figshare import acquire_mp_evdata
from evos_ml.training.forecasting import train_experiment

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "mp_evdata"
REPORT_DIR = ROOT / "artifacts" / "reports"
MODEL_PATH = ROOT / "artifacts" / "models" / "mp_evdata_a1.joblib"


def main() -> None:
    workbook, manifest = acquire_mp_evdata(RAW_DIR)
    inspection = inspect_workbook(workbook)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "mp_evdata_inspection.json").write_text(
        json.dumps(inspection, indent=2) + "\n", encoding="utf-8"
    )

    station_id = "A1"
    profile = load_power_series(workbook, station_id=station_id)
    station_metadata = next(
        station for station in inspection["stations"] if station["station_id"] == station_id
    )
    related_station_id = "A2"
    related_station_metadata = next(
        station
        for station in inspection["stations"]
        if station["station_id"] == related_station_id
    )
    related_series = {
        related_station_id: load_power_series(
            workbook, station_id=related_station_id
        )
    }
    forward_holdout_series = load_power_series(
        workbook, station_id=station_id, year=2025
    )
    forward_holdout_related_series = {
        related_station_id: load_power_series(
            workbook, station_id=related_station_id, year=2025
        )
    }
    report = train_experiment(
        profile,
        MODEL_PATH,
        REPORT_DIR / "mp_evdata_a1_evaluation.json",
        manifest,
        station_metadata,
        station_id=station_id,
        related_series=related_series,
        related_station_metadata={
            related_station_id: related_station_metadata
        },
        forward_holdout_series=forward_holdout_series,
        forward_holdout_related_series=forward_holdout_related_series,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
