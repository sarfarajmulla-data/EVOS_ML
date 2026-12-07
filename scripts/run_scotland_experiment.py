"""Train a separate session-start energy experiment on Scotland records."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from evos_ml.ingestion.scotland import (
    acquire_scotland,
    build_scotland_session_start_energy_series,
)
from evos_ml.training.forecasting import train_experiment

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "scotland"
MODEL_PATH = ROOT / "artifacts" / "models" / "scotland_session_start_energy.joblib"
REPORT_PATH = ROOT / "artifacts" / "reports" / "scotland_session_start_energy.json"
TRAIN_START = pd.Timestamp("2024-02-08 00:00:00")
HOLDOUT_START = pd.Timestamp("2025-01-01 00:00:00")
HOLDOUT_END = pd.Timestamp("2025-02-28 23:45:00")


def main() -> None:
    archive, manifest = acquire_scotland(RAW_DIR)
    complete_series, target_metadata = build_scotland_session_start_energy_series(
        archive, TRAIN_START, HOLDOUT_END
    )
    training = complete_series.loc[: HOLDOUT_START - pd.Timedelta(minutes=15)]
    holdout = complete_series.loc[HOLDOUT_START:]
    target_metadata.update(
        {
            "training_window_start": training.index.min().isoformat(),
            "training_window_end": training.index.max().isoformat(),
            "holdout_window_start": holdout.index.min().isoformat(),
            "holdout_window_end": holdout.index.max().isoformat(),
            "excluded_before_training": (
                "The source has missing calendar days before 2024-02-08; "
                "training begins after the observed 2024-02-04 through 2024-02-07 gap."
            ),
            "excluded_after_holdout": (
                "March 2025 is absent from the source and April 2025 is not used; "
                "the holdout ends at 2025-02-28."
            ),
        }
    )
    report = train_experiment(
        training,
        MODEL_PATH,
        REPORT_PATH,
        manifest,
        target_metadata,
        station_id="Scotland:recorded_public_sessions",
        experiment_id="scotland_session_start_energy",
        target=str(target_metadata["target_definition"]),
        unit=str(target_metadata["unit"]),
        metric_unit_key="kwh_per_15min_bin",
        dataset_name="ChargePlaceScotland session records",
        forward_holdout_series=holdout,
    )
    report["source_profile"] = target_metadata
    report["interpretation"] = (
        "This separate experiment forecasts recorded session-start energy. "
        "It is not a forecast of interval-delivered energy, station power, or "
        "the MP-EVData A1 target."
    )
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
