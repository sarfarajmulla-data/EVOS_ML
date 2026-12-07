"""Train a separate session-start energy-demand experiment on Jiaxing records."""

from __future__ import annotations

import json
from pathlib import Path

from dotenv import load_dotenv

from evos_ml.ingestion.jiaxing import (
    acquire_jiaxing,
    build_jiaxing_post_start_energy_series,
)
from evos_ml.training.forecasting import train_experiment

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "jiaxing"
MODEL_PATH = ROOT / "artifacts" / "models" / "jiaxing_post_77_energy.joblib"
REPORT_PATH = ROOT / "artifacts" / "reports" / "jiaxing_post_77_evaluation.json"


def main() -> None:
    load_dotenv(ROOT / ".env")
    archive_path, source_manifest = acquire_jiaxing(RAW_DIR)
    series, target_metadata = build_jiaxing_post_start_energy_series(
        archive_path, post_id="77"
    )
    report = train_experiment(
        series,
        MODEL_PATH,
        REPORT_PATH,
        source_manifest,
        target_metadata,
        station_id="Jiaxing:ChargingPost:77",
        experiment_id="jiaxing_post_77_energy",
        target=target_metadata["target_definition"],
        unit=target_metadata["unit"],
        metric_unit_key="kwh_per_15min_bin",
        dataset_name="Jiaxing EV charging transactions",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
