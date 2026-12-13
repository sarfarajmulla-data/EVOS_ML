"""Acquire, profile, and independently evaluate the added session datasets."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evos_ml.ingestion.gridcharge import (
    acquire_gridcharge_sessions,
    build_gridcharge_daily_targets,
    compare_gridcharge_scotland_sample,
)
from evos_ml.ingestion.ieee import (
    acquire_ieee_transactions,
    build_ieee_daily_targets,
)
from evos_ml.ingestion.scotland import acquire_scotland
from evos_ml.ingestion.zenodo_demand import (
    acquire_zenodo_18727698,
    profile_zenodo_18727698,
)
from evos_ml.training.daily_sessions import train_daily_session_experiment

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DEFAULT_ARTIFACTS = ROOT / "artifacts"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_ARTIFACTS,
        help=(
            "Write reports and models under this directory. Use a new directory "
            "to preserve previous benchmark outputs."
        ),
    )
    args = parser.parse_args()
    reports = args.output_root / "reports"
    models = args.output_root / "models"
    expected_outputs = [
        reports / "expanded_dataset_experiments.json",
        reports / "gridcharge_profile.json",
        reports / "gridcharge_daily_session_energy.json",
        reports / "ieee_profile.json",
        reports / "ieee_daily_session_energy.json",
        reports / "zenodo_18727698_profile.json",
        models / "gridcharge_daily_session_energy.joblib",
        models / "ieee_daily_session_energy.joblib",
    ]
    existing_outputs = [path for path in expected_outputs if path.exists()]
    if existing_outputs:
        raise SystemExit(
            "Refusing to overwrite existing experiment outputs. Choose a new "
            "--output-root to preserve previous results."
        )
    reports.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    source_results: dict[str, Any] = {}
    scotland_archive, scotland_manifest = acquire_scotland(RAW / "scotland")

    gridcharge_files, gridcharge_manifest = acquire_gridcharge_sessions(
        RAW / "gridcharge" / "sessions"
    )
    gridcharge_targets, gridcharge_profile = build_gridcharge_daily_targets(
        gridcharge_files, revision=str(gridcharge_manifest["revision"])
    )
    gridcharge_profile["acquisition"] = {
        "revision": gridcharge_manifest["revision"],
        "license": gridcharge_manifest["license"],
        "file_count": gridcharge_manifest["file_count"],
        "total_bytes": gridcharge_manifest["total_bytes"],
    }
    gridcharge_profile["source_overlap_sample"] = (
        compare_gridcharge_scotland_sample(gridcharge_files, scotland_archive)
    )
    _write_json(reports / "gridcharge_profile.json", gridcharge_profile)
    gridcharge_experiment = train_daily_session_experiment(
        gridcharge_targets["session_start_energy_kwh"],
        experiment_id="gridcharge_daily_session_energy",
        source={
            "name": "GridCharge",
            "revision": gridcharge_manifest["revision"],
            "license": gridcharge_manifest["license"],
            "scope": "aggregate all recorded CP IDs in the source",
        },
        target_definition=(
            "sum of reported Consumed(kWh) values for sessions with a source start "
            "timestamp on each calendar date"
        ),
        unit="kWh of reported session energy associated with session starts/day",
        validation_windows=[
            ("2024-11-01", "2024-12-31"),
            ("2025-01-01", "2025-02-28"),
            ("2025-03-01", "2025-04-30"),
        ],
        test_start="2025-05-01",
        test_end="2025-07-31",
        model_path=models / "gridcharge_daily_session_energy.joblib",
        report_path=reports / "gridcharge_daily_session_energy.json",
    )
    source_results["gridcharge"] = {
        "acquisition": gridcharge_manifest,
        "profile_report": str(reports / "gridcharge_profile.json"),
        "experiment_report": str(reports / "gridcharge_daily_session_energy.json"),
        "selected_model": gridcharge_experiment["selected_model"],
        "test_metrics": gridcharge_experiment["test_metrics"],
        "source_overlap_sample": gridcharge_profile["source_overlap_sample"],
    }

    ieee_csv, ieee_code, ieee_manifest = acquire_ieee_transactions(RAW / "ieee")
    ieee_targets, ieee_profile = build_ieee_daily_targets(ieee_csv)
    ieee_profile["acquisition"] = {
        "doi": ieee_manifest["doi"],
        "catalogue_license": ieee_manifest["catalogue_license"],
        "figshare_api_license": ieee_manifest["figshare_api_license"],
        "csv_file": ieee_csv.name,
        "companion_code_file": ieee_code.name,
    }
    _write_json(reports / "ieee_profile.json", ieee_profile)
    ieee_experiment = train_daily_session_experiment(
        ieee_targets["session_start_energy_kwh"],
        experiment_id="ieee_daily_session_energy",
        source={
            "name": "IEEE-associated EV charging transaction dataset",
            "doi": ieee_manifest["doi"],
            "license_note": ieee_manifest["license_note"],
            "scope": "aggregate all chargers in the source network",
        },
        target_definition=(
            "sum of valid reported Demand values for sessions grouped by source "
            "StartDay"
        ),
        unit="kWh of reported session energy associated with session starts/day",
        validation_windows=[
            ("2022-04-01", "2022-04-30"),
            ("2022-05-01", "2022-05-31"),
            ("2022-06-01", "2022-06-30"),
        ],
        test_start="2022-07-25",
        test_end="2022-09-30",
        model_path=models / "ieee_daily_session_energy.joblib",
        report_path=reports / "ieee_daily_session_energy.json",
    )
    source_results["ieee"] = {
        "acquisition": ieee_manifest,
        "profile_report": str(reports / "ieee_profile.json"),
        "experiment_report": str(reports / "ieee_daily_session_energy.json"),
        "selected_model": ieee_experiment["selected_model"],
        "test_metrics": ieee_experiment["test_metrics"],
    }

    zenodo_files, zenodo_manifest = acquire_zenodo_18727698(
        RAW / "zenodo_18727698"
    )
    zenodo_by_name = {path.name: path for path in zenodo_files}
    zenodo_profile = profile_zenodo_18727698(
        zenodo_by_name["Master file scotland dataset.zip"],
        zenodo_by_name["glasgow datasets.zip"],
        overlap_reference_archive=(
            scotland_archive
        ),
    )
    zenodo_profile["acquisition"] = {
        "doi": zenodo_manifest["doi"],
        "license": zenodo_manifest["license"],
        "files": [
            {"name": item["name"], "checksum": item["checksum"]}
            for item in zenodo_manifest["files"]
        ],
    }
    _write_json(reports / "zenodo_18727698_profile.json", zenodo_profile)
    source_results["zenodo_18727698"] = {
        "acquisition": zenodo_manifest,
        "chargeplace_scotland_overlap_reference": {
            "doi": scotland_manifest["doi"],
            "license": scotland_manifest["license"],
        },
        "profile_report": str(reports / "zenodo_18727698_profile.json"),
        "modeling_decision": zenodo_profile["modeling_decision"],
    }

    source_results["acn_data"] = {
        "status": "authentication_required",
        "api_access": "unauthenticated API request returned HTTP 401",
        "token_configured": bool(os.environ.get("ACN_DATA_API_TOKEN")),
        "modeling_decision": (
            "No ACN observations acquired; requires a registered account and valid "
            "API token. Current/voltage assumptions are not substituted for data."
        ),
    }
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "purpose": (
            "Source-specific daily session-energy experiments. These targets are "
            "not station kW and are not combined across datasets."
        ),
        "sources": source_results,
    }
    _write_json(reports / "expanded_dataset_experiments.json", report)
    print(json.dumps(report, indent=2, default=str, allow_nan=False))


if __name__ == "__main__":
    main()
