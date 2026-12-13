"""Train, evaluate and save the four-horizon station-power forecaster.

    python scripts/train_final.py                      # writes artifacts/final/
    python scripts/train_final.py --output-dir artifacts/audit_runs/repeat
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from evos_ml.data_processing.intervals import quality_report
from evos_ml.data_processing.mp_evdata import inspect_workbook, load_power_series
from evos_ml.data_processing.sessions import (
    AsOfView,
    acquire_sessions,
    load_sessions,
    publisher_profile,
)
from evos_ml.ingestion.figshare import acquire_mp_evdata
from evos_ml.training import multi_horizon as mh

ROOT = Path(__file__).resolve().parents[1]
MODEL_VERSION = "evos-mh-1.2.0"
BUNDLE_NAME = "evos_forecaster.joblib"
# A sanity guard on inputs and outputs. 2x rejected real load at a fast-growing station.
PLAUSIBLE_FACTOR = 5
TARGET = (
    "session-derived average charging power (kW) per station for each of the next "
    "four 15-minute intervals; not metered telemetry"
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "final")
    args = parser.parse_args()
    output: Path = args.output_dir
    bundle_path = output / BUNDLE_NAME
    if bundle_path.exists() or (output / "evaluation.json").exists():
        raise SystemExit(
            "Refusing to overwrite an existing model; choose a new --output-dir"
        )

    workbook, manifest = acquire_mp_evdata(ROOT / "data" / "raw" / "mp_evdata")
    power = [
        s["station_id"]
        for s in inspect_workbook(workbook)["stations"]
        if s["measurement_column"] == "power"
    ]
    series = {f"mpev:{sid}": load_power_series(workbook, sid) for sid in power}
    session_file = acquire_sessions(ROOT / "data" / "raw" / "mp_evdata_sessions")
    sessions = load_sessions(session_file, power)
    known = {}
    for sid in power:
        published = series[f"mpev:{sid}"]
        rebuilt = publisher_profile(sessions[sid], published.index)
        error = float((rebuilt - published).abs().mean())
        if error > 0.1:
            raise SystemExit(f"{sid}: session rebuild differs by {error:.3f} kW")
        view = AsOfView(sessions[sid], published.index)
        known[f"mpev:{sid}"] = view.windows(mh.LAGS, mh.MEANS)
        print(f"{sid}: published profile rebuilt, mean error {error:.3f} kW")
    result = mh.run_experiment(
        series, log=lambda m: print(m, flush=True), known_by_station=known
    )

    selected = result["selected"]
    validation = result["validation"]
    test = result["test"]
    # Must beat every baseline on both the station-weighted and the pooled error.
    approved = selected not in mh.BASELINES and all(
        test[selected]["mae_ratio_vs_persistence"]
        < test[name]["mae_ratio_vs_persistence"]
        and test[selected]["pooled"]["mae_kw"] < test[name]["pooled"]["mae_kw"]
        for name in mh.BASELINES
    )
    training_end = pd.Timestamp(mh.TEST_PERIOD[0])
    stations = {}
    for station_id, values in series.items():
        ratios = {
            name: validation[name]["stations"][station_id]["mae_ratio_vs_persistence"]
            for name in (selected, *mh.BASELINES)
        }
        beats = all(ratios[selected] <= ratios[name] for name in mh.BASELINES)
        stations[station_id] = {
            "forecast_status": (
                "forecast_available" if beats else "model_not_validated"
            ),
            "validation_mae_ratio_vs_persistence": ratios,
            "max_plausible_kw": PLAUSIBLE_FACTOR * float(values[values.index < training_end].max()),
            "data_quality": quality_report(values),
        }

    metadata = {
        "model_name": selected,
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "target": TARGET,
        "history_definition": (
            "Power as known at issue time. In training and testing: finished "
            "sessions at their real average power, connected cars at the average "
            "of sessions already finished; slots at least 23 hours old at their "
            "published value."
        ),
        "unit": "kW",
        "interval_minutes": 15,
        "history_intervals": mh.HISTORY,
        "horizon_minutes": [15 * h for h in mh.HORIZONS],
        "feature_names": list(mh.FEATURE_NAMES),
        "target_transform": "(future kW - current kW) / max(7-day mean kW, 1)",
        "prediction_bounds_kw": {
            "minimum": 0.0,
            "maximum": f"{PLAUSIBLE_FACTOR} x the station largest value before the test period",
        },
        "model_config": result["rf_config"]
        if selected == "random_forest"
        else {},
        "selection_rationale": (
            f"{selected} had the lowest mean MAE ratio versus persistence across "
            "three rolling-origin validation months (Aug-Oct 2024); the test period "
            "was not used for selection."
        ),
        "training_period": {"from": "2024-01-01", "before": mh.TEST_PERIOD[0]},
        "validation_folds": mh.VALIDATION_FOLDS,
        "test_period": mh.TEST_PERIOD,
        "approval": {
            "beats_baselines_on_test": approved,
            "operational": False,
            "reason": (
                "Research model only: targets are derived from charging sessions "
                "(not metered), from eight usable of ten hand-picked stations in "
                "one Chinese city, with no Indian ground truth."
            ),
        },
        "provenance": {
            "dataset": "MP-EVData",
            "doi": manifest["doi"],
            "file": manifest["file_name"],
            "md5": manifest["verified_md5"],
            "licence": "CC BY 4.0 (stated by the publisher; API licence field empty)",
            "source_time_zone": "not declared; treated as station-local clock time",
        },
        "validation_mae_ratio": {
            n: r["mae_ratio_vs_persistence"] for n, r in result["validation"].items()
        },
        "test_summary": {
            n: {k: r[k] for k in ("mae_ratio_vs_persistence", "pooled")}
            for n, r in result["test"].items()
        },
        "stations": stations,
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {**metadata, "model": result["selected_model_object"]},
        bundle_path,
        compress=("xz", 3),  # about 53 MB; GitHub rejects files above 100 MB
    )
    report = {
        **metadata,
        **{
            key: result[key]
            for key in (
                "validation",
                "rf_search",
                "rf_level_target_ablation",
                "test",
                "test_network",
                "held_out_station",
                "rf_feature_importance",
                "rows",
            )
        },
        "artifact": {"file": BUNDLE_NAME, "sha256": sha256(bundle_path)},
    }
    (output / "evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    table = result["test_rows"][
        ["station_id", "now_kw", *mh.TARGETS]
    ].reset_index()
    for name, values in result["test_predictions"].items():
        for i, h in enumerate(mh.HORIZONS):
            table[f"{name}_{h}"] = values[:, i].astype("float32")
    pd.DataFrame(table).to_parquet(output / "test_predictions.parquet", index=False)
    print(f"saved {bundle_path} sha256={report['artifact']['sha256']}")
    print(f"selected={selected} approved_on_test={approved}")


if __name__ == "__main__":
    main()
