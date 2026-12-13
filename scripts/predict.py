"""Load the saved model and forecast one research station from the MP-EVData file.

    python scripts/predict.py --station mpev:A3 --last-observed 2024-12-15T12:00
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from evos_ml import forecaster
from evos_ml.data_processing.mp_evdata import load_power_series
from evos_ml.data_processing.sessions import SESSION_FILE, AsOfView, load_sessions
from evos_ml.training.multi_horizon import HISTORY

ROOT = Path(__file__).resolve().parents[1]
WORKBOOK = ROOT / "data" / "raw" / "mp_evdata" / "station-level-load-profile-15min.xlsx"
SESSIONS = ROOT / "data" / "raw" / "mp_evdata_sessions" / SESSION_FILE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--station", default="mpev:A3")
    parser.add_argument("--last-observed", default="2024-12-15T12:00")
    args = parser.parse_args()
    bundle = forecaster.load_bundle(ROOT / forecaster.DEFAULT_BUNDLE)
    sheet = args.station.removeprefix("mpev:")
    index = load_power_series(WORKBOOK, sheet).index
    sessions = load_sessions(SESSIONS, [sheet])[sheet]
    # What a live client would have seen at that moment, not the published profile.
    window = AsOfView(sessions, index).history(
        pd.Timestamp(args.last_observed), HISTORY
    )
    try:
        result = forecaster.forecast_station(
            bundle,
            args.station,
            list(window.index.to_pydatetime()),
            window.tolist(),
        )
    except forecaster.ForecastError as error:
        raise SystemExit(f"{error.code}: {error.message}") from error
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
