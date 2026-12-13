"""Load Indian stations into the registry from the OCM export or the OCM API.

Export (no key):
    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/openchargemap/ocm-export.git data/raw/open_charge_map/ocm-export
    git -C data/raw/open_charge_map/ocm-export sparse-checkout set data/IN
    python scripts/sync_stations.py

API (needs OPEN_CHARGE_MAP_API_KEY in .env):
    python scripts/sync_stations.py --source api
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from dotenv import load_dotenv

from evos_ml import registry
from evos_ml.ingestion.open_charge_map import (
    get_india_pois,
    get_reference_data,
    read_export,
)

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / "data" / "raw" / "open_charge_map" / "ocm-export"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=("export", "api"), default="export")
    parser.add_argument("--export-dir", type=Path, default=EXPORT)
    parser.add_argument(
        "--database", type=Path, default=ROOT / "data" / "processed" / "stations.db"
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "artifacts" / "final" / "station_sync.json",
    )
    args = parser.parse_args()

    if args.source == "export":
        pois, reference, run_info = read_export(args.export_dir)
        revision = subprocess.run(
            ["git", "-C", str(args.export_dir), "log", "-1", "--format=%H %cI"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        run_info["source_revision"] = revision or None
    else:
        load_dotenv(ROOT / ".env")
        cache = ROOT / ".cache" / "api"
        reference = get_reference_data(cache)
        pois, run_info = get_india_pois(cache)

    connection = registry.connect(args.database)
    report = registry.sync(connection, pois, reference, run_info)
    report["forecast_status_counts"] = registry.status_counts(connection)
    connection.close()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
