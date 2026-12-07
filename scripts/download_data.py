"""Attempt each independently available public source and write a status report."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

from evos_ml.data_processing.mp_evdata import inspect_workbook
from evos_ml.ingestion.beijing import acquire_beijing
from evos_ml.ingestion.figshare import acquire_mp_evdata
from evos_ml.ingestion.ieee import inspect_ieee_catalogue
from evos_ml.ingestion.india_stations import get_station_page
from evos_ml.ingestion.jiaxing import acquire_jiaxing
from evos_ml.ingestion.nasa_power import get_hourly_weather
from evos_ml.ingestion.open_charge_map import get_reference_data
from evos_ml.ingestion.pvgis import get_hourly_pv_estimate

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / ".cache" / "api"
REPORT = ROOT / "artifacts" / "reports" / "source_status.json"
SHANGHAI_CITY_CENTRE = {"latitude": 31.23, "longitude": 121.47}


def _record_attempt(
    results: list[dict[str, Any]], source: str, action: Callable[[], Any]
) -> None:
    try:
        detail = action()
        results.append({"source": source, "status": "available", "detail": detail})
    except Exception as error:
        results.append(
            {
                "source": source,
                "status": "unavailable_or_blocked",
                "error_type": type(error).__name__,
                "limitation": str(error),
            }
        )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def main() -> None:
    load_dotenv(ROOT / ".env")
    results: list[dict[str, Any]] = []

    def mp_evdata() -> dict[str, Any]:
        workbook, manifest = acquire_mp_evdata(RAW / "mp_evdata")
        inspection = inspect_workbook(workbook)
        _write_json(ROOT / "artifacts/reports/mp_evdata_inspection.json", inspection)
        return {
            "manifest": manifest,
            "station_sheets": len(inspection["stations"]),
            "inspection_report": "artifacts/reports/mp_evdata_inspection.json",
        }

    def beijing() -> list[dict[str, Any]]:
        return acquire_beijing(
            RAW / "beijing", months=("2025-01", "2025-07"), include_stations=True
        )

    def jiaxing() -> dict[str, Any]:
        _, manifest = acquire_jiaxing(RAW / "jiaxing")
        return manifest

    def india() -> dict[str, Any]:
        page = get_station_page(CACHE, page=1, limit=10)
        _write_json(RAW / "india_stations/sample_page.json", page)
        return {
            "snapshot": page["meta"]["source"]["snapshot_label"],
            "reported_total": page["meta"]["total"],
            "sample_records_saved": len(page["data"]),
            "attribution": page["meta"]["attribution"],
            "sample_path": "data/raw/india_stations/sample_page.json",
        }

    def open_charge_map() -> dict[str, Any]:
        reference = get_reference_data(CACHE)
        _write_json(RAW / "open_charge_map/reference_data.json", reference)
        return {"cached_reference_data": "data/raw/open_charge_map/reference_data.json"}

    def nasa() -> dict[str, Any]:
        result = get_hourly_weather(
            CACHE,
            **SHANGHAI_CITY_CENTRE,
            start=date(2024, 1, 1),
            end=date(2024, 1, 1),
        )
        _write_json(RAW / "nasa_power/shanghai-city-centre-2024-01-01.json", result)
        return {
            "purpose": "endpoint/schema verification only; not aligned station features",
            "parameter_names": sorted(result["parameters"]),
            "sample_path": "data/raw/nasa_power/shanghai-city-centre-2024-01-01.json",
        }

    def pvgis() -> dict[str, Any]:
        result = get_hourly_pv_estimate(
            CACHE,
            **SHANGHAI_CITY_CENTRE,
            start_year=2020,
            end_year=2020,
        )
        _write_json(RAW / "pvgis/shanghai-city-centre-2020.json", result)
        return {
            "purpose": "modelled PV scenario data; not measured output or aligned features",
            "hourly_rows": len(result["outputs"]["hourly"]),
            "power_unit": result["power_unit"],
            "sample_path": "data/raw/pvgis/shanghai-city-centre-2020.json",
        }

    _record_attempt(results, "MP-EVData", mp_evdata)
    _record_attempt(results, "Beijing Figshare", beijing)
    _record_attempt(results, "Jiaxing Figshare", jiaxing)
    _record_attempt(results, "IEEE catalogue", inspect_ieee_catalogue)
    _record_attempt(results, "India station directory", india)
    _record_attempt(results, "Open Charge Map", open_charge_map)
    _record_attempt(results, "NASA POWER", nasa)
    _record_attempt(results, "PVGIS", pvgis)

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "sources": results,
    }
    _write_json(REPORT, report)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
