import json

import numpy as np
import pandas as pd
import pytest

from evos_ml import registry
from evos_ml.data_processing import intervals
from evos_ml.ingestion import open_charge_map

REFERENCE = {
    "DataProviders": [{"ID": 1, "Title": "OCM Contributors", "License": "CC BY 4.0"}],
    "Operators": [{"ID": 7, "Title": "Operator"}],
    "ConnectionTypes": [{"ID": 33, "Title": "CCS"}],
}


def poi(ocm_id=1, state="karnataka ", town="Bangalore", country=106):
    return {
        "ID": ocm_id,
        "DataProviderID": 1,
        "OperatorID": 7,
        "AddressInfo": {
            "Title": "Station",
            "StateOrProvince": state,
            "Town": town,
            "CountryID": country,
            "Latitude": 12.9,
            "Longitude": 77.6,
        },
        "Connections": [{"ConnectionTypeID": 33, "PowerKW": 50, "Quantity": 2}],
    }


def test_sync_normalises_deduplicates_and_keeps_missing_stations():
    db = registry.connect(":memory:")
    report = registry.sync(
        db, [poi(1), poi(1), poi(2, state="Narnia"), poi(3, country=1)], REFERENCE, {}
    )
    assert report["unique_station_ids"] == 2
    assert report["duplicate_ids"] == 1
    assert report["failed_records"] == 1
    assert report["shared_coordinate_groups"] == 1
    assert report["completeness_established"] is False
    station = registry.get_station(db, "evos-in-1")
    assert (station["state"], station["city"]) == ("Karnataka", "Bengaluru")
    assert station["max_rated_power_kw"] == 50
    assert station["licence"] == "CC BY 4.0"
    assert station["connectors"][0]["type"] == "CCS"
    assert registry.get_station(db, "evos-in-2")["state"] is None

    registry.sync(db, [poi(1)], REFERENCE, {})
    assert registry.get_station(db, "evos-in-2")["sync_status"] == (
        "missing_from_last_sync"
    )
    with pytest.raises(ValueError):
        registry.sync(db, [], REFERENCE, {})


def test_eligibility_and_mapping_rules():
    db = registry.connect(":memory:")
    registry.sync(db, [poi(1), poi(2)], REFERENCE, {})
    assert registry.status_counts(db) == {"no_usage_data": 2}
    with pytest.raises(ValueError, match="evidence"):
        registry.add_mapping(db, "x", "a", "evos-in-1", status="verified")
    with pytest.raises(ValueError, match="Unknown station"):
        registry.add_mapping(db, "x", "a", "evos-in-9")
    registry.add_mapping(db, "x", "a", "evos-in-1")
    assert registry.get_station(db, "evos-in-1")["forecast_status"] == (
        "mapping_unverified"
    )
    assert registry.list_stations(db, state="KARNATAKA", city="bangalore", limit=1)


def test_export_reader(tmp_path):
    folder = tmp_path / "data" / "IN"
    folder.mkdir(parents=True)
    (folder / "OCM-1.json").write_text(json.dumps(poi()), encoding="utf-8")
    (tmp_path / "data" / "referencedata.json").write_text(json.dumps(REFERENCE))
    pois, reference, run = open_charge_map.read_export(tmp_path)
    assert len(pois) == 1 and reference == REFERENCE and run["method"] == "ocm-export"


def test_api_paging_walks_ids(monkeypatch, tmp_path):
    seen = []

    def fake(cache_dir, endpoint, params):
        seen.append(params["greaterthanid"])
        return [{"ID": i} for i in (1, 2, 3, 4, 5) if i > params["greaterthanid"]][:2]

    monkeypatch.setattr(open_charge_map, "_cached_request", fake)
    pois, run = open_charge_map.get_india_pois(tmp_path, page_size=2)
    assert [p["ID"] for p in pois] == [1, 2, 3, 4, 5]
    assert seen == [0, 2, 4] and run["truncation_warning"] is None
    _, run = open_charge_map.get_india_pois(tmp_path, page_size=2, max_pages=1)
    assert run["truncation_warning"]


def test_interval_csv_units_gaps_and_errors(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text(
        "station_id,timestamp,interval_energy_kwh\n"
        "a,2024-01-01T00:00:00+05:30,0\n"
        "a,2024-01-01T00:30:00+05:30,5\n"
    )
    series = intervals.load_interval_csv(path, "interval_energy_kwh")["a"]
    assert series.iloc[0] == 0 and np.isnan(series.iloc[1]) and series.iloc[2] == 20
    report = intervals.quality_report(series)
    assert report["missing_intervals"] == 1
    assert report["observed_zero_intervals"] == 1
    for bad in (
        pd.Series([1.0, 1.0], pd.to_datetime(["2024-01-01", "2024-01-01"])),
        pd.Series([-1.0], pd.to_datetime(["2024-01-01"])),
        pd.Series([1.0], pd.to_datetime(["2024-01-01 00:07"])),
    ):
        with pytest.raises(ValueError):
            intervals.regular_series(bad)


def test_timestamps_are_converted_only_when_the_zone_is_known():
    known = intervals.normalise_timestamp("2024-01-01T05:30:00", "Asia/Kolkata")
    assert known["utc"] == "2024-01-01T00:00:00+00:00"
    assert intervals.normalise_timestamp("2024-01-01T05:30:00", None)["utc"] is None
