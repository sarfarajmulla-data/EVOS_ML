
import httpx
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from evos_ml.ingestion import http, open_charge_map
from evos_ml.ingestion.beijing import profile_beijing_parquet
from evos_ml.ingestion.india_stations import get_station_page


def test_json_cache_round_trips(tmp_path):
    cache = http.JsonCache(tmp_path)
    cache.put("source query", {"data": [1, 2]})
    assert cache.get("source query") == {"data": [1, 2]}


def test_india_adapter_validates_and_caches_response(monkeypatch, tmp_path):
    response = {
        "success": True,
        "data": [{"id": "station-1"}],
        "meta": {
            "source": {"snapshot_label": "till 26th October 2025"},
            "total": 1,
        },
    }
    calls = []

    def fake_get_json(url, *, params=None, **kwargs):
        calls.append((url, params))
        return response

    monkeypatch.setattr("evos_ml.ingestion.india_stations.get_json", fake_get_json)
    assert get_station_page(tmp_path, limit=1) == response
    assert get_station_page(tmp_path, limit=1) == response
    assert len(calls) == 1
    assert "limit" in calls[0][1]


def test_india_adapter_rejects_bad_page_size(tmp_path):
    with pytest.raises(ValueError, match="limit"):
        get_station_page(tmp_path, limit=101)


def test_open_charge_map_requires_environment_key_without_echoing_value(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("OPEN_CHARGE_MAP_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPEN_CHARGE_MAP_API_KEY") as error:
        open_charge_map.get_reference_data(tmp_path)
    assert "your_key_here" not in str(error.value)


def test_open_charge_map_uses_header_and_caches_public_response(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("OPEN_CHARGE_MAP_API_KEY", "dummy-test-key")
    calls = []

    def fake_get_json(url, *, params=None, headers=None, **kwargs):
        calls.append((url, params, headers))
        return [{"ID": 23, "AddressInfo": {}}]

    monkeypatch.setattr("evos_ml.ingestion.open_charge_map.get_json", fake_get_json)
    monkeypatch.setattr("evos_ml.ingestion.open_charge_map.time.sleep", lambda _: None)
    first = open_charge_map.get_pois(
        tmp_path, country_code="CN", latitude=31.23, longitude=121.47
    )
    second = open_charge_map.get_pois(
        tmp_path, country_code="CN", latitude=31.23, longitude=121.47
    )
    assert first == second
    assert len(calls) == 1
    assert calls[0][2]["x-api-key"] == "dummy-test-key"
    assert "dummy-test-key" not in str(list(tmp_path.iterdir()))


def test_http_retries_temporary_failures_then_returns_json(monkeypatch):
    attempts = 0

    def fake_get(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            request = httpx.Request("GET", "https://example.test")
            response = httpx.Response(503, request=request)
            raise httpx.HTTPStatusError("temporary", request=request, response=response)
        return httpx.Response(
            200,
            json={"ok": True},
            request=httpx.Request("GET", "https://example.test"),
        )

    monkeypatch.setattr(http.httpx, "get", fake_get)
    monkeypatch.setattr(http.time, "sleep", lambda _: None)
    assert http.get_json("https://example.test") == {"ok": True}
    assert attempts == 3


def test_http_errors_do_not_include_query_string(monkeypatch):
    def fake_get(*args, **kwargs):
        request = httpx.Request("GET", "https://example.test?secret=value")
        response = httpx.Response(403, request=request)
        raise httpx.HTTPStatusError("forbidden", request=request, response=response)

    monkeypatch.setattr(http.httpx, "get", fake_get)
    with pytest.raises(RuntimeError, match="HTTP 403") as error:
        http.get_json("https://example.test", params={"secret": "value"})
    assert "secret" not in str(error.value)


def test_beijing_profile_retains_context_for_max_energy_record(tmp_path):
    source = tmp_path / "orders.parquet"
    frame = pd.DataFrame(
        {
            "station_id": ["ST_1"],
            "pile_id": ["PL_1"],
            "duration_min": [0.1166666667],
            "charge_start_time": [pd.Timestamp("2025-01-11 20:41:03")],
            "charge_end_time": [pd.Timestamp("2025-01-11 20:41:10")],
            "total_elec_kwh": [328047.62],
            "rated_gun_power_kw": [240.0],
        }
    )
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), source)

    profile = profile_beijing_parquet(source)
    assert profile["max_energy_record"] == {
        "station_id": "ST_1",
        "pile_id": "PL_1",
        "charge_start_time": "2025-01-11T20:41:03",
        "charge_end_time": "2025-01-11T20:41:10",
        "duration_min": 0.1166666667,
        "total_elec_kwh": 328047.62,
        "rated_gun_power_kw": 240.0,
    }
