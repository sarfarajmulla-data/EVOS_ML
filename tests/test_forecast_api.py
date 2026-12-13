"""API behaviour with a tiny synthetic model (mechanics only)."""

import asyncio

import joblib
import numpy as np
import pandas as pd
import pytest
from httpx import ASGITransport, AsyncClient

from evos_ml import registry
from evos_ml.api.main import app
from evos_ml.training import multi_horizon as mh

END = pd.Timestamp("2024-03-01T12:00:00")


def history(station_id="mpev:A1", offset="", **changes):
    stamps = pd.date_range(end=END, periods=672, freq="15min")
    body = {
        "station_id": station_id,
        "timestamps": [s.isoformat() + offset for s in stamps],
        "power_kw": [10.0 + (i % 96) for i in range(672)],
    }
    return {**body, **changes}


@pytest.fixture
def client(tmp_path, monkeypatch):
    series = pd.Series(
        10 + np.arange(900) % 96.0, pd.date_range("2024-01-01", periods=900, freq="15min")
    )
    model = mh.fit("linear_regression", mh.supervised_frame("s", series))
    stations = {
        "mpev:A1": {"forecast_status": "forecast_available", "max_plausible_kw": 500},
        "evos-in-1": {"forecast_status": "forecast_available"},
        "mpev:A2": {"forecast_status": "model_not_validated"},
    }
    joblib.dump(
        {
            "model": model,
            "model_name": "linear_regression",
            "model_version": "test",
            "target": "synthetic",
            "feature_names": list(mh.FEATURE_NAMES),
            "history_intervals": mh.HISTORY,
            "approval": {"operational": False},
            "stations": stations,
        },
        tmp_path / "model.joblib",
    )
    db = registry.connect(tmp_path / "stations.db")
    registry.sync(
        db,
        [
            {"ID": n, "AddressInfo": {"StateOrProvince": "Kerala", "CountryID": 106}}
            for n in (1, 2)
        ],
        {},
        {},
    )
    db.close()
    monkeypatch.setenv("EVOS_ML_FINAL_MODEL_PATH", str(tmp_path / "model.joblib"))
    monkeypatch.setenv("EVOS_ML_REGISTRY_PATH", str(tmp_path / "stations.db"))

    def call(method, url, **kwargs):
        async def run():
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://t") as http:
                return await http.request(method, url, **kwargs)

        return asyncio.run(run())

    return call


def test_station_forecast_returns_four_intervals(client):
    response = client("POST", "/v1/forecast/station", json=history())
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["station_id"] == "mpev:A1"
    assert [p["horizon_minutes"] for p in body["predictions"]] == [15, 30, 45, 60]
    assert body["predictions"][0]["interval_start"] == "2024-03-01T12:15:00"
    assert body["operationally_validated"] is False


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        (history("nope"), 404, "unknown_station"),
        (history("evos-in-2"), 422, "no_usage_data"),
        (history("mpev:A2"), 422, "model_not_validated"),
        (history(power_kw=[1.0] * 671), 422, "insufficient_history"),
        (history(power_kw=[1.0] * 671 + [-1.0]), 422, "invalid_value"),
        (history(power_kw=[1.0] * 671 + [9e6]), 422, "invalid_units"),
        (history(power_kw=[1.0] * 671 + [999.0]), 422, "implausible_value"),
        (history(offset="Z"), 422, "invalid_timestamp"),
        (history(timestamps=history()["timestamps"][::-1]), 422, "missing_intervals"),
    ],
)
def test_errors_are_explicit(client, body, status, code):
    response = client("POST", "/v1/forecast/station", json=body)
    assert response.status_code == status, response.text
    assert response.json()["detail"]["code"] == code


def test_india_offsets_are_converted_to_local_clock_time(client):
    local = client("POST", "/v1/forecast/station", json=history("evos-in-1"))
    utc = history("evos-in-1")
    utc["timestamps"] = [
        (pd.Timestamp(t) - pd.Timedelta("05:30:00")).isoformat() + "Z"
        for t in utc["timestamps"]
    ]
    converted = client("POST", "/v1/forecast/station", json=utc)
    assert converted.status_code == 200, converted.text
    assert [p["power_kw"] for p in converted.json()["predictions"]] == [
        p["power_kw"] for p in local.json()["predictions"]
    ]
    assert converted.json()["last_observed_at"] == "2024-03-01T12:00:00+05:30"


def test_future_observations_are_rejected(client):
    body = history()
    body["timestamps"] = [
        (pd.Timestamp(t) + pd.DateOffset(years=20)).isoformat()
        for t in body["timestamps"]
    ]
    response = client("POST", "/v1/forecast/station", json=body)
    assert response.json()["detail"]["code"] == "invalid_timestamp"


def test_non_finite_json_is_rejected(client):
    body = str(history(power_kw=[1.0] * 671 + ["NaN"])).replace("'", '"')
    response = client(
        "POST",
        "/v1/forecast/station",
        content=body,
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_value"


def test_batch_reports_each_station(client):
    response = client(
        "POST",
        "/v1/forecast/batch",
        json={"stations": [history(), history("mpev:A2")]},
    )
    assert [r["ok"] for r in response.json()["results"]] == [True, False]


def test_network_sums_only_eligible_stations(client):
    body = {"scope": "research", "stations": [history(), history("mpev:A2")]}
    result = client("POST", "/v1/forecast/network", json=body).json()
    single = client("POST", "/v1/forecast/station", json=history()).json()
    assert result["contributing_stations"] == 1
    assert result["registered_stations"] == 2
    assert result["coverage_percent"] == 50
    assert result["data_quality"]["operationally_validated"] is False
    assert result["predictions"][0]["total_power_kw"] == pytest.approx(
        single["predictions"][0]["power_kw"]
    )
    assert result["excluded"] == [
        {"station_id": "mpev:A2", "reason": "model_not_validated"}
    ]


def test_india_network_has_no_invented_total(client):
    body = {"scope": "india", "state": "kerala", "stations": [history()]}
    result = client("POST", "/v1/forecast/network", json=body).json()
    assert result["predictions"] == []
    assert result["contributing_stations"] == 0
    assert result["registered_stations"] == 2
    assert result["excluded"][0]["reason"] == "outside_scope"


def test_registry_coverage_and_model_endpoints(client):
    assert client("GET", "/v1/stations").json()["total"] == 2
    assert client("GET", "/v1/stations/evos-in-1").json()["scope"] == "india"
    assert client("GET", "/v1/stations/mpev:A1").json()["scope"] == "research"
    assert client("GET", "/v1/stations/zzz").status_code == 404
    coverage = client("GET", "/v1/coverage").json()
    assert coverage["india"]["coverage_percent"] == 0
    assert "model" not in client("GET", "/v1/model").json()
    assert client("GET", "/health").json()["forecaster"]["model_available"] is True
    assert client("GET", "/v1/evaluation").status_code == 503


def test_missing_and_broken_artifacts(client, monkeypatch, tmp_path):
    monkeypatch.setenv("EVOS_ML_FINAL_MODEL_PATH", str(tmp_path / "absent.joblib"))
    assert client("POST", "/v1/forecast/station", json=history()).status_code == 503
    (tmp_path / "bad.joblib").write_bytes(b"not a model")
    monkeypatch.setenv("EVOS_ML_FINAL_MODEL_PATH", str(tmp_path / "bad.joblib"))
    response = client("GET", "/v1/model")
    assert response.json()["detail"]["code"] == "invalid_artifact"
