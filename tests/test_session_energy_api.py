import asyncio
from datetime import date, timedelta

import httpx

from evos_ml.api import main, session_energy


class FixedSessionEnergyModel:
    def predict(self, features):
        assert features.iloc[0]["lag_1"] == 27.0
        assert features.iloc[0]["lag_7"] == 21.0
        return [123.4]


class NonFiniteSessionEnergyModel:
    def predict(self, features):
        return [float("nan")]


def _request_body():
    return {
        "last_observed_date": "2024-01-28",
        "recent_observations": [
            {
                "date": (date(2024, 1, 1) + timedelta(days=offset)).isoformat(),
                "session_start_energy_kwh": float(offset),
            }
            for offset in range(28)
        ],
    }


def test_gridcharge_daily_energy_endpoint_uses_its_separate_model(monkeypatch):
    bundle = {
        "experiment_id": "gridcharge_daily_session_energy",
        "source": {"name": "GridCharge"},
        "target_definition": "reported session energy by start date",
        "unit": "kWh/day",
        "selected_model": "random_forest",
        "model": FixedSessionEnergyModel(),
        "model_version": "0.1.0",
        "trained_at_utc": "2026-01-01T00:00:00+00:00",
        "forecast_horizon_days": 1,
        "feature_columns": session_energy.FEATURE_COLUMNS,
        "test_metrics": {},
    }
    monkeypatch.setattr(
        session_energy, "load_model_bundle", lambda dataset: bundle
    )

    async def request():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.post(
                "/v1/session-energy/gridcharge/predict", json=_request_body()
            )

    response = asyncio.run(request())

    assert response.status_code == 200
    assert response.json()["source_dataset"] == "GridCharge"
    assert response.json()["forecast_for"] == "2024-01-29"
    assert response.json()["predicted_session_start_energy_kwh"] == 123.4
    assert response.json()["unit"] == "kWh/day"


def test_session_energy_endpoint_requires_complete_history():
    async def request():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            body = _request_body()
            body["recent_observations"] = body["recent_observations"][:-1]
            return await client.post(
                "/v1/session-energy/ieee/predict", json=body
            )

    response = asyncio.run(request())
    assert response.status_code == 422


def test_session_energy_endpoint_rejects_gapped_or_misordered_history():
    async def request():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            body = _request_body()
            body["recent_observations"][12]["date"] = "2024-01-15"
            return await client.post(
                "/v1/session-energy/ieee/predict", json=body
            )

    response = asyncio.run(request())
    assert response.status_code == 422


def test_session_energy_endpoint_rejects_non_finite_energy():
    async def request():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            body = _request_body()
            body["recent_observations"][0]["session_start_energy_kwh"] = -1.0
            return await client.post(
                "/v1/session-energy/ieee/predict", json=body
            )

    response = asyncio.run(request())
    assert response.status_code == 422


def test_session_energy_endpoint_reports_missing_model(monkeypatch):
    def missing_model(dataset):
        raise FileNotFoundError(f"{dataset} model is missing")

    monkeypatch.setattr(session_energy, "load_model_bundle", missing_model)

    async def request():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.post(
                "/v1/session-energy/ieee/predict", json=_request_body()
            )

    response = asyncio.run(request())
    assert response.status_code == 503
    assert response.json()["detail"] == "Session-energy model is not available"


def test_non_finite_model_output_is_not_returned_as_a_forecast(monkeypatch):
    bundle = {
        "experiment_id": "gridcharge_daily_session_energy",
        "source": {"name": "GridCharge"},
        "target_definition": "reported session energy by start date",
        "unit": "kWh/day",
        "selected_model": "random_forest",
        "model": NonFiniteSessionEnergyModel(),
        "model_version": "0.1.0",
        "trained_at_utc": "2026-01-01T00:00:00+00:00",
        "forecast_horizon_days": 1,
        "feature_columns": session_energy.FEATURE_COLUMNS,
        "test_metrics": {},
    }
    monkeypatch.setattr(
        session_energy, "load_model_bundle", lambda dataset: bundle
    )

    async def request():
        transport = httpx.ASGITransport(
            app=main.app, raise_app_exceptions=False
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            return await client.post(
                "/v1/session-energy/gridcharge/predict", json=_request_body()
            )

    response = asyncio.run(request())
    assert response.status_code == 500
