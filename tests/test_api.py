import asyncio

import httpx
import joblib
import pytest

from evos_ml.api import main


class FixedModel:
    def predict(self, features):
        assert features.iloc[0]["lag_1"] == 671
        if "station_A1" in features:
            assert features.iloc[0]["station_A1"] == 1
            assert features.iloc[0]["station_A2"] == 0
        return [123.4]


def test_predict_uses_loaded_model_bundle(monkeypatch):
    bundle = {
        "station_id": "A1",
        "selected_model": "random_forest",
        "model_version": "0.1.0",
        "model": FixedModel(),
        "training_data": {"dataset": "MP-EVData", "doi": "10.6084/m9.figshare.29882366"},
        "target": "next 15-minute station-level power",
        "unit": "kW (source column: power)",
        "forecast_horizon_minutes": 15,
        "feature_columns": [
            "lag_1",
            "lag_4",
            "lag_96",
            "lag_672",
            "rolling_mean_4",
            "rolling_mean_96",
            "daily_sin",
            "daily_cos",
            "weekly_sin",
            "weekly_cos",
            "station_A1",
            "station_A2",
        ],
        "test_metrics": {},
    }
    monkeypatch.setattr(main, "load_model_bundle", lambda: bundle)
    async def request():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(
                "/v1/predict",
                json={
                    "station_id": "A1",
                    "last_observed_at": "2024-01-07T23:45:00",
                    "recent_load_kw": list(map(float, range(672))),
                },
            )

    response = asyncio.run(request())
    assert response.status_code == 200
    assert response.json()["forecast_for"] == "2024-01-08T00:00:00"
    assert response.json()["predicted_load_kw"] == 123.4
    assert response.json()["unit"] == "kW"
    assert response.json()["model_version"] == "0.1.0"
    assert response.json()["dataset"] == "MP-EVData"


def test_api_rejects_incomplete_history():
    async def request():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(
                "/v1/predict",
                json={
                    "station_id": "A1",
                    "last_observed_at": "2024-01-07T23:45:00",
                    "recent_load_kw": [0.0],
                },
            )

    response = asyncio.run(request())
    assert response.status_code == 422


def test_missing_model_returns_unavailable(monkeypatch):
    def missing_model():
        raise FileNotFoundError

    monkeypatch.setattr(main, "load_model_bundle", missing_model)

    async def request():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/metadata")

    response = asyncio.run(request())
    assert response.status_code == 503
    assert response.json()["detail"] == "Forecast model is not available"


def test_health_reports_missing_model_without_fake_forecast(monkeypatch):
    def missing_model():
        raise FileNotFoundError

    monkeypatch.setattr(main, "load_model_bundle", missing_model)

    async def request():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.get("/health")

    response = asyncio.run(request())
    assert response.status_code == 200
    assert response.json()["model_available"] is False


def test_batch_prediction_returns_each_forecast(monkeypatch):
    bundle = {
        "station_id": "A1",
        "selected_model": "random_forest",
        "model_version": "0.1.0",
        "model": FixedModel(),
        "training_data": {"dataset": "MP-EVData", "doi": "10.6084/m9.figshare.29882366.v3"},
        "target": "next 15-minute station-level power",
        "unit": "kW (source column: power)",
        "forecast_horizon_minutes": 15,
        "test_metrics": {},
    }
    monkeypatch.setattr(main, "load_model_bundle", lambda: bundle)

    async def request():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(
                "/predict/batch",
                json={
                    "predictions": [
                        {
                            "station_id": "A1",
                            "last_observed_at": f"2024-01-08T00:{minute:02d}:00",
                            "recent_load_kw": list(map(float, range(672))),
                        }
                        for minute in (0, 15)
                    ]
                },
            )

    response = asyncio.run(request())
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2
    assert [item["predicted_load_kw"] for item in response.json()["predictions"]] == [
        123.4,
        123.4,
    ]


def test_model_loader_rejects_an_incompatible_jiaxing_artifact(tmp_path, monkeypatch):
    artifact = tmp_path / "jiaxing.joblib"
    joblib.dump(
        {
            "experiment_id": "jiaxing_post_77_energy",
            "station_id": "Jiaxing:ChargingPost:77",
        },
        artifact,
    )
    monkeypatch.setattr(main, "MODEL_PATH", artifact)
    main.load_model_bundle.cache_clear()
    with pytest.raises(RuntimeError, match="incompatible"):
        main.load_model_bundle()
    main.load_model_bundle.cache_clear()
