from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from evos_ml.training.forecasting import train_experiment


def test_training_serializes_model_and_uses_chronological_test(tmp_path):
    index = pd.date_range("2024-01-01", periods=1_200, freq="15min")
    values = np.maximum(0, 50 + 10 * np.sin(np.arange(len(index)) * 2 * np.pi / 96))
    series = pd.Series(values, index=index)
    model_path = tmp_path / "model.joblib"
    report_path = tmp_path / "report.json"
    manifest = {
        "doi": "test-doi",
        "article_version": 1,
        "license": {"name": None},
        "acquired_at_utc": "2024-01-01T00:00:00+00:00",
        "verified_md5": "test-checksum",
    }

    report = train_experiment(
        series,
        model_path,
        report_path,
        manifest,
        {"station_id": "A1"},
    )

    assert model_path.is_file()
    assert report_path.is_file()
    bundle = joblib.load(model_path)
    assert bundle["selected_model"] in {
        "naive_persistence",
        "previous_day_seasonal",
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
    }
    assert report["split_periods"]["train_end"] < report["split_periods"]["test_start"]
    assert report["sample_counts"]["test"] > 0
    folds = report["model_selection"]["folds"]
    assert report["model_selection"]["fold_count"] == 3
    assert all(fold["training_end"] < fold["validation_start"] for fold in folds)
    assert all(
        previous["validation_end"] < current["validation_start"]
        for previous, current in zip(folds, folds[1:])
    )
    assert report["selected_model"] == min(
        report["model_selection"]["mean_mae_by_model"],
        key=report["model_selection"]["mean_mae_by_model"].get,
    )
    assert set(report["plots"]) == {
        "actual_vs_predicted",
        "model_comparison",
        "error_distribution",
    }
    assert all((tmp_path / Path(path).name).is_file() for path in report["plots"].values())


def test_training_uses_target_specific_metric_names_and_dataset(tmp_path):
    index = pd.date_range("2024-01-01", periods=1_200, freq="15min")
    values = np.maximum(0, 3 + np.sin(np.arange(len(index)) * 2 * np.pi / 96))
    report = train_experiment(
        pd.Series(values, index=index),
        tmp_path / "jiaxing.joblib",
        tmp_path / "jiaxing.json",
        {
            "doi": "jiaxing-doi",
            "article_version": 3,
            "license": None,
            "acquired_at_utc": "2024-01-01T00:00:00+00:00",
            "verified_md5": "jiaxing-checksum",
            "file_name": "Dataset.zip",
        },
        {"charging_post_id": "77"},
        station_id="Jiaxing:ChargingPost:77",
        experiment_id="jiaxing_post_77_energy",
        target="session-start energy",
        unit="kWh associated with session starts per 15-minute bin",
        metric_unit_key="kwh_per_15min_bin",
        dataset_name="Jiaxing EV charging transactions",
    )
    assert report["training_data"]["dataset"] == "Jiaxing EV charging transactions"
    assert report["training_data"]["source_file"]["name"] == "Dataset.zip"
    assert "mae_kwh_per_15min_bin" in report["test_metrics"]["naive_persistence"]
    assert "mae_kw" not in report["test_metrics"]["naive_persistence"]


def test_related_station_training_requires_identical_timestamps(tmp_path):
    index = pd.date_range("2024-01-01", periods=1_200, freq="15min")
    values = np.maximum(0, 50 + 10 * np.sin(np.arange(len(index)) * 2 * np.pi / 96))
    series = pd.Series(values, index=index)
    manifest = {
        "doi": "test-doi",
        "article_version": 1,
        "license": None,
        "acquired_at_utc": "2024-01-01T00:00:00+00:00",
        "verified_md5": "test-checksum",
    }
    with pytest.raises(ValueError, match="same timestamp index"):
        train_experiment(
            series,
            tmp_path / "model.joblib",
            tmp_path / "report.json",
            manifest,
            {"station_id": "A1"},
            related_series={
                "A2": pd.Series(values, index=index + pd.Timedelta(minutes=15))
            },
        )


def test_forward_holdout_is_separate_from_validation_and_fit(tmp_path):
    index = pd.date_range("2024-01-01", periods=1_200, freq="15min")
    values = np.maximum(0, 50 + 10 * np.sin(np.arange(len(index)) * 2 * np.pi / 96))
    series = pd.Series(values, index=index)
    holdout_index = pd.date_range(index[-1] + pd.Timedelta(minutes=15), periods=96, freq="15min")
    holdout = pd.Series(
        np.maximum(
            0,
            50 + 10 * np.sin(np.arange(len(index), len(index) + 96) * 2 * np.pi / 96),
        ),
        index=holdout_index,
    )
    report = train_experiment(
        series,
        tmp_path / "model.joblib",
        tmp_path / "report.json",
        {
            "doi": "test-doi",
            "article_version": 1,
            "license": None,
            "acquired_at_utc": "2024-01-01T00:00:00+00:00",
            "verified_md5": "test-checksum",
        },
        {"station_id": "A1"},
        related_series={"A2": series * 1.1},
        forward_holdout_series=holdout,
        forward_holdout_related_series={"A2": holdout * 1.1},
    )
    assert report["sample_counts"]["forward_holdout"] == 96
    assert report["forward_holdout"]["observations"] == 96
    assert report["split_periods"]["test_start"] == holdout_index[0].isoformat()
    assert report["split_periods"]["test_end"] == holdout_index[-1].isoformat()
    assert report["selected_model"] in report["test_metrics"]
    assert "A2" in report["forward_holdout"]["related_station_metrics"]
    assert "related_station_validation_control" in report
