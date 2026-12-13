import joblib
import numpy as np
import pandas as pd

from evos_ml.training.daily_sessions import (
    build_daily_supervised_frame,
    train_daily_session_experiment,
)


def test_daily_features_do_not_bridge_missing_source_dates():
    first = pd.date_range("2024-01-01", periods=40, freq="D")
    second = pd.date_range("2024-02-20", periods=35, freq="D")
    dates = first.append(second)
    series = pd.Series(np.arange(len(dates), dtype=float), index=dates)

    frame = build_daily_supervised_frame(series)

    assert len(frame) == 19
    assert frame.index[0] == pd.Timestamp("2024-01-29")
    assert frame.index[11] == pd.Timestamp("2024-02-09")
    assert frame.index[12] == pd.Timestamp("2024-03-19")
    assert frame.index[-1] == pd.Timestamp("2024-03-25")


def test_daily_experiment_serializes_a_chronologically_selected_model(tmp_path):
    dates = pd.date_range("2023-01-01", periods=300, freq="D")
    values = pd.Series(
        [
            100 + 10 * np.sin(2 * np.pi * date.day_of_week / 7) + index * 0.1
            for index, date in enumerate(dates)
        ],
        index=dates,
    )
    model_path = tmp_path / "daily.joblib"
    report_path = tmp_path / "daily.json"

    report = train_daily_session_experiment(
        values,
        experiment_id="test_daily",
        source={"name": "fixture"},
        target_definition="reported session energy by start date",
        unit="kWh/day",
        validation_windows=[("2023-08-01", "2023-08-31")],
        test_start="2023-09-01",
        test_end="2023-09-30",
        model_path=model_path,
        report_path=report_path,
    )

    bundle = joblib.load(model_path)
    assert report["selected_model"] in {
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
        "persistence",
        "previous_week",
        "four_week_same_weekday_mean",
    }
    assert report["final_test_window"]["was_used_for_model_selection"] is False
    assert (
        report["deployed_model_training_window"][
            "final_test_used_only_after_evaluation"
        ]
        is True
    )
    assert report["deployed_model_training_window"]["end"] == "2023-10-27"
    assert bundle["experiment_id"] == "test_daily"
    assert bundle["selected_model"] == report["selected_model"]
    assert len(report["test_predictions"]) == 30
    assert report_path.is_file()
