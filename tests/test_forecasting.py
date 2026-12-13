import numpy as np
import pandas as pd
import pytest

from evos_ml.training.forecasting import (
    FEATURE_COLUMNS,
    bound_load_predictions,
    build_api_features,
    build_supervised_frame,
    chronological_split,
)


def test_supervised_features_use_only_observations_before_forecast():
    index = pd.date_range("2024-01-01", periods=800, freq="15min")
    values = pd.Series(np.arange(800, dtype=float), index=index)
    frame = build_supervised_frame(values)

    first = frame.iloc[0]
    assert frame.index[0] == index[671] + pd.Timedelta(minutes=15)
    assert first["lag_1"] == 671
    assert first["lag_4"] == 668
    assert first["lag_96"] == 576
    assert first["lag_672"] == 0
    assert first["target"] == 672


def test_api_features_match_training_feature_order():
    history = list(map(float, range(672)))
    target_time = pd.Timestamp("2024-01-08 00:00")
    features = build_api_features(history, target_time)
    assert features.columns.tolist() == FEATURE_COLUMNS
    assert features.iloc[0]["lag_1"] == 671
    assert features.iloc[0]["lag_4"] == 668
    assert features.iloc[0]["lag_96"] == 576
    assert features.iloc[0]["lag_672"] == 0


def test_chronological_split_is_ordered_and_disjoint():
    index = pd.date_range("2024-01-01", periods=100, freq="15min")
    frame = pd.DataFrame({"target": range(100)}, index=index)
    train, validation, test = chronological_split(frame)
    assert (len(train), len(validation), len(test)) == (70, 15, 15)
    assert train.index.max() < validation.index.min() < test.index.min()


def test_chronological_split_rejects_nonchronological_data():
    frame = pd.DataFrame({"target": [1, 2]}, index=pd.to_datetime(["2024-01-02", "2024-01-01"]))
    with pytest.raises(ValueError, match="time-ordered"):
        chronological_split(frame)


def test_supervised_features_reject_irregular_intervals():
    index = pd.date_range("2024-01-01", periods=800, freq="15min").delete(400)
    values = pd.Series(np.arange(len(index), dtype=float), index=index)
    with pytest.raises(ValueError, match="regular 15-minute"):
        build_supervised_frame(values)


def test_model_predictions_use_the_api_output_bounds():
    assert bound_load_predictions(np.array([-1.0, 100.0, 5001.0])).tolist() == [
        0.0,
        100.0,
        5000.0,
    ]
