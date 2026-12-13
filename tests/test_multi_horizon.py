"""Synthetic fixtures check mechanics only; they say nothing about accuracy."""

import joblib
import numpy as np
import pandas as pd
import pytest

from evos_ml.training import multi_horizon as mh


def make_series(length=1000, seed=0, start="2024-01-01"):
    index = pd.date_range(start, periods=length, freq="15min")
    rng = np.random.default_rng(seed)
    values = 50 + 30 * np.sin(2 * np.pi * np.arange(length) / 96) + rng.random(length)
    return pd.Series(values, index=index)


def test_lags_and_targets_point_at_the_documented_intervals():
    series = pd.Series(
        np.arange(1000.0) + 1, pd.date_range("2024-01-01", periods=1000, freq="15min")
    )
    row = mh.supervised_frame("s", series).iloc[0]
    t = mh.HISTORY - 1
    assert row.name == series.index[t]
    assert row["now_kw"] == series.iloc[t]
    assert [row[f"target_{h}"] for h in mh.HORIZONS] == list(series.iloc[t + 1 : t + 5])
    for h in mh.HORIZONS:
        assert row[f"previous_day_{h}"] == series.iloc[t + h - 96]
        assert row[f"previous_week_{h}"] == series.iloc[t + h - 672]


def test_features_never_use_the_future():
    series = make_series()
    cut = 900
    changed = series.copy()
    changed.iloc[cut + 1 :] *= 100
    columns = [*mh.FEATURE_NAMES, "previous_day_4", "previous_week_4"]
    before = mh.feature_frame(series).loc[: series.index[cut], columns]
    after = mh.feature_frame(changed).loc[: series.index[cut], columns]
    pd.testing.assert_frame_equal(before, after)


def test_a_gap_removes_every_row_that_would_bridge_it():
    series = make_series(2000)
    series.iloc[1000] = np.nan
    rows = mh.supervised_frame("s", series)
    bridged = rows.index[
        (rows.index >= series.index[996]) & (rows.index < series.index[1000 + 672])
    ]
    assert len(bridged) == 0
    assert series.index[995] in rows.index
    assert series.index[1000 + 672] in rows.index


def test_period_rows_keep_all_targets_before_the_cutoff():
    rows = mh.supervised_frame("s", make_series(1200))
    cutoff = "2024-01-10"
    train = mh.period_rows(rows, None, cutoff)
    held_out = mh.period_rows(rows, cutoff, "2024-01-12")
    assert train.index.max() + 4 * mh.INTERVAL < pd.Timestamp(cutoff)
    assert held_out.index.min() >= pd.Timestamp(cutoff)


@pytest.mark.parametrize("kind", ["linear_regression", "random_forest"])
def test_four_outputs_are_bounded_reproducible_and_survive_saving(kind, tmp_path):
    rows = mh.supervised_frame("s", make_series())
    config = {"min_samples_leaf": 10, "n_estimators": 10}
    forest = config if kind == "random_forest" else None
    model, again = mh.fit(kind, rows, forest), mh.fit(kind, rows, forest)
    predicted = mh.predict(kind, model, rows)
    assert predicted.shape == (len(rows), 4)
    assert np.isfinite(predicted).all() and (predicted >= 0).all()
    np.testing.assert_allclose(predicted, mh.predict(kind, again, rows))
    joblib.dump(model, tmp_path / "model.joblib")
    loaded = joblib.load(tmp_path / "model.joblib")
    np.testing.assert_allclose(predicted, mh.predict(kind, loaded, rows))


def test_metrics_and_network_totals():
    assert mh.metrics(np.zeros(3), np.ones(3))["wape_percent"] is None
    frames = [mh.supervised_frame(n, make_series(seed=i)) for i, n in enumerate("ab")]
    rows = pd.concat(frames)
    perfect = rows[list(mh.TARGETS)].to_numpy()
    assert mh.evaluate(rows, perfect)["mae_ratio_vs_persistence"] == 0
    persistence = mh.predict("persistence", None, rows)
    assert mh.evaluate(rows, persistence)["mae_ratio_vs_persistence"] == 1
    totals = mh.network_totals(rows, perfect)
    assert totals["stations"] == 2 and totals["timestamps"] == len(frames[0])
    assert totals["per_horizon"]["15_min"]["mae_kw"] == pytest.approx(0)
