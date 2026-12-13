"""Chronological forecasting for daily, session-start energy targets."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURE_COLUMNS = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_21",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "weekday_4week_mean",
    "weekday_sin",
    "weekday_cos",
    "annual_sin",
    "annual_cos",
    "is_weekend",
]
RANDOM_STATE = 42
MIN_HISTORY_DAYS = 28


def build_daily_api_features(
    recent_daily_values: list[float], target_date: pd.Timestamp
) -> pd.DataFrame:
    """Build one-step features from exactly 28 consecutive prior daily values."""
    if len(recent_daily_values) != MIN_HISTORY_DAYS:
        raise ValueError("Exactly 28 consecutive daily observations are required")
    values = np.asarray(recent_daily_values, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Daily observations must be finite and non-negative")
    target_date = pd.Timestamp(target_date)
    if target_date.tzinfo is not None or target_date != target_date.normalize():
        raise ValueError("The target date must be a timezone-naive calendar date")
    return pd.DataFrame(
        [_feature_row(values, target_date)],
        columns=FEATURE_COLUMNS,
        index=pd.DatetimeIndex([target_date], name="target_date"),
    )


def build_daily_supervised_frame(series: pd.Series) -> pd.DataFrame:
    """Create one-day-ahead rows without filling missing source calendar dates."""
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("The daily target must use a DatetimeIndex")
    if series.index.tz is not None:
        raise ValueError("The daily source dates must be timezone-naive")
    if series.index.has_duplicates or series.index.hasnans:
        raise ValueError("The daily target contains duplicate or invalid dates")
    if not (series.index == series.index.normalize()).all():
        raise ValueError("The target index must contain calendar dates")
    series = series.astype(float).sort_index()
    values = series.to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Daily targets must be finite and non-negative")

    frames: list[pd.DataFrame] = []
    boundaries = np.flatnonzero(
        (series.index[1:] - series.index[:-1]) != pd.Timedelta(days=1)
    ) + 1
    segment_starts = np.r_[0, boundaries]
    segment_ends = np.r_[boundaries, len(series)]
    for start, end in zip(segment_starts, segment_ends, strict=True):
        segment = series.iloc[start:end]
        if len(segment) <= MIN_HISTORY_DAYS:
            continue
        segment_values = segment.to_numpy()
        targets = segment.index[MIN_HISTORY_DAYS:]
        rows = [
            _feature_row(segment_values[position - MIN_HISTORY_DAYS : position], date)
            for position, date in enumerate(
                targets, start=MIN_HISTORY_DAYS
            )
        ]
        frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS, index=targets)
        frame["target"] = segment_values[MIN_HISTORY_DAYS:]
        frames.append(frame)

    if not frames:
        raise ValueError("No continuous segment contains more than 28 days")
    result = pd.concat(frames).sort_index()
    result.index.name = "target_date"
    return result


def _feature_row(history: np.ndarray, target_date: pd.Timestamp) -> list[float]:
    if len(history) != MIN_HISTORY_DAYS:
        raise ValueError("Feature construction requires exactly 28 history values")
    weekday = target_date.day_of_week
    annual_phase = 2 * np.pi * (target_date.day_of_year - 1) / 365.25
    return [
        float(history[-1]),
        float(history[-7]),
        float(history[-14]),
        float(history[-21]),
        float(history[-28]),
        float(history[-7:].mean()),
        float(history.mean()),
        float(history[::7].mean()),
        float(np.sin(2 * np.pi * weekday / 7)),
        float(np.cos(2 * np.pi * weekday / 7)),
        float(np.sin(annual_phase)),
        float(np.cos(annual_phase)),
        float(weekday >= 5),
    ]


def _new_regressor(name: str):
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=300,
            min_samples_leaf=5,
            max_features=0.8,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown daily regressor: {name}")


def _baseline_predictions(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "persistence": frame["lag_1"].to_numpy(dtype=float),
        "previous_week": frame["lag_7"].to_numpy(dtype=float),
        "four_week_same_weekday_mean": frame["weekday_4week_mean"].to_numpy(
            dtype=float
        ),
    }


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    total = float(np.abs(actual).sum())
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "wape_percent": (
            float(np.abs(actual - predicted).sum() / total * 100) if total else None
        ),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 else None,
    }


def _reliability_diagnostics(
    index: pd.DatetimeIndex,
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> dict[str, Any]:
    by_weekpart: dict[str, Any] = {}
    weekend = index.day_of_week >= 5
    for label, mask in (("weekday", ~weekend), ("weekend", weekend)):
        if mask.any():
            by_weekpart[label] = {
                "rows": int(mask.sum()),
                "models": {
                    name: _metrics(actual[mask], predicted[mask])
                    for name, predicted in predictions.items()
                },
            }

    demand_quartiles: dict[str, Any] = {}
    quartile_labels = ["low", "lower_middle", "upper_middle", "high"]
    quartiles = pd.qcut(
        pd.Series(actual).rank(method="first"),
        q=4,
        labels=quartile_labels,
    )
    for label in quartile_labels:
        mask = quartiles.to_numpy() == label
        if mask.any():
            demand_quartiles[label] = {
                "rows": int(mask.sum()),
                "actual_min": float(actual[mask].min()),
                "actual_max": float(actual[mask].max()),
                "models": {
                    name: _metrics(actual[mask], predicted[mask])
                    for name, predicted in predictions.items()
                },
            }

    error_distribution: dict[str, Any] = {}
    for name, predicted in predictions.items():
        errors = predicted - actual
        absolute_errors = np.abs(errors)
        error_distribution[name] = {
            "mean_error": float(errors.mean()),
            "median_error": float(np.median(errors)),
            "median_absolute_error": float(np.median(absolute_errors)),
            "p90_absolute_error": float(np.quantile(absolute_errors, 0.90)),
            "p95_absolute_error": float(np.quantile(absolute_errors, 0.95)),
            "maximum_absolute_error": float(absolute_errors.max()),
        }

    return {
        "by_weekday_or_weekend": by_weekpart,
        "by_actual_demand_quartile": {
            "grouping_method": (
                "Rank-based quartiles of the final-test actuals; descriptive only, "
                "not used for model selection."
            ),
            "groups": demand_quartiles,
        },
        "error_distribution": error_distribution,
        "prediction_intervals": {
            "estimated": False,
            "reason": (
                "No calibrated prediction intervals are reported: the available "
                "source-specific holdouts are short and do not establish stable "
                "coverage across seasons or operating regimes."
            ),
        },
    }


def train_daily_session_experiment(
    series: pd.Series,
    *,
    experiment_id: str,
    source: dict[str, Any],
    target_definition: str,
    unit: str,
    validation_windows: list[tuple[str, str]],
    test_start: str,
    test_end: str,
    model_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    """Select on pre-test validation; do not select on the final holdout."""
    frame = build_daily_supervised_frame(series)
    start = pd.Timestamp(test_start)
    end = pd.Timestamp(test_end)
    if (
        start.tzinfo is not None
        or end.tzinfo is not None
        or start != start.normalize()
        or end != end.normalize()
        or start > end
    ):
        raise ValueError("The final test window must be ordered timezone-naive dates")

    test = frame.loc[start:end]
    expected_test_dates = pd.date_range(start, end, freq="D")
    if not test.index.equals(expected_test_dates):
        raise ValueError("The final test window must contain every calendar date")
    pretest = frame.loc[frame.index < start]
    if pretest.empty:
        raise ValueError("The final test window must have earlier training rows")

    model_names = [
        "random_forest",
        "extra_trees",
        "hist_gradient_boosting",
    ]
    fold_scores: dict[str, list[dict[str, Any]]] = {
        name: [] for name in [*model_names, *_baseline_predictions(pretest).keys()]
    }
    previous_validation_end: pd.Timestamp | None = None
    for fold_number, (window_start, window_end) in enumerate(validation_windows, 1):
        validation_start = pd.Timestamp(window_start)
        validation_end = pd.Timestamp(window_end)
        if (
            validation_start.tzinfo is not None
            or validation_end.tzinfo is not None
            or validation_start != validation_start.normalize()
            or validation_end != validation_end.normalize()
            or validation_start > validation_end
            or validation_end >= start
            or (
                previous_validation_end is not None
                and validation_start <= previous_validation_end
            )
        ):
            raise ValueError(
                "Validation windows must be ordered, non-overlapping calendar "
                "dates before the final test window"
            )
        validation = pretest.loc[validation_start:validation_end]
        expected_dates = pd.date_range(validation_start, validation_end, freq="D")
        if not validation.index.equals(expected_dates):
            raise ValueError(
                f"Validation fold {fold_number} must contain every calendar date"
            )
        training = pretest.loc[pretest.index < validation_start]
        if training.empty or training.index.max() >= validation.index.min():
            raise ValueError("Each validation fold needs strictly earlier training data")

        for name, predicted in _baseline_predictions(validation).items():
            fold_scores[name].append(
                {
                    "fold": fold_number,
                    "validation_start": validation_start.date().isoformat(),
                    "validation_end": validation_end.date().isoformat(),
                    "training_rows": int(len(training)),
                    "validation_rows": int(len(validation)),
                    **_metrics(validation["target"].to_numpy(), predicted),
                }
            )
        for name in model_names:
            model = _new_regressor(name)
            model.fit(training[FEATURE_COLUMNS], training["target"])
            predicted = np.maximum(0.0, model.predict(validation[FEATURE_COLUMNS]))
            fold_scores[name].append(
                {
                    "fold": fold_number,
                    "validation_start": validation_start.date().isoformat(),
                    "validation_end": validation_end.date().isoformat(),
                    "training_rows": int(len(training)),
                    "validation_rows": int(len(validation)),
                    **_metrics(validation["target"].to_numpy(), predicted),
                }
            )
        previous_validation_end = validation_end

    if not validation_windows:
        raise ValueError("At least one chronological validation window is required")
    mean_validation_mae = {
        name: float(np.mean([fold["mae"] for fold in scores]))
        for name, scores in fold_scores.items()
    }
    selected_name = min(mean_validation_mae, key=mean_validation_mae.get)
    selected_model = (
        _new_regressor(selected_name) if selected_name in model_names else None
    )
    if selected_model is not None:
        selected_model.fit(pretest[FEATURE_COLUMNS], pretest["target"])
        predicted = np.maximum(0.0, selected_model.predict(test[FEATURE_COLUMNS]))
    else:
        predicted = _baseline_predictions(test)[selected_name]

    actual = test["target"].to_numpy(dtype=float)
    candidate_predictions: dict[str, np.ndarray] = {}
    for name in model_names:
        if name == selected_name and selected_model is not None:
            candidate = selected_model
        else:
            candidate = _new_regressor(name)
            candidate.fit(pretest[FEATURE_COLUMNS], pretest["target"])
        candidate_predictions[name] = np.maximum(
            0.0, candidate.predict(test[FEATURE_COLUMNS])
        )
    predicted = (
        candidate_predictions[selected_name]
        if selected_name in candidate_predictions
        else predicted
    )
    baseline_predictions = _baseline_predictions(test)
    all_test_predictions = {**baseline_predictions, **candidate_predictions}
    test_metrics = {
        "selected_model": _metrics(actual, predicted),
        "candidate_models": {
            name: _metrics(actual, values)
            for name, values in candidate_predictions.items()
        },
        "baselines": {
            name: _metrics(actual, values)
            for name, values in baseline_predictions.items()
        },
        "by_month": {},
    }
    for month, month_frame in test.groupby(test.index.to_period("M"), sort=True):
        positions = test.index.isin(month_frame.index)
        test_metrics["by_month"][str(month)] = {
            "selected_model": _metrics(actual[positions], predicted[positions]),
            "baselines": {
                name: _metrics(actual[positions], values[positions])
                for name, values in baseline_predictions.items()
            },
            "candidate_models": {
                name: _metrics(actual[positions], values[positions])
                for name, values in candidate_predictions.items()
            },
            "rows": int(positions.sum()),
        }

    deployed_model = (
        _new_regressor(selected_name) if selected_name in model_names else None
    )
    if deployed_model is not None:
        deployed_model.fit(frame[FEATURE_COLUMNS], frame["target"])
    report: dict[str, Any] = {
        "experiment_id": experiment_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source": source,
        "target_definition": target_definition,
        "unit": unit,
        "forecast_horizon_days": 1,
        "feature_columns": FEATURE_COLUMNS,
        "feature_policy": (
            "Uses only the preceding 28 consecutive source days. Missing dates "
            "split the series into separate segments and are never zero-filled."
        ),
        "validation_windows": [
            {"start": start_date, "end": end_date}
            for start_date, end_date in validation_windows
        ],
        "validation_scores": fold_scores,
        "mean_validation_mae": mean_validation_mae,
        "selected_model": selected_name,
        "training_window": {
            "start": pretest.index.min().date().isoformat(),
            "end": pretest.index.max().date().isoformat(),
            "rows": int(len(pretest)),
        },
        "deployed_model_training_window": {
            "start": frame.index.min().date().isoformat(),
            "end": frame.index.max().date().isoformat(),
            "rows": int(len(frame)),
            "final_test_used_only_after_evaluation": True,
        },
        "final_test_window": {
            "start": start.date().isoformat(),
            "end": end.date().isoformat(),
            "rows": int(len(test)),
            "was_used_for_model_selection": False,
        },
        "test_metrics": test_metrics,
        "test_reliability_diagnostics": _reliability_diagnostics(
            test.index, actual, all_test_predictions
        ),
        "test_predictions": [
            {
                "date": date.date().isoformat(),
                "actual": float(actual_value),
                "predicted": float(predicted_value),
                "error": float(predicted_value - actual_value),
                "candidate_predictions": {
                    name: float(values[position])
                    for name, values in candidate_predictions.items()
                },
                "candidate_errors": {
                    name: float(values[position] - actual_value)
                    for name, values in candidate_predictions.items()
                },
            }
            for position, (date, actual_value, predicted_value) in enumerate(
                zip(test.index, actual, predicted, strict=True)
            )
        ],
        "interpretation_limit": (
            "This forecasts aggregate reported session energy by session-start "
            "date for this dataset only. It is not interval-delivered energy, "
            "measured station power, or a forecast for another source or site."
        ),
    }
    bundle = {
        "experiment_id": experiment_id,
        "model_version": "0.1.0",
        "trained_at_utc": report["generated_at_utc"],
        "selected_model": selected_name,
        "model": deployed_model,
        "feature_columns": FEATURE_COLUMNS,
        "source": source,
        "target_definition": target_definition,
        "unit": unit,
        "forecast_horizon_days": 1,
        "test_metrics": test_metrics,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    report_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
