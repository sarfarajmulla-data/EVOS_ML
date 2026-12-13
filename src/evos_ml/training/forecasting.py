"""Leakage-aware one-step-ahead forecasting experiment."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FEATURE_COLUMNS = [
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
]
FORECAST_INTERVAL = pd.Timedelta(minutes=15)
RANDOM_STATE = 42
MIN_PREDICTION_KW = 0.0
MAX_PREDICTION_KW = 5000.0
MODEL_CONFIG = {
    "n_estimators": 200,
    "min_samples_leaf": 2,
    "max_features": 0.8,
    "max_leaf_nodes": 512,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}
MODEL_CONFIGS = {
    "random_forest": MODEL_CONFIG,
    "extra_trees": {
        "n_estimators": 200,
        "min_samples_leaf": 2,
        "max_features": 0.8,
        "max_leaf_nodes": 512,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    "hist_gradient_boosting": {
        "max_iter": 200,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 1.0,
        "random_state": RANDOM_STATE,
    },
}
HGB_SEARCH_CONFIGS = [
    {
        "max_iter": max_iter,
        "max_leaf_nodes": max_leaf_nodes,
        "min_samples_leaf": min_samples_leaf,
        "learning_rate": 0.1,
        "l2_regularization": 1.0,
        "random_state": RANDOM_STATE,
    }
    for max_iter, max_leaf_nodes, min_samples_leaf in product(
        (200, 300, 400), (15, 31, 63), (20, 30, 50)
    )
]
ROLLING_VALIDATION_FRACTIONS = ((0.45, 0.55), (0.60, 0.70), (0.75, 0.85))


def bound_load_predictions(predictions: np.ndarray) -> np.ndarray:
    """Apply the same physical output bounds used by the prediction API."""
    return np.clip(
        np.asarray(predictions, dtype=float),
        MIN_PREDICTION_KW,
        MAX_PREDICTION_KW,
    )


def bound_load_prediction(prediction: float) -> float:
    return float(np.clip(prediction, MIN_PREDICTION_KW, MAX_PREDICTION_KW))


def _new_regressor(name: str, config: dict[str, Any] | None = None):
    if name == "random_forest":
        return RandomForestRegressor(**(config or MODEL_CONFIGS[name]))
    if name == "extra_trees":
        return ExtraTreesRegressor(**(config or MODEL_CONFIGS[name]))
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**(config or MODEL_CONFIGS[name]))
    raise ValueError(f"Unknown regressor: {name}")


def build_supervised_frame(series: pd.Series) -> pd.DataFrame:
    """Build next-interval features using only observations available at issue time."""
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("The source time series must use a DatetimeIndex")
    series = series.astype(float).sort_index()
    if series.index.has_duplicates:
        raise ValueError("The source time series contains duplicate timestamps")
    if series.index.hasnans:
        raise ValueError("The source time series contains invalid timestamps")
    if not np.isfinite(series.to_numpy()).all() or (series < 0).any():
        raise ValueError("The source time series must contain finite non-negative values")
    if not (series.index.to_series().diff().dropna() == FORECAST_INTERVAL).all():
        raise ValueError("The source time series must have regular 15-minute intervals")
    if len(series) < 673:
        raise ValueError("At least 673 observations are required for a one-week lag")

    target_time = series.index + FORECAST_INTERVAL
    interval_of_day = target_time.hour * 4 + target_time.minute // 15
    interval_of_week = target_time.day_of_week * 96 + interval_of_day
    frame = pd.DataFrame(
        {
            "lag_1": series.to_numpy(),
            "lag_4": series.shift(3).to_numpy(),
            "lag_96": series.shift(95).to_numpy(),
            "lag_672": series.shift(671).to_numpy(),
            "rolling_mean_4": series.rolling(4).mean().to_numpy(),
            "rolling_mean_96": series.rolling(96).mean().to_numpy(),
            "daily_sin": np.sin(2 * np.pi * interval_of_day / 96),
            "daily_cos": np.cos(2 * np.pi * interval_of_day / 96),
            "weekly_sin": np.sin(2 * np.pi * interval_of_week / 672),
            "weekly_cos": np.cos(2 * np.pi * interval_of_week / 672),
            "target": series.shift(-1).to_numpy(),
        },
        index=target_time,
    )
    frame.index.name = "target_time"
    return frame.dropna()


def build_api_features(recent_load_kw: list[float], target_time: pd.Timestamp) -> pd.DataFrame:
    if len(recent_load_kw) != 672:
        raise ValueError("Exactly 672 observations are required for API inference")
    values = np.asarray(recent_load_kw, dtype=float)
    interval_of_day = target_time.hour * 4 + target_time.minute // 15
    interval_of_week = target_time.day_of_week * 96 + interval_of_day
    return pd.DataFrame(
        [
            [
                values[-1],
                values[-4],
                values[-96],
                values[-672],
                values[-4:].mean(),
                values[-96:].mean(),
                np.sin(2 * np.pi * interval_of_day / 96),
                np.cos(2 * np.pi * interval_of_day / 96),
                np.sin(2 * np.pi * interval_of_week / 672),
                np.cos(2 * np.pi * interval_of_week / 672),
            ]
        ],
        columns=FEATURE_COLUMNS,
        index=pd.DatetimeIndex([target_time], name="target_time"),
    )


def chronological_split(
    frame: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave test observations")
    if not frame.index.is_monotonic_increasing:
        raise ValueError("Chronological splitting requires time-ordered observations")

    train_end = int(len(frame) * train_fraction)
    validation_end = int(len(frame) * (train_fraction + validation_fraction))
    train, validation, test = (
        frame.iloc[:train_end],
        frame.iloc[train_end:validation_end],
        frame.iloc[validation_end:],
    )
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Each chronological split must contain observations")
    return train, validation, test


def _rolling_validation_folds(
    frames: dict[str, pd.DataFrame], target_station_id: str
) -> list[tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]]:
    target_frame = frames[target_station_id]
    folds = []
    for fold_number, (train_fraction, validation_end_fraction) in enumerate(
        ROLLING_VALIDATION_FRACTIONS, start=1
    ):
        validation_start = int(len(target_frame) * train_fraction)
        validation_end = int(len(target_frame) * validation_end_fraction)
        validation = target_frame.iloc[validation_start:validation_end]
        if validation.empty:
            raise ValueError("Rolling validation folds must contain observations")
        cutoff = validation.index[0]
        station_training_frames = {
            station_id: frame.loc[frame.index < cutoff]
            for station_id, frame in frames.items()
        }
        training = pd.concat(list(station_training_frames.values()))
        if training.empty or training.index.max() >= validation.index.min():
            raise ValueError("Rolling validation folds must be strictly chronological")
        folds.append(
            (
                training,
                validation,
                {
                    "fold": fold_number,
                    "training_rows_total": int(len(training)),
                    "validation_rows": int(len(validation)),
                    **{
                        f"training_rows_{station_id}": int(len(station_frame))
                        for station_id, station_frame in station_training_frames.items()
                    },
                },
            )
        )
    return folds


def _metrics(
    actual: pd.Series, predicted: np.ndarray, metric_unit_key: str = "kw"
) -> dict[str, float | None]:
    denominator = float(np.abs(actual).sum())
    return {
        f"mae_{metric_unit_key}": float(mean_absolute_error(actual, predicted)),
        f"rmse_{metric_unit_key}": float(np.sqrt(mean_squared_error(actual, predicted))),
        "wape_percent": (
            float(np.abs(actual.to_numpy() - predicted).sum() / denominator * 100)
            if denominator > 0
            else None
        ),
        "r2": float(r2_score(actual, predicted)),
    }


def train_experiment(
    series: pd.Series,
    model_path: Path,
    report_path: Path,
    source_manifest: dict[str, Any],
    station_metadata: dict[str, Any],
    station_id: str = "A1",
    *,
    experiment_id: str = "mp_evdata_a1",
    target: str = "next 15-minute station-level power",
    unit: str = "kW (source column: power)",
    metric_unit_key: str = "kw",
    dataset_name: str = "MP-EVData",
    related_series: dict[str, pd.Series] | None = None,
    related_station_metadata: dict[str, dict[str, Any]] | None = None,
    forward_holdout_series: pd.Series | None = None,
    forward_holdout_related_series: dict[str, pd.Series] | None = None,
) -> dict[str, Any]:
    related_series = related_series or {}
    series_by_station = {station_id: series, **related_series}
    if len(series_by_station) != 1 + len(related_series):
        raise ValueError("The target station cannot also be a related training station")
    for related_id, related_profile in related_series.items():
        if not related_profile.index.equals(series.index):
            raise ValueError(
                f"Related station {related_id} must have the same timestamp index "
                "as the target station to avoid temporal leakage"
            )

    related_station_ids = sorted(related_series)
    station_feature_columns = [
        f"station_{name}" for name in [station_id, *related_station_ids]
    ] if related_station_ids else []
    feature_columns = [*FEATURE_COLUMNS, *station_feature_columns]
    frames: dict[str, pd.DataFrame] = {}
    splits: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}
    for current_station_id, current_series in series_by_station.items():
        frame = build_supervised_frame(current_series)
        for encoded_station_id in [station_id, *related_station_ids]:
            feature_name = f"station_{encoded_station_id}"
            if station_feature_columns:
                frame[feature_name] = float(current_station_id == encoded_station_id)
        frames[current_station_id] = frame
        splits[current_station_id] = chronological_split(frame)

    frame = frames[station_id]
    train, validation, test = splits[station_id]
    fit_train = pd.concat([splits[name][0] for name in series_by_station])
    fit_validation = pd.concat([splits[name][1] for name in series_by_station])
    all_training_rows = pd.concat(list(frames.values()))
    extended_train = (
        all_training_rows
        if forward_holdout_series is not None
        else pd.concat([fit_train, fit_validation])
    )
    mae_key = f"mae_{metric_unit_key}"
    validation_scores = {
        "naive_persistence": _metrics(
            validation["target"], validation["lag_1"].to_numpy(), metric_unit_key
        ),
        "previous_day_seasonal": _metrics(
            validation["target"], validation["lag_96"].to_numpy(), metric_unit_key
        ),
    }
    candidate_configs = {
        name: MODEL_CONFIGS[name] for name in ("random_forest", "extra_trees")
    }
    rolling_folds = _rolling_validation_folds(frames, station_id)
    fold_metrics: dict[str, list[dict[str, float | None]]] = {
        "naive_persistence": [],
        "previous_day_seasonal": [],
        "random_forest": [],
        "extra_trees": [],
    }
    hgb_fold_mae: list[list[float]] = [[] for _ in HGB_SEARCH_CONFIGS]
    fold_periods = []
    for training, fold_validation, fold_info in rolling_folds:
        fold_metrics["naive_persistence"].append(
            _metrics(
                fold_validation["target"],
                fold_validation["lag_1"].to_numpy(),
                metric_unit_key,
            )
        )
        fold_metrics["previous_day_seasonal"].append(
            _metrics(
                fold_validation["target"],
                fold_validation["lag_96"].to_numpy(),
                metric_unit_key,
            )
        )
        for model_name in ("random_forest", "extra_trees"):
            candidate = _new_regressor(model_name, candidate_configs[model_name])
            candidate.fit(training[feature_columns], training["target"])
            fold_metrics[model_name].append(
                _metrics(
                    fold_validation["target"],
                    bound_load_predictions(
                        candidate.predict(fold_validation[feature_columns])
                    ),
                    metric_unit_key,
                )
            )
        for config_index, config in enumerate(HGB_SEARCH_CONFIGS):
            candidate = _new_regressor("hist_gradient_boosting", config)
            candidate.fit(training[feature_columns], training["target"])
            score = _metrics(
                fold_validation["target"],
                bound_load_predictions(
                    candidate.predict(fold_validation[feature_columns])
                ),
                metric_unit_key,
            )
            hgb_fold_mae[config_index].append(float(score[mae_key]))
        fold_periods.append(
            {
                **fold_info,
                "training_end": training.index.max().isoformat(),
                "validation_start": fold_validation.index.min().isoformat(),
                "validation_end": fold_validation.index.max().isoformat(),
            }
        )

    hgb_search_results = [
        {
            "config": config,
            "fold_mae": fold_mae,
            "mean_validation_mae": float(np.mean(fold_mae)),
        }
        for config, fold_mae in zip(HGB_SEARCH_CONFIGS, hgb_fold_mae)
    ]
    best_hgb_result = min(
        hgb_search_results, key=lambda result: result["mean_validation_mae"]
    )
    candidate_configs["hist_gradient_boosting"] = best_hgb_result["config"]
    selection_scores = {
        name: float(np.mean([score[mae_key] for score in scores]))
        for name, scores in fold_metrics.items()
    }
    selection_scores["hist_gradient_boosting"] = best_hgb_result[
        "mean_validation_mae"
    ]
    candidates = {}
    for model_name, config in candidate_configs.items():
        candidate = _new_regressor(model_name, config)
        candidate.fit(fit_train[feature_columns], fit_train["target"])
        candidates[model_name] = candidate
        validation_scores[model_name] = _metrics(
            validation["target"],
            bound_load_predictions(candidate.predict(validation[feature_columns])),
            metric_unit_key,
        )
    selected_model = min(selection_scores, key=lambda name: selection_scores[name])
    model_selection_validation = {
        "method": "expanding-window rolling-origin validation",
        "fold_count": len(rolling_folds),
        "selection_metric": f"mean {mae_key} across chronological folds",
        "folds": fold_periods,
        "mean_mae_by_model": selection_scores,
        "hist_gradient_boosting_candidates": hgb_search_results,
    }
    related_station_validation_control = None
    if related_station_ids and selected_model in MODEL_CONFIGS:
        target_only_model = _new_regressor(
            selected_model, candidate_configs[selected_model]
        )
        target_only_model.fit(train[feature_columns], train["target"])
        target_only_score = _metrics(
            validation["target"],
            bound_load_predictions(
                target_only_model.predict(validation[feature_columns])
            ),
            metric_unit_key,
        )
        related_station_validation_control = {
            "model": selected_model,
            "a1_only_validation_metrics": target_only_score,
            "pooled_validation_metrics": validation_scores[selected_model],
            "interpretation": (
                "A1-only and pooled models use the same selected estimator "
                "configuration; only the pooled model sees A2 training rows."
            ),
        }

    if selected_model in MODEL_CONFIGS:
        model = _new_regressor(selected_model, candidate_configs[selected_model])
        if forward_holdout_series is not None:
            model.fit(extended_train[feature_columns], extended_train["target"])
        else:
            model.fit(
                pd.concat([fit_train, fit_validation])[feature_columns],
                pd.concat([fit_train, fit_validation])["target"],
            )
    else:
        model = None
    if forward_holdout_series is not None:
        if not forward_holdout_series.index.equals(
            pd.date_range(
                series.index[-1] + FORECAST_INTERVAL,
                periods=len(forward_holdout_series),
                freq=FORECAST_INTERVAL,
            )
        ):
            raise ValueError(
                "Forward holdout must start immediately after training data on "
                "the regular 15-minute grid"
            )
        future_series = pd.concat([series, forward_holdout_series])
        test = build_supervised_frame(future_series)
        test = test.loc[
            forward_holdout_series.index.min() : forward_holdout_series.index.max()
        ].copy()
        if station_feature_columns:
            for encoded_station_id in [station_id, *related_station_ids]:
                test[f"station_{encoded_station_id}"] = float(
                    station_id == encoded_station_id
                )
        if test.empty:
            raise ValueError("Forward holdout contains no supervised target rows")
        test_predictions = {
            "naive_persistence": test["lag_1"].to_numpy(),
            "previous_day_seasonal": test["lag_96"].to_numpy(),
        }
        test_scores = {
            name: _metrics(test["target"], values, metric_unit_key)
            for name, values in test_predictions.items()
        }
        if selected_model in MODEL_CONFIGS:
            test_predictions[selected_model] = bound_load_predictions(
                model.predict(test[feature_columns])
            )
            test_scores[selected_model] = _metrics(
                test["target"], test_predictions[selected_model], metric_unit_key
            )
        elif selected_model == "naive_persistence":
            test_predictions[selected_model] = test["lag_1"].to_numpy()
            test_scores[selected_model] = test_scores["naive_persistence"]
        else:
            test_predictions[selected_model] = test["lag_96"].to_numpy()
            test_scores[selected_model] = test_scores["previous_day_seasonal"]
        related_holdout_metrics = {}
        for related_id, related_holdout in (
            forward_holdout_related_series or {}
        ).items():
            if related_id not in related_series:
                raise ValueError(
                    f"Forward holdout station {related_id} was not used in training"
                )
            if not related_holdout.index.equals(forward_holdout_series.index):
                raise ValueError(
                    "Related forward holdouts must use the same timestamps as "
                    "the target station holdout"
                )
            related_history = series_by_station[related_id]
            expected_index = pd.date_range(
                related_history.index[-1] + FORECAST_INTERVAL,
                periods=len(related_holdout),
                freq=FORECAST_INTERVAL,
            )
            if not related_holdout.index.equals(expected_index):
                raise ValueError(
                    f"Forward holdout for station {related_id} must immediately "
                    "follow its training data"
                )
            related_frame = build_supervised_frame(
                pd.concat([related_history, related_holdout])
            )
            related_frame = related_frame.loc[
                related_holdout.index.min() : related_holdout.index.max()
            ].copy()
            for encoded_station_id in [station_id, *related_station_ids]:
                related_frame[f"station_{encoded_station_id}"] = float(
                    related_id == encoded_station_id
                )
            related_predictions = {
                "naive_persistence": related_frame["lag_1"].to_numpy(),
                "previous_day_seasonal": related_frame["lag_96"].to_numpy(),
            }
            if selected_model in MODEL_CONFIGS:
                related_predictions[selected_model] = bound_load_predictions(
                    model.predict(related_frame[feature_columns])
                )
            related_holdout_metrics[related_id] = {
                name: _metrics(related_frame["target"], values, metric_unit_key)
                for name, values in related_predictions.items()
            }
    else:
        if forward_holdout_related_series:
            raise ValueError(
                "Related forward holdouts require a target-station forward holdout"
            )
        related_holdout_metrics = {}
        test_scores = {
            "naive_persistence": _metrics(
                test["target"], test["lag_1"].to_numpy(), metric_unit_key
            ),
            "previous_day_seasonal": _metrics(
                test["target"], test["lag_96"].to_numpy(), metric_unit_key
            ),
        }
        test_predictions: dict[str, np.ndarray] = {
            "naive_persistence": test["lag_1"].to_numpy(),
            "previous_day_seasonal": test["lag_96"].to_numpy(),
        }
        for model_name, candidate in candidates.items():
            if model_name == selected_model:
                candidate = model
            test_predictions[model_name] = bound_load_predictions(
                candidate.predict(test[feature_columns])
            )
            test_scores[model_name] = _metrics(
                test["target"], test_predictions[model_name], metric_unit_key
            )

    if selected_model in {"naive_persistence", "previous_day_seasonal"}:
        model = None

    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "selected_model": selected_model,
        "station_id": station_id,
        "model_version": "0.2.0",
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "experiment_id": experiment_id,
        "target": target,
        "unit": unit,
        "forecast_horizon_minutes": 15,
        "feature_columns": feature_columns,
        "prediction_output_bounds_kw": {
            "minimum": MIN_PREDICTION_KW,
            "maximum": MAX_PREDICTION_KW,
        },
        "training_data": {
            "dataset": dataset_name,
            "doi": source_manifest["doi"],
            "article_version": source_manifest["article_version"],
            "license": source_manifest["license"],
            "acquired_at_utc": source_manifest["acquired_at_utc"],
            "source_file": {
                "name": source_manifest.get(
                    "file_name", "station-level load Profile 15min.xlsx"
                ),
                "checksum_algorithm": "MD5",
                "verified_checksum": source_manifest["verified_md5"],
            },
            "station_metadata": station_metadata,
            "related_station_ids": related_station_ids,
            "related_station_metadata": related_station_metadata or {},
            "period_start": series.index.min().isoformat(),
            "period_end": series.index.max().isoformat(),
        },
        "validation_metrics": validation_scores,
        "test_metrics": test_scores,
        "model_config": candidate_configs.get(selected_model, {}),
        "all_model_configs": candidate_configs,
        "model_selection": model_selection_validation,
        "hyperparameter_search": {
            "estimator": "HistGradientBoostingRegressor",
            "candidate_count": len(HGB_SEARCH_CONFIGS),
            "selection_metric": model_selection_validation["selection_metric"],
            "validation_candidates": hgb_search_results,
        },
        "related_station_validation_control": related_station_validation_control,
        "random_state": RANDOM_STATE,
    }
    joblib.dump(bundle, model_path)

    plot_paths = _save_evaluation_plots(
        test, test_predictions, selected_model, report_path.parent, experiment_id, unit
    )
    report = {
        **{key: value for key, value in bundle.items() if key != "model"},
        "sample_counts": {
            "supervised_total": int(len(frame)),
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
            "training_rows_total": int(len(fit_train)),
            "training_rows_by_station": {
                name: int(len(splits[name][0])) for name in series_by_station
            },
            "deployment_training_rows_total": int(len(extended_train)),
            "forward_holdout": (
                int(len(test)) if forward_holdout_series is not None else None
            ),
        },
        "split_periods": {
            "train_start": train.index.min().isoformat(),
            "train_end": train.index.max().isoformat(),
            "validation_start": validation.index.min().isoformat(),
            "validation_end": validation.index.max().isoformat(),
            "test_start": test.index.min().isoformat(),
            "test_end": test.index.max().isoformat(),
        },
        "selection_rule": (
            f"Lowest mean rolling-origin validation MAE ({mae_key}); "
            "the forward holdout was not used for selection."
        ),
        "forward_holdout": (
            {
                "series_start": forward_holdout_series.index.min().isoformat(),
                "series_end": forward_holdout_series.index.max().isoformat(),
                "observations": int(len(forward_holdout_series)),
                "related_station_metrics": related_holdout_metrics,
                "interpretation": (
                    "Future chronological holdout evaluated after model selection; "
                    "only the validation split was used for model selection."
                ),
            }
            if forward_holdout_series is not None
            else None
        ),
        "feature_importance": (
            {
                name: float(value)
                for name, value in zip(feature_columns, model.feature_importances_)
            }
            if selected_model in {"random_forest", "extra_trees"}
            else None
        ),
        "plots": plot_paths,
        "model_artifact": str(model_path),
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _save_evaluation_plots(
    test: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    selected_model: str,
    output_dir: Path,
    experiment_id: str,
    unit: str,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    predicted = predictions[selected_model]
    actual = test["target"].to_numpy()
    timestamps = test.index

    comparison_path = output_dir / f"{experiment_id}_actual_vs_predicted.png"
    fig, axis = plt.subplots(figsize=(13, 5))
    sample = min(len(test), 672)
    axis.plot(timestamps[:sample], actual[:sample], label="Observed")
    axis.plot(timestamps[:sample], predicted[:sample], label="Forecast")
    axis.set(title=f"{experiment_id} held-out test: observed vs forecast (first 7 days)", ylabel=unit)
    axis.legend()
    fig.tight_layout()
    fig.savefig(comparison_path, dpi=140)
    plt.close(fig)

    model_names = list(predictions)
    mae_values = [
        mean_absolute_error(actual, predictions[name]) for name in model_names
    ]
    comparison_metrics_path = output_dir / f"{experiment_id}_model_comparison.png"
    fig, axis = plt.subplots(figsize=(10, 5))
    axis.bar(model_names, mae_values)
    axis.set(title=f"{experiment_id} held-out test model comparison", ylabel=f"MAE ({unit})")
    axis.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(comparison_metrics_path, dpi=140)
    plt.close(fig)

    error_path = output_dir / f"{experiment_id}_error_distribution.png"
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.hist(actual - predicted, bins=50)
    axis.set(title=f"Selected model error distribution: {selected_model}", xlabel=f"Observed - forecast ({unit})", ylabel="Intervals")
    fig.tight_layout()
    fig.savefig(error_path, dpi=140)
    plt.close(fig)
    return {
        "actual_vs_predicted": str(comparison_path),
        "model_comparison": str(comparison_metrics_path),
        "error_distribution": str(error_path),
    }
