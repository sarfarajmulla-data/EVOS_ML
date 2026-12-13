"""Forecast the next four 15-minute station-power values from the last seven days.

A forecast is issued after the interval starting at time t has finished. Every
feature uses values at or before t; the targets are t+15, t+30, t+45 and t+60.
The learned models predict the *change* from the current value, divided by the
station's seven-day average, so large and small stations share one model.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

INTERVAL = pd.Timedelta(minutes=15)
HISTORY = 672  # seven days of 15-minute intervals
HORIZONS = (1, 2, 3, 4)
RANDOM_STATE = 42
MIN_SCALE_KW = 1.0

SCALED_FEATURES = (
    "power_now",
    "power_15m_ago",
    "power_1h_ago",
    "yesterday_next_15m",
    "yesterday_next_60m",
    "last_week_next_15m",
    "last_week_next_60m",
    "mean_last_1h",
    "mean_last_24h",
)
FEATURE_NAMES = (
    *SCALED_FEATURES,
    "mean_last_7d_kw",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
)
TARGETS = tuple(f"target_{h}" for h in HORIZONS)

BASELINES = ("persistence", "previous_day", "previous_week")
RF_BASE = {
    "n_estimators": 100,
    "max_samples": 0.5,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}
RF_GRID = [
    {"min_samples_leaf": leaf, "max_features": features}
    for leaf in (10, 50)
    for features in (0.5, 1.0)
]

VALIDATION_FOLDS = (
    ("2024-08-01", "2024-09-01"),
    ("2024-09-01", "2024-10-01"),
    ("2024-10-01", "2024-11-01"),
)
TEST_PERIOD = ("2024-11-01", "2025-01-01")


LAGS = (0, 1, 4, 92, 93, 94, 95, 668, 669, 670, 671)
MEANS = (4, 96, HISTORY)


def windows(series: pd.Series) -> dict[str, pd.Series]:
    """Lagged values and trailing means of a history that is already known."""
    result = {f"lag_{n}": series.shift(n) for n in LAGS}
    result |= {f"mean_{n}": series.rolling(n).mean() for n in MEANS}
    return result


def feature_frame(
    series: pd.Series, known: dict[str, pd.Series] | None = None
) -> pd.DataFrame:
    """Features and baselines per issue time, from a regular (gap = NaN) series.

    `known` replaces the windows when a past value is only partly known at issue
    time (see data_processing.sessions.AsOfView). A row is complete only if the
    whole seven-day window of `series` has no gap.
    """
    w = known or windows(series)
    full_window = series.rolling(HISTORY).count() == HISTORY
    mean_7d = w[f"mean_{HISTORY}"]
    scale = mean_7d.clip(lower=MIN_SCALE_KW)
    first_target = series.index + INTERVAL
    hour = first_target.hour + first_target.minute / 60
    # lag_95 is the slot one day before the first target, lag_671 one week before.
    raw = {
        "power_now": w["lag_0"],
        "power_15m_ago": w["lag_1"],
        "power_1h_ago": w["lag_4"],
        "yesterday_next_15m": w["lag_95"],
        "yesterday_next_60m": w["lag_92"],
        "last_week_next_15m": w["lag_671"],
        "last_week_next_60m": w["lag_668"],
        "mean_last_1h": w["mean_4"],
        "mean_last_24h": w["mean_96"],
    }
    columns: dict[str, Any] = {name: values / scale for name, values in raw.items()}
    columns |= {
        "mean_last_7d_kw": mean_7d,
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "day_of_week": first_target.day_of_week,
        "is_weekend": (first_target.day_of_week >= 5).astype(int),
        "now_kw": w["lag_0"],
        "scale_kw": scale,
    }
    for h in HORIZONS:
        columns[f"persistence_{h}"] = w["lag_0"]
        columns[f"previous_day_{h}"] = w[f"lag_{96 - h}"]
        columns[f"previous_week_{h}"] = w[f"lag_{HISTORY - h}"]
    frame = pd.DataFrame(columns, index=series.index)
    return frame[full_window]


def supervised_frame(
    station_id: str, series: pd.Series, known: dict[str, pd.Series] | None = None
) -> pd.DataFrame:
    """Add the four future targets; rows touching any gap are dropped."""
    frame = feature_frame(series, known)
    for h in HORIZONS:
        frame[f"target_{h}"] = series.shift(-h).reindex(frame.index)
    frame = frame.dropna()
    frame.insert(0, "station_id", station_id)
    frame.index.name = "issue_time"
    return frame


def period_rows(frame: pd.DataFrame, start: str | None, end: str) -> pd.DataFrame:
    """Rows issued from `start` whose last target still falls before `end`."""
    mask = frame.index + len(HORIZONS) * INTERVAL < pd.Timestamp(end)
    if start:
        mask &= frame.index >= pd.Timestamp(start)
    return frame[mask]


def fit(
    kind: str,
    rows: pd.DataFrame,
    config: dict[str, Any] | None = None,
    *,
    predict_change: bool = True,
):
    scale = rows["scale_kw"].to_numpy()[:, None]
    target = rows[list(TARGETS)].to_numpy()
    if predict_change:
        target = target - rows["now_kw"].to_numpy()[:, None]
    model = (
        LinearRegression()
        if kind == "linear_regression"
        else RandomForestRegressor(**{**RF_BASE, **(config or {})})
    )
    return model.fit(rows[list(FEATURE_NAMES)], target / scale)


def predict(
    name: str, model, rows: pd.DataFrame, *, predict_change: bool = True
) -> np.ndarray:
    """Return an (rows, 4) array of non-negative kW for a baseline or fitted model."""
    if name in BASELINES:
        return rows[[f"{name}_{h}" for h in HORIZONS]].to_numpy()
    output = model.predict(rows[list(FEATURE_NAMES)])
    output = output * rows["scale_kw"].to_numpy()[:, None]
    if predict_change:
        output = output + rows["now_kw"].to_numpy()[:, None]
    return np.clip(output, 0.0, None)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    error = predicted - actual
    total = float(np.abs(actual).sum())
    spread = float(((actual - actual.mean()) ** 2).sum())
    return {
        "mae_kw": float(np.abs(error).mean()),
        "rmse_kw": float(np.sqrt((error**2).mean())),
        "wape_percent": float(np.abs(error).sum() / total * 100) if total else None,
        "r2": float(1 - (error**2).sum() / spread) if spread else None,
    }


def evaluate(rows: pd.DataFrame, predicted: np.ndarray) -> dict[str, Any]:
    """Pooled, per-station and per-horizon errors.

    `mae_ratio_vs_persistence` is the mean over stations and horizons of
    model MAE / persistence MAE, so small stations count as much as large ones.
    Below 1 means better than persistence.
    """
    actual = rows[list(TARGETS)].to_numpy()
    persistence = predict("persistence", None, rows)
    stations: dict[str, Any] = {}
    ratios = []
    for station_id in sorted(rows["station_id"].unique()):
        mask = (rows["station_id"] == station_id).to_numpy()
        per_horizon = {}
        station_ratios = []
        for i, h in enumerate(HORIZONS):
            result = metrics(actual[mask, i], predicted[mask, i])
            base = float(np.abs(persistence[mask, i] - actual[mask, i]).mean())
            result["persistence_mae_kw"] = base
            if base > 0:
                station_ratios.append(result["mae_kw"] / base)
            per_horizon[f"{h * 15}_min"] = result
        ratio = float(np.mean(station_ratios)) if station_ratios else None
        if ratio is not None:
            ratios.append(ratio)
        stations[station_id] = {
            "rows": int(mask.sum()),
            "mae_ratio_vs_persistence": ratio,
            "horizons": per_horizon,
        }
    return {
        "rows": int(len(rows)),
        "mae_ratio_vs_persistence": float(np.mean(ratios)) if ratios else None,
        "macro_station_mae_kw": float(
            np.mean(
                [
                    np.mean([m["mae_kw"] for m in s["horizons"].values()])
                    for s in stations.values()
                ]
            )
        ),
        "pooled": metrics(actual.ravel(), predicted.ravel()),
        "per_horizon": {
            f"{h * 15}_min": metrics(actual[:, i], predicted[:, i])
            for i, h in enumerate(HORIZONS)
        },
        "absolute_error_percentiles_kw": {
            f"p{q}": float(np.percentile(np.abs(predicted - actual), q))
            for q in (50, 90, 95, 99)
        },
        "stations": stations,
    }


def network_totals(rows: pd.DataFrame, predicted: np.ndarray) -> dict[str, Any]:
    """Errors of the summed forecast, only where every station has a row."""
    columns = [f"p{h}" for h in HORIZONS]
    table = rows[["station_id", *TARGETS]].copy()
    table[columns] = predicted
    grouped = table.groupby(level=0)
    complete = grouped["station_id"].count() == rows["station_id"].nunique()
    totals = grouped[[*TARGETS, *columns]].sum()[complete]
    actual = totals[list(TARGETS)].to_numpy()
    forecast = totals[columns].to_numpy()
    return {
        "stations": int(rows["station_id"].nunique()),
        "timestamps": int(len(totals)),
        "per_horizon": {
            f"{h * 15}_min": metrics(actual[:, i], forecast[:, i])
            for i, h in enumerate(HORIZONS)
        },
    }


def run_experiment(
    series_by_station: dict[str, pd.Series],
    log=print,
    known_by_station: dict[str, dict[str, pd.Series]] | None = None,
) -> dict[str, Any]:
    """Select on rolling-origin validation, then score the untouched test period."""
    known_by_station = known_by_station or {}
    data = pd.concat(
        [
            supervised_frame(sid, series, known_by_station.get(sid))
            for sid, series in sorted(series_by_station.items())
        ]
    )
    if data.empty:
        raise ValueError("No station has eight contiguous days of observations")
    folds = [
        (period_rows(data, None, start), period_rows(data, start, end))
        for start, end in VALIDATION_FOLDS
    ]

    def validate(name: str, config=None, predict_change=True) -> dict[str, Any]:
        outputs, targets = [], []
        for train, held_out in folds:
            model = (
                None
                if name in BASELINES
                else fit(name, train, config, predict_change=predict_change)
            )
            outputs.append(
                predict(name, model, held_out, predict_change=predict_change)
            )
            targets.append(held_out)
        result = evaluate(pd.concat(targets), np.vstack(outputs))
        log(
            f"validation {name} {config or ''} change={predict_change}: "
            f"ratio={result['mae_ratio_vs_persistence']:.4f}"
        )
        return result

    validation = {name: validate(name) for name in BASELINES}
    validation["linear_regression"] = validate("linear_regression")
    search = [(config, validate("random_forest", config)) for config in RF_GRID]
    rf_config, validation["random_forest"] = min(
        search, key=lambda item: item[1]["mae_ratio_vs_persistence"]
    )
    level = validate("random_forest", rf_config, predict_change=False)

    selected = min(validation, key=lambda n: validation[n]["mae_ratio_vs_persistence"])
    train = period_rows(data, None, TEST_PERIOD[0])
    test = period_rows(data, *TEST_PERIOD)
    models = {
        "linear_regression": fit("linear_regression", train),
        "random_forest": fit("random_forest", train, rf_config),
    }
    predictions = {
        name: predict(name, models.get(name), test) for name in validation
    }
    test_results = {name: evaluate(test, p) for name, p in predictions.items()}
    for name, result in test_results.items():
        log(f"test {name}: ratio={result['mae_ratio_vs_persistence']:.4f}")

    learned = min(
        models, key=lambda n: validation[n]["mae_ratio_vs_persistence"]
    )
    held_out_stations = {}
    for station_id in sorted(series_by_station):
        rest = train[train["station_id"] != station_id]
        own = test[test["station_id"] == station_id]
        if rest.empty or own.empty:
            continue
        model = fit(learned, rest, rf_config if learned == "random_forest" else None)
        result = evaluate(own, predict(learned, model, own))
        held_out_stations[station_id] = result["stations"][station_id]
        log(
            f"held-out {station_id}: "
            f"ratio={result['mae_ratio_vs_persistence']:.4f}"
        )

    forest = models["random_forest"]
    return {
        "selected": selected,
        "selected_model_object": models.get(selected),
        "rf_config": {**RF_BASE, **rf_config},
        "validation": validation,
        "rf_search": [
            {"config": c, "mae_ratio_vs_persistence": r["mae_ratio_vs_persistence"]}
            for c, r in search
        ],
        "rf_level_target_ablation": level["mae_ratio_vs_persistence"],
        "test": test_results,
        "test_network": {
            name: network_totals(test, p) for name, p in predictions.items()
        },
        "held_out_station": {"model": learned, "stations": held_out_stations},
        "rf_feature_importance": dict(
            zip(FEATURE_NAMES, map(float, forest.feature_importances_))
        ),
        "rows": {"train": int(len(train)), "test": int(len(test))},
        "test_rows": test,
        "test_predictions": predictions,
    }
