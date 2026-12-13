import pandas as pd
import pytest

from evos_ml import replay
from evos_ml.forecaster import ForecastError


def _table(tmp_path):
    times = pd.date_range("2024-11-01", periods=8, freq="15min")
    table = pd.DataFrame({"issue_time": times, "station_id": "mpev:A3"})
    for name in ("target", "random_forest", "previous_day"):
        for step in range(1, 5):
            # The value encodes the slot it belongs to.
            table[f"{name}_{step}"] = [float(i + step) for i in range(8)]
    path = tmp_path / "p.parquet"
    table.to_parquet(path)
    return path


def test_replay_shows_only_past_as_history(tmp_path):
    result = replay.replay(_table(tmp_path), "mpev:A3", pd.Timestamp("2024-11-01T01:00"), 24)
    assert result["issue_time"] == "2024-11-01T01:00:00"
    assert [p["power_kw"] for p in result["history"]] == [1.0, 2.0, 3.0, 4.0]
    assert result["history"][-1]["interval_start"] == result["issue_time"]
    assert [p["power_kw"] for p in result["forecast"]] == [5.0, 6.0, 7.0, 8.0]
    assert result["forecast"][0]["interval_start"] == "2024-11-01T01:15:00"


def test_replay_errors(tmp_path):
    path = _table(tmp_path)
    for station, at, code in (
        ("nope", None, "unknown_station"),
        ("mpev:A3", pd.Timestamp("2023-01-01"), "outside_replay"),
    ):
        with pytest.raises(ForecastError) as error:
            replay.replay(path, station, at, 24)
        assert error.value.code == code
