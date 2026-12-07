import pandas as pd
import pytest

from evos_ml.data_processing.mp_evdata import load_power_series


def test_loads_only_power_profiles_and_limits_to_2024(tmp_path):
    workbook = tmp_path / "profiles.xlsx"
    metadata = pd.DataFrame(
        {
            "Charging Prototypes": ["Taxi Demonstration Station"],
            "ID": ["A1"],
            "Single-pile Power（kW）": [80],
            "Capacity（kW）": [5000],
        }
    )
    profile = pd.DataFrame(
        {
            "datetime": pd.to_datetime(
                ["2024-12-31 23:30", "2024-12-31 23:45", "2025-01-01 00:00"]
            ),
            "power": [12.0, 15.0, 99.0],
        }
    )
    counts = pd.DataFrame(
        {
            "datetime": pd.to_datetime(["2024-12-31 23:30"]),
            "session_count": [3],
        }
    )
    with pd.ExcelWriter(workbook) as writer:
        metadata.to_excel(writer, sheet_name="metadata", index=False)
        profile.to_excel(writer, sheet_name="A1", index=False)
        counts.to_excel(writer, sheet_name="A7", index=False)

    series = load_power_series(workbook, "A1")
    assert series.tolist() == [12.0, 15.0]
    assert series.index[-1] == pd.Timestamp("2024-12-31 23:45")
    with pytest.raises(ValueError, match="not a power profile"):
        load_power_series(workbook, "A7")
