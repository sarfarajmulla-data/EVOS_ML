from zipfile import ZipFile

import pandas as pd
import pytest

from evos_ml.ingestion.scotland import (
    build_scotland_session_start_energy_series,
)


def _write_archive(path, rows):
    with ZipFile(path, "w") as archive:
        archive.writestr(
            "Master file scotland dataset/master.csv",
            rows.to_csv(index=False).encode("utf-8"),
        )


def test_scotland_series_aggregates_energy_by_session_start(tmp_path):
    archive = tmp_path / "scotland.zip"
    _write_archive(
        archive,
        pd.DataFrame(
            {
                "CPID": [101, 102, 101],
                "Consumed(kWh)": [2.0, 3.5, 1.0],
                "Duration": ["00:10:00", "00:20:00", "00:05:00"],
                "Start": ["2024-02-08"] * 3,
                "Time": ["00:01:00", "00:14:00", "00:31:00"],
            }
        ),
    )

    series, metadata = build_scotland_session_start_energy_series(
        archive,
        pd.Timestamp("2024-02-08 00:00:00"),
        pd.Timestamp("2024-02-08 00:45:00"),
        chunksize=2,
    )

    assert series.tolist() == [5.5, 0.0, 1.0, 0.0]
    assert series.name == "recorded_session_start_energy_kwh"
    assert metadata["source_rows"] == 3
    assert metadata["source_cpid_count"] == 2
    assert "not station-level kW" in metadata["interpretation_limit"]


def test_scotland_series_rejects_missing_calendar_dates(tmp_path):
    archive = tmp_path / "scotland-gap.zip"
    _write_archive(
        archive,
        pd.DataFrame(
            {
                "CPID": [101],
                "Consumed(kWh)": [2.0],
                "Duration": ["00:10:00"],
                "Start": ["2024-02-08"],
                "Time": ["00:01:00"],
            }
        ),
    )

    with pytest.raises(ValueError, match="calendar dates absent"):
        build_scotland_session_start_energy_series(
            archive,
            pd.Timestamp("2024-02-08 00:00:00"),
            pd.Timestamp("2024-02-09 00:00:00"),
        )
