from zipfile import ZipFile

import pandas as pd

from evos_ml.ingestion.jiaxing import (
    build_jiaxing_post_start_energy_series,
    profile_jiaxing_archive,
)


def test_jiaxing_start_energy_series_is_not_interval_load(tmp_path):
    archive = tmp_path / "jiaxing.zip"
    rows = pd.DataFrame(
        {
            "Charging Post ID": [77, 77, 77],
            "Start Time": [
                "2024-01-01 00:01:00",
                "2024-01-01 00:14:00",
                "2024-01-01 00:31:00",
            ],
            "End Time": [
                "2024-01-01 00:10:00",
                "2024-01-01 00:25:00",
                "2024-01-01 00:40:00",
            ],
            "Transaction power/kwh": [2.0, 3.5, 1.0],
        }
    )
    with ZipFile(archive, "w") as bundle:
        bundle.writestr(
            "Dataset/Charging_Data.csv",
            rows.to_csv(index=False).encode("gb18030"),
        )

    series, metadata = build_jiaxing_post_start_energy_series(
        archive, post_id="77", chunksize=2
    )
    assert series.tolist() == [5.5, 0.0, 1.0]
    assert len(series) == 3
    assert metadata["unit"] == "kWh associated with session starts per 15-minute bin"
    assert "not the energy delivered during that interval" in metadata["not_a_station_load"]


def test_jiaxing_profile_separates_posts_from_location_categories(tmp_path):
    archive = tmp_path / "jiaxing-profile.zip"
    rows = pd.DataFrame(
        {
            "Charging Post ID": [77, 78, 77],
            "Start Time": ["2024-01-01 00:01:00"] * 3,
            "End Time": ["2024-01-01 00:10:00"] * 3,
            "Transaction power/kwh": [2.0, 3.5, 1.0],
            "District Name": ["Nanhu", "Nanhu", "Xiuzhou"],
            "Location Information": ["Hotel", "Office", "Hotel"],
        }
    )
    with ZipFile(archive, "w") as bundle:
        bundle.writestr(
            "Dataset/Charging_Data.csv",
            rows.to_csv(index=False).encode("gb18030"),
        )

    profile = profile_jiaxing_archive(archive, chunksize=2)
    assert profile["charging_post_count"] == 2
    assert profile["location_information_value_count"] == 2
    assert profile["location_information_values"] == ["Hotel", "Office"]
    assert profile["districts"] == ["Nanhu", "Xiuzhou"]
