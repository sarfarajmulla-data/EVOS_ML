from zipfile import ZipFile

import pandas as pd

from evos_ml.ingestion.gridcharge import (
    REQUIRED_COLUMNS as GRIDCHARGE_COLUMNS,
)
from evos_ml.ingestion.gridcharge import (
    build_gridcharge_daily_targets,
    compare_gridcharge_scotland_sample,
)
from evos_ml.ingestion.ieee import (
    REQUIRED_COLUMNS as IEEE_COLUMNS,
)
from evos_ml.ingestion.ieee import (
    build_ieee_daily_targets,
)


def _gridcharge_row(start: str, connector_id: str) -> dict[str, str]:
    return {
        "Start": start,
        "Duration": "00:30:00",
        "Consumed(kWh)": "5.5",
        "Paid(gbp)": "1.0",
        "CP ID": connector_id,
        "Connector": "1",
    }


def test_gridcharge_exact_duplicates_are_removed_without_zero_filling(tmp_path):
    duplicate = _gridcharge_row("2024-01-01 10:00:00", "CP-1")
    jan_three = _gridcharge_row("2024-01-03 10:00:00", "CP-2")
    jan_one_later = _gridcharge_row("2024-01-01 11:00:00", "CP-3")
    first = tmp_path / "january-a.csv"
    second = tmp_path / "january-b.csv"
    pd.DataFrame([duplicate, jan_three], columns=GRIDCHARGE_COLUMNS).to_csv(
        first, index=False
    )
    pd.DataFrame([duplicate, jan_one_later], columns=GRIDCHARGE_COLUMNS).to_csv(
        second, index=False
    )

    daily, report = build_gridcharge_daily_targets([first, second])

    assert report["source_rows"] == 4
    assert report["exact_duplicate_rows_removed"] == 1
    assert report["daily_target_rows"] == 2
    assert pd.Timestamp("2024-01-02") not in daily.index
    assert daily.loc["2024-01-01", "session_count"] == 2
    assert daily.loc["2024-01-01", "session_start_energy_kwh"] == 11.0
    assert report["source_missing_calendar_dates"] == ["2024-01-02"]


def test_gridcharge_profile_uses_the_requested_source_revision(tmp_path):
    source = tmp_path / "sessions.csv"
    pd.DataFrame(
        [_gridcharge_row("2024-01-01 10:00:00", "CP-1")],
        columns=GRIDCHARGE_COLUMNS,
    ).to_csv(source, index=False)

    _, report = build_gridcharge_daily_targets([source], revision="test-revision")

    assert report["revision"] == "test-revision"


def test_gridcharge_overlap_check_normalizes_the_scotland_timestamp(tmp_path):
    rows = [
        _gridcharge_row("2024-01-01 10:00:00", "CP-1"),
        _gridcharge_row("2024-01-02 11:00:00", "CP-2"),
    ]
    session_file = tmp_path / "sessions.csv"
    pd.DataFrame(rows, columns=GRIDCHARGE_COLUMNS).to_csv(session_file, index=False)
    reference_csv = pd.DataFrame(
        [
            {
                "CPID": "CP-1",
                "Start": "2024-01-01",
                "Time": "10:00:00",
                "Consumed(kWh)": "5.5",
            }
        ]
    ).to_csv(index=False)
    archive_path = tmp_path / "scotland.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("master.csv", reference_csv)

    report = compare_gridcharge_scotland_sample([session_file], archive_path)

    assert report["sample_event_keys"] == 2
    assert report["exact_matching_event_keys"] == 1
    assert report["match_percent"] == 50.0


def _ieee_row(
    start_time: str,
    end_time: str,
    start_minute: str,
    end_minute: str,
    demand: float,
) -> dict[str, object]:
    return {
        "UserID": 1,
        "ChargerID": 10,
        "ChargerCompany": 1,
        "Location": "hotel",
        "ChargerType": 0,
        "StartDay": "2022-01-01",
        "StartTime": start_time,
        "EndDay": "2022-01-01",
        "EndTime": end_time,
        "StartDatetime": f"2022-01-01 {start_minute}",
        "EndDatetime": f"2022-01-01 {end_minute}",
        "Duration": 1,
        "Demand": demand,
    }


def test_ieee_uses_full_second_times_and_keeps_short_positive_sessions(tmp_path):
    short_positive = _ieee_row("12:00:10", "12:00:50", "12:00", "12:00", 1.0)
    negative = _ieee_row("12:01:10", "12:00:50", "12:01", "12:00", 2.0)
    zero = _ieee_row("12:02:00", "12:02:00", "12:02", "12:02", 3.0)
    source = tmp_path / "ChargingRecords.csv"
    pd.DataFrame(
        [short_positive, short_positive, negative, zero], columns=IEEE_COLUMNS
    ).to_csv(source, index=False)

    daily, report = build_ieee_daily_targets(source)

    assert report["source_rows"] == 4
    assert report["exact_duplicate_rows_removed"] == 1
    assert report["valid_rows_used"] == 1
    assert report["nonpositive_intervals_excluded"] == 2
    assert report["equal_minute_precision_intervals"] == 2
    assert report["equal_minute_but_positive_full_second_intervals_kept"] == 1
    assert daily.iloc[0]["session_start_energy_kwh"] == 1.0
