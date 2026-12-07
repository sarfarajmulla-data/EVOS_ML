"""Acquire and aggregate the licensed ChargePlaceScotland session dataset."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

RECORD_ID = 19645933
RECORD_VERSION = 2
DOI = "10.5281/zenodo.19645933"
DOWNLOAD_URL = (
    "https://zenodo.org/api/records/19645933/files/"
    "Master%20file%20scotland%20dataset.zip/content"
)
FILE_NAME = "master_file_scotland.zip"
EXPECTED_MD5 = "a8346bf6ae9dd1efd76bab11d62fc26f"
CSV_MEMBER = "Master file scotland dataset/master.csv"
USER_AGENT = "EVOS-ML-Engine/0.1 (public dataset acquisition)"
DURATION_PATTERN = re.compile(r"(?:\d+\s+days?,\s*)?\d+:\d{2}:\d{2}\Z")
INTERVAL = pd.Timedelta(minutes=15)


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def acquire_scotland(output_dir: Path) -> tuple[Path, dict[str, object]]:
    """Download the versioned Zenodo archive and verify its published checksum."""
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / FILE_NAME
    if not destination.is_file() or _md5(destination) != EXPECTED_MD5:
        request = Request(DOWNLOAD_URL, headers={"User-Agent": USER_AGENT})
        for attempt in range(3):
            with tempfile.NamedTemporaryFile(dir=output_dir, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                digest = hashlib.md5(usedforsecurity=False)
                try:
                    try:
                        with urlopen(request, timeout=180) as response:
                            while chunk := response.read(1024 * 1024):
                                temporary.write(chunk)
                                digest.update(chunk)
                    except HTTPError as error:
                        if (error.code != 429 and error.code < 500) or attempt == 2:
                            raise
                        time.sleep(2**attempt)
                        continue
                    except (URLError, TimeoutError):
                        if attempt == 2:
                            raise
                        time.sleep(2**attempt)
                        continue

                    actual_md5 = digest.hexdigest()
                    if actual_md5 != EXPECTED_MD5:
                        raise ValueError(
                            "Checksum mismatch for the ChargePlaceScotland archive"
                        )
                    temporary_path.replace(destination)
                    break
                finally:
                    temporary_path.unlink(missing_ok=True)
        else:
            raise RuntimeError("Unable to download the ChargePlaceScotland archive")

    manifest = {
        "dataset_name": "Spatio-Temporal Modelling of Electric Vehicle Charging Demand",
        "doi": DOI,
        "record_id": RECORD_ID,
        "record_version": RECORD_VERSION,
        "article_version": RECORD_VERSION,
        "license": "CC BY 4.0",
        "file_name": FILE_NAME,
        "source_url": DOWNLOAD_URL,
        "expected_md5": EXPECTED_MD5,
        "verified_md5": _md5(destination),
        "acquired_at_utc": datetime.now(UTC).isoformat(),
        "local_path": str(destination),
    }
    (output_dir / "acquisition.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return destination, manifest


def build_scotland_session_start_energy_series(
    archive_path: Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
    chunksize: int = 200_000,
) -> tuple[pd.Series, dict[str, object]]:
    """Aggregate reported session kWh by 15-minute session-start bin.

    Only complete calendar-day windows are accepted. Missing source dates are
    rejected rather than being silently converted to zero-demand observations.
    """
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    if start.tzinfo is not None or end.tzinfo is not None:
        raise ValueError("The source timestamps are timezone-naive")
    if (
        start > end
        or start.minute % 15
        or start.second
        or start.microsecond
        or end.minute % 15
        or end.second
        or end.microsecond
    ):
        raise ValueError("Series bounds must be ordered 15-minute timestamps")
    if chunksize < 1:
        raise ValueError("chunksize must be positive")

    required = {"CPID", "Consumed(kWh)", "Duration", "Start", "Time"}
    rows = 0
    invalid_timestamps = 0
    invalid_energy = 0
    negative_energy = 0
    malformed_durations = 0
    total_reported_energy = 0.0
    station_ids: set[str] = set()
    observed_dates: set[datetime.date] = set()
    session_energy_by_bin: defaultdict[pd.Timestamp, float] = defaultdict(float)
    source_start: pd.Timestamp | None = None
    source_end: pd.Timestamp | None = None

    with ZipFile(archive_path) as archive:
        if CSV_MEMBER not in archive.namelist():
            raise ValueError(f"Dataset archive is missing {CSV_MEMBER!r}")
        with archive.open(CSV_MEMBER) as stream:
            for chunk in pd.read_csv(
                stream,
                usecols=lambda column: column in required,
                dtype={
                    "CPID": "string",
                    "Duration": "string",
                    "Start": "string",
                    "Time": "string",
                },
                chunksize=chunksize,
            ):
                missing_columns = required - set(chunk.columns)
                if missing_columns:
                    raise ValueError(
                        f"Scotland CSV is missing columns: {sorted(missing_columns)}"
                    )

                rows += len(chunk)
                timestamps = pd.to_datetime(
                    chunk["Start"].str.strip() + " " + chunk["Time"].str.strip(),
                    format="%Y-%m-%d %H:%M:%S",
                    errors="coerce",
                )
                energy = pd.to_numeric(chunk["Consumed(kWh)"], errors="coerce")
                invalid_timestamps += int(timestamps.isna().sum())
                invalid_energy += int(energy.isna().sum())
                negative_energy += int((energy < 0).sum())
                malformed_durations += int(
                    (
                        ~chunk["Duration"]
                        .astype("string")
                        .str.strip()
                        .str.fullmatch(DURATION_PATTERN, na=False)
                    ).sum()
                )
                if timestamps.notna().any():
                    chunk_start, chunk_end = timestamps.min(), timestamps.max()
                    source_start = (
                        chunk_start if source_start is None else min(source_start, chunk_start)
                    )
                    source_end = chunk_end if source_end is None else max(source_end, chunk_end)
                    observed_dates.update(
                        item.date() for item in timestamps.dropna().unique()
                    )
                station_ids.update(
                    str(item) for item in chunk["CPID"].dropna().unique()
                )

                valid = timestamps.notna() & energy.notna() & energy.ge(0)
                total_reported_energy += float(energy.loc[valid].sum())
                selected = valid & timestamps.ge(start) & timestamps.le(end)
                if selected.any():
                    bins = timestamps.loc[selected].dt.floor("15min")
                    grouped = energy.loc[selected].groupby(bins).sum()
                    for timestamp, amount in grouped.items():
                        session_energy_by_bin[timestamp] += float(amount)

    if rows == 0 or source_start is None or source_end is None:
        raise ValueError("The Scotland archive contains no readable session rows")
    if invalid_timestamps or invalid_energy or negative_energy:
        raise ValueError(
            "Source contains invalid target rows: "
            f"{invalid_timestamps} timestamps, {invalid_energy} energy values, "
            f"{negative_energy} negative energy values"
        )

    expected_dates = pd.date_range(start.normalize(), end.normalize(), freq="D")
    missing_dates = [
        item.date().isoformat()
        for item in expected_dates
        if item.date() not in observed_dates
    ]
    if missing_dates:
        raise ValueError(
            "Requested period contains calendar dates absent from the source: "
            f"{missing_dates[:5]}"
        )

    index = pd.date_range(start, end, freq=INTERVAL)
    series = pd.Series(session_energy_by_bin, dtype=float).reindex(index, fill_value=0.0)
    series.name = "recorded_session_start_energy_kwh"
    source_calendar_days = (source_end.date() - source_start.date()).days + 1
    return series, {
        "source": "ChargePlaceScotland",
        "source_doi": DOI,
        "license": "CC BY 4.0",
        "source_rows": rows,
        "source_start": source_start.isoformat(),
        "source_end": source_end.isoformat(),
        "source_cpid_count": len(station_ids),
        "source_days_with_rows": len(observed_dates),
        "source_missing_calendar_days": source_calendar_days - len(observed_dates),
        "source_reported_total_kwh": round(total_reported_energy, 2),
        "duration_format_failures_not_used_as_target": malformed_durations,
        "target_definition": (
            "sum of reported session kWh for sessions starting in each "
            "15-minute bin across the included Scotland records"
        ),
        "unit": "kWh associated with session starts per 15-minute bin",
        "series_start": series.index.min().isoformat(),
        "series_end": series.index.max().isoformat(),
        "series_bins": int(len(series)),
        "zero_bins": int((series == 0).sum()),
        "interpretation_limit": (
            "This is recorded session-start energy, not measured energy delivered "
            "during the interval and not station-level kW. A zero bin means no "
            "session starts were recorded in that bin; daily source presence does "
            "not independently verify that every real session was captured."
        ),
    }
