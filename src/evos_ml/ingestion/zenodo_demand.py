"""Acquire and profile the separate Zenodo 18727698 session-data release."""

from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import BadZipFile, ZipFile

import httpx
import pandas as pd

RECORD_ID = 18727698
DOI = "10.5281/zenodo.18727698"
RECORD_API = f"https://zenodo.org/api/records/{RECORD_ID}"
LICENSE = "cc-by-4.0"
USER_AGENT = "EVOS-ML-Engine/0.1 (public dataset acquisition)"
EXPECTED_MASTER_MEMBER = "Master file scotland dataset/master.csv"
EXPECTED_GLASGOW_MEMBER = "glasgow datasets/df_final_modeling.csv"
SELECTED_FILES = {
    "glasgow datasets.zip",
    "Meteo dataset.zip",
    "infos_cpids.zip",
    "Master file scotland dataset.zip",
}


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_zip(path: Path, expected_members: set[str]) -> list[dict[str, Any]]:
    try:
        with ZipFile(path) as archive:
            members = []
            for info in archive.infolist():
                member_path = PurePosixPath(info.filename)
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(f"Unsafe archive member: {info.filename!r}")
                members.append(
                    {
                        "name": info.filename,
                        "size_bytes": info.file_size,
                        "compressed_bytes": info.compress_size,
                    }
                )
            member_names = {str(item["name"]) for item in members}
            if not expected_members.issubset(member_names):
                raise ValueError(
                    f"Archive is missing expected members: "
                    f"{sorted(expected_members - member_names)}"
                )
            return members
    except BadZipFile as error:
        raise ValueError(f"Invalid Zenodo ZIP archive: {path.name}") from error


def _scotland_overlap_sample(
    reference_archive: Path, current_archive: Path, sample_size: int
) -> dict[str, Any]:
    reference_keys: set[tuple[str, str, str, str]] = set()
    with ZipFile(reference_archive) as archive:
        member = next(
            (name for name in archive.namelist() if name.endswith(".csv")), None
        )
        if member is None:
            raise ValueError("Reference Scotland archive has no CSV member")
        with archive.open(member) as stream:
            for chunk in pd.read_csv(
                stream,
                usecols=["CPID", "Start", "Time", "Consumed(kWh)"],
                dtype="string",
                chunksize=sample_size,
            ):
                for key in zip(
                    chunk["CPID"].str.strip(),
                    chunk["Start"].str.strip(),
                    chunk["Time"].str.strip(),
                    chunk["Consumed(kWh)"].str.strip(),
                ):
                    reference_keys.add(tuple(str(value) for value in key))
                    if len(reference_keys) >= sample_size:
                        break
                if len(reference_keys) >= sample_size:
                    break
    if not reference_keys:
        raise ValueError("Reference Scotland archive contains no session keys")

    matches: set[tuple[str, str, str, str]] = set()
    with ZipFile(current_archive) as archive:
        if EXPECTED_MASTER_MEMBER not in archive.namelist():
            raise ValueError("Zenodo master archive has no expected CSV member")
        with archive.open(EXPECTED_MASTER_MEMBER) as stream:
            for chunk in pd.read_csv(
                stream,
                usecols=["CPID", "Start", "Time", "Consumed(kWh)"],
                dtype="string",
                chunksize=200_000,
            ):
                time_of_day = pd.to_datetime(
                    chunk["Time"], errors="coerce"
                ).dt.strftime("%H:%M:%S")
                for key in zip(
                    chunk["CPID"].str.strip(),
                    chunk["Start"].str.strip(),
                    time_of_day,
                    chunk["Consumed(kWh)"].str.strip(),
                ):
                    normalized = tuple(str(value) for value in key)
                    if normalized in reference_keys:
                        matches.add(normalized)
                if len(matches) == len(reference_keys):
                    break
    return {
        "reference_archive_sample_size": len(reference_keys),
        "exact_matching_event_keys": len(matches),
        "sample_match_percent": round(len(matches) / len(reference_keys) * 100, 2),
        "key_fields": ["CPID", "Start", "Time", "Consumed(kWh)"],
        "time_normalization": (
            "Zenodo's Time is serialized with a 1900-01-01 date; only HH:MM:SS "
            "was compared."
        ),
        "interpretation": (
            "A reproducible leading-row sample shows shared events. It is not a "
            "whole-file identity test, but it is sufficient reason not to combine "
            "the releases as independent records."
        ),
    }


def acquire_zenodo_18727698(
    output_dir: Path,
    *,
    max_total_bytes: int = 150_000_000,
) -> tuple[list[Path], dict[str, Any]]:
    """Fetch all four record files, verifying the publisher's MD5 checksums."""
    if max_total_bytes < 1:
        raise ValueError("The Zenodo download limit must be positive")
    output_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60, headers={"User-Agent": USER_AGENT}) as client:
        response = client.get(RECORD_API)
        response.raise_for_status()
        record = response.json()
        license_id = str(
            record.get("metadata", {}).get("license", {}).get("id", "")
        )
        if license_id.lower() != LICENSE:
            raise ValueError(
                f"Zenodo license changed or is not verified: {license_id!r}"
            )
        files = sorted(
            (
                item
                for item in record.get("files", [])
                if str(item.get("key")) in SELECTED_FILES
            ),
            key=lambda item: str(item["key"]),
        )
        if {str(item["key"]) for item in files} != SELECTED_FILES:
            raise ValueError("Zenodo record is missing one or more selected files")
        total_size = sum(int(item["size"]) for item in files)
        if not files or total_size > max_total_bytes:
            raise ValueError(
                f"Zenodo record exceeds the configured {max_total_bytes}-byte limit"
            )
        paths: list[Path] = []
        file_manifests: list[dict[str, Any]] = []
        for item in files:
            name = str(item["key"])
            if PurePosixPath(name).name != name or name in {"", ".", ".."}:
                raise ValueError(f"Unsafe Zenodo filename: {name!r}")
            checksum = str(item.get("checksum", ""))
            if not checksum.startswith("md5:"):
                raise ValueError(f"Zenodo file {name!r} has no MD5 checksum")
            expected_md5 = checksum.removeprefix("md5:")
            destination = output_dir / name
            if not destination.is_file() or _md5(destination) != expected_md5:
                temporary_path: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(
                        dir=output_dir, delete=False
                    ) as temporary:
                        temporary_path = Path(temporary.name)
                        digest = hashlib.md5(usedforsecurity=False)
                        with client.stream("GET", item["links"]["content"]) as stream:
                            stream.raise_for_status()
                            for chunk in stream.iter_bytes(1024 * 1024):
                                temporary.write(chunk)
                                digest.update(chunk)
                    if digest.hexdigest() != expected_md5:
                        raise ValueError(
                            f"Zenodo checksum mismatch for {name!r}"
                        )
                    temporary_path.replace(destination)
                    status = "downloaded_checksum_verified"
                finally:
                    if temporary_path is not None:
                        temporary_path.unlink(missing_ok=True)
            else:
                status = "cached_checksum_verified"
            paths.append(destination)
            file_manifests.append(
                {
                    "name": name,
                    "size_bytes": int(item["size"]),
                    "checksum": checksum,
                    "verified_md5": _md5(destination),
                    "status": status,
                    "members": _validate_zip(
                        destination,
                        (
                            {EXPECTED_MASTER_MEMBER}
                            if name == "Master file scotland dataset.zip"
                            else {EXPECTED_GLASGOW_MEMBER}
                            if name == "glasgow datasets.zip"
                            else set()
                        ),
                    ),
                }
            )
    manifest: dict[str, Any] = {
        "dataset": str(record.get("metadata", {}).get("title", "")),
        "record_id": RECORD_ID,
        "doi": DOI,
        "record_url": f"https://zenodo.org/records/{RECORD_ID}",
        "license": license_id,
        "files": file_manifests,
        "acquired_at_utc": datetime.now(UTC).isoformat(),
    }
    (output_dir / "acquisition.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return paths, manifest


def profile_zenodo_18727698(
    master_archive: Path,
    glasgow_archive: Path,
    *,
    chunksize: int = 200_000,
    overlap_reference_archive: Path | None = None,
) -> dict[str, Any]:
    """Stream-profile the master records and inspect the derived Glasgow table."""
    if chunksize < 1:
        raise ValueError("chunksize must be positive")
    required = {"Date", "CPID", "Consumed(kWh)"}
    row_count = 0
    reported_energy_kwh = 0.0
    cpids: set[str] = set()
    dates: set[datetime.date] = set()
    invalid_dates = 0
    invalid_energy = 0
    negative_energy = 0
    first_date: pd.Timestamp | None = None
    last_date: pd.Timestamp | None = None
    with ZipFile(master_archive) as archive:
        if EXPECTED_MASTER_MEMBER not in archive.namelist():
            raise ValueError("Zenodo master archive has no expected CSV member")
        with archive.open(EXPECTED_MASTER_MEMBER) as stream:
            for chunk in pd.read_csv(
                stream,
                usecols=lambda column: column in required,
                dtype={"Date": "string", "CPID": "string"},
                chunksize=chunksize,
            ):
                if required - set(chunk.columns):
                    raise ValueError("Zenodo master CSV is missing required columns")
                row_count += len(chunk)
                timestamps = pd.to_datetime(
                    chunk["Date"].astype("string").str.strip(),
                    format="%Y-%m-%d",
                    errors="coerce",
                )
                energy = pd.to_numeric(chunk["Consumed(kWh)"], errors="coerce")
                invalid_dates += int(timestamps.isna().sum())
                invalid_energy += int(energy.isna().sum())
                negative_energy += int(energy.lt(0).sum())
                valid_dates = timestamps.dropna()
                if not valid_dates.empty:
                    dates.update(value.date() for value in valid_dates.unique())
                    chunk_start, chunk_end = valid_dates.min(), valid_dates.max()
                    first_date = (
                        chunk_start if first_date is None else min(first_date, chunk_start)
                    )
                    last_date = (
                        chunk_end if last_date is None else max(last_date, chunk_end)
                    )
                cpids.update(str(value) for value in chunk["CPID"].dropna().unique())
                valid = timestamps.notna() & energy.notna() & energy.ge(0)
                reported_energy_kwh += float(energy.loc[valid].sum())
    if invalid_dates or invalid_energy or negative_energy:
        raise ValueError(
            "Zenodo master has invalid target rows: "
            f"{invalid_dates} dates, {invalid_energy} energy values, "
            f"{negative_energy} negative energy values"
        )
    if first_date is None or last_date is None:
        raise ValueError("Zenodo master has no valid dates")
    expected_dates = pd.date_range(first_date, last_date, freq="D")
    missing_master_dates = [
        date.date().isoformat() for date in expected_dates if date.date() not in dates
    ]

    with ZipFile(glasgow_archive) as archive:
        if EXPECTED_GLASGOW_MEMBER not in archive.namelist():
            raise ValueError("Zenodo Glasgow archive has no expected modeling CSV")
        with archive.open(EXPECTED_GLASGOW_MEMBER) as stream:
            glasgow = pd.read_csv(stream)
    required_glasgow = {"CPID", "Date", "daily_sessions"}
    if required_glasgow - set(glasgow.columns):
        raise ValueError("Zenodo Glasgow model table is missing required columns")
    glasgow_dates = pd.to_datetime(
        glasgow["Date"], format="%Y-%m-%d", errors="coerce"
    )
    if glasgow_dates.isna().any():
        raise ValueError("Zenodo Glasgow modeling table contains invalid dates")
    duplicate_cpid_dates = int(glasgow.duplicated(["CPID", "Date"]).sum())
    glasgow_unique_dates = pd.DatetimeIndex(glasgow_dates.unique()).sort_values()
    expected_glasgow_dates = pd.date_range(
        glasgow_unique_dates.min(), glasgow_unique_dates.max(), freq="D"
    )
    missing_glasgow_dates = [
        date.date().isoformat()
        for date in expected_glasgow_dates
        if date not in glasgow_unique_dates
    ]
    overlap_sample = (
        _scotland_overlap_sample(
            overlap_reference_archive, master_archive, sample_size=500
        )
        if overlap_reference_archive is not None
        else None
    )
    return {
        "source": "Zenodo 18727698",
        "doi": DOI,
        "license": LICENSE,
        "master": {
            "member": EXPECTED_MASTER_MEMBER,
            "rows": row_count,
            "distinct_cpids": len(cpids),
            "start_date": first_date.date().isoformat(),
            "end_date": last_date.date().isoformat(),
            "observed_dates": len(dates),
            "missing_calendar_dates": missing_master_dates,
            "missing_calendar_date_count": len(missing_master_dates),
            "reported_energy_kwh": round(reported_energy_kwh, 2),
            "invalid_dates": invalid_dates,
            "invalid_energy": invalid_energy,
            "negative_energy": negative_energy,
        },
        "glasgow_daily_modeling_table": {
            "member": EXPECTED_GLASGOW_MEMBER,
            "rows": int(len(glasgow)),
            "distinct_cpids": int(glasgow["CPID"].nunique()),
            "start_date": glasgow_unique_dates.min().date().isoformat(),
            "end_date": glasgow_unique_dates.max().date().isoformat(),
            "observed_dates": int(len(glasgow_unique_dates)),
            "missing_calendar_dates": missing_glasgow_dates,
            "cpid_date_duplicates": duplicate_cpid_dates,
            "target_column": "daily_sessions",
            "weather_fields": [
                column
                for column in glasgow.columns
                if column.startswith(("temp_", "humidity_", "wind_", "feels_like"))
            ],
            "weather_predictor_limit": (
                "Observed daily weather is not necessarily known at forecast issue "
                "time and is not included in the session-energy experiments."
            ),
        },
        "source_overlap_note": (
            "This is a separate release of Scotland session data with substantially "
            "overlapping dates and source population. Do not combine it with the "
            "ChargePlaceScotland archive as independent training records."
        ),
        "source_overlap_sample": overlap_sample,
        "modeling_decision": (
            "Profiled and retained as a distinct source; no new model is trained "
            "from this release because of overlap with the existing Scotland source."
        ),
    }
