"""Acquire and profile the pinned GridCharge raw session records."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from zipfile import ZipFile

import httpx
import numpy as np
import pandas as pd

REPOSITORY = "djordjebatic/GridCharge"
REVISION = "fd70bf347d6cf8596b7e45d9658cb6d3fd55b7a0"
LICENSE = "cc-by-4.0"
USER_AGENT = "EVOS-ML-Engine/0.1 (public dataset acquisition)"
REQUIRED_COLUMNS = [
    "Start",
    "Duration",
    "Consumed(kWh)",
    "Paid(gbp)",
    "CP ID",
    "Connector",
]


def _git_blob_sha1(path: Path) -> str:
    size = path.stat().st_size
    digest = hashlib.sha1(usedforsecurity=False)
    digest.update(f"blob {size}\0".encode())
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def acquire_gridcharge_sessions(
    output_dir: Path,
    *,
    revision: str = REVISION,
    max_total_bytes: int = 300_000_000,
) -> tuple[list[Path], dict[str, object]]:
    """Download only raw monthly sessions and verify each immutable Git blob."""
    if not revision or max_total_bytes < 1:
        raise ValueError("A revision and positive download limit are required")
    output_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": USER_AGENT}
    base_url = f"https://huggingface.co/api/datasets/{REPOSITORY}"
    with httpx.Client(timeout=60, headers=headers, follow_redirects=True) as client:
        metadata_response = client.get(base_url)
        metadata_response.raise_for_status()
        metadata = metadata_response.json()
        card_data = metadata.get("cardData") or {}
        source_license = str(card_data.get("license", "")).lower()
        if source_license != LICENSE:
            raise ValueError(
                f"GridCharge license changed or is not verified: {source_license!r}"
            )
        tree_response = client.get(
            f"{base_url}/tree/{revision}/sessions",
            params={"recursive": "true", "expand": "true"},
        )
        tree_response.raise_for_status()
        entries = tree_response.json()
        files = sorted(
            (
                entry
                for entry in entries
                if entry.get("type") == "file"
                and str(entry.get("path", "")).lower().endswith(".csv")
            ),
            key=lambda entry: str(entry["path"]),
        )
        if not files:
            raise ValueError("The pinned GridCharge revision has no session CSV files")
        for entry in files:
            path = PurePosixPath(str(entry["path"]))
            if path.is_absolute() or ".." in path.parts or path.parts[0] != "sessions":
                raise ValueError("GridCharge returned an unsafe session file path")
        total_bytes = sum(int(entry["size"]) for entry in files)
        if total_bytes > max_total_bytes:
            raise ValueError(
                f"GridCharge download exceeds the {max_total_bytes}-byte limit"
            )

        downloaded: list[Path] = []
        manifest_files: list[dict[str, object]] = []
        for entry in files:
            source_path = str(entry["path"])
            destination = output_dir / PurePosixPath(source_path).name
            expected_oid = str(entry["oid"])
            if (
                not destination.is_file()
                or destination.stat().st_size != int(entry["size"])
                or _git_blob_sha1(destination) != expected_oid
            ):
                url_path = quote(source_path, safe="/")
                download_url = (
                    f"https://huggingface.co/datasets/{REPOSITORY}/resolve/"
                    f"{revision}/{url_path}"
                )
                temporary = destination.with_suffix(destination.suffix + ".part")
                try:
                    with client.stream("GET", download_url) as response:
                        response.raise_for_status()
                        with temporary.open("wb") as target:
                            for chunk in response.iter_bytes(1024 * 1024):
                                target.write(chunk)
                    if (
                        temporary.stat().st_size != int(entry["size"])
                        or _git_blob_sha1(temporary) != expected_oid
                    ):
                        raise ValueError(
                            f"GridCharge checksum mismatch for {source_path!r}"
                        )
                    temporary.replace(destination)
                    status = "downloaded_verified"
                finally:
                    temporary.unlink(missing_ok=True)
            else:
                status = "cached_checksum_verified"
            downloaded.append(destination)
            manifest_files.append(
                {
                    "name": destination.name,
                    "path": source_path,
                    "size_bytes": int(entry["size"]),
                    "source_oid": expected_oid,
                    "verified_git_blob_sha1": _git_blob_sha1(destination),
                    "status": status,
                }
            )

    manifest: dict[str, object] = {
        "dataset": "GridCharge",
        "repository": f"https://huggingface.co/datasets/{REPOSITORY}",
        "revision": revision,
        "license": source_license,
        "downloaded_scope": "raw sessions/*.csv only",
        "file_count": len(downloaded),
        "total_bytes": total_bytes,
        "files": manifest_files,
        "acquired_at_utc": datetime.now(UTC).isoformat(),
    }
    (output_dir / "acquisition.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return downloaded, manifest


def build_gridcharge_daily_targets(
    session_files: list[Path], *, revision: str = REVISION
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Deduplicate exact session rows and aggregate reported energy by start date."""
    if not session_files:
        raise ValueError("At least one GridCharge session CSV is required")
    files = sorted(session_files)
    hashes_by_file: list[np.ndarray] = []
    all_dates: set[datetime.date] = set()
    connector_ids: set[str] = set()
    row_count = 0
    missing_value_counts = dict.fromkeys(REQUIRED_COLUMNS, 0)
    invalid_timestamps = 0
    invalid_energy = 0
    negative_energy = 0
    source_start: pd.Timestamp | None = None
    source_end: pd.Timestamp | None = None

    for path in files:
        raw = pd.read_csv(path, dtype="string")
        missing_columns = set(REQUIRED_COLUMNS) - set(raw.columns)
        if missing_columns:
            raise ValueError(
                f"{path.name} is missing columns: {sorted(missing_columns)}"
            )
        raw = raw[REQUIRED_COLUMNS]
        row_count += len(raw)
        for column in REQUIRED_COLUMNS:
            missing_value_counts[column] += int(raw[column].isna().sum())
        timestamps = pd.to_datetime(
            raw["Start"].str.strip(),
            format="%Y-%m-%d %H:%M:%S",
            errors="coerce",
        )
        energy = pd.to_numeric(raw["Consumed(kWh)"], errors="coerce")
        invalid_timestamps += int(timestamps.isna().sum())
        invalid_energy += int(energy.isna().sum())
        negative_energy += int(energy.lt(0).sum())
        valid_timestamps = timestamps.dropna()
        if not valid_timestamps.empty:
            date_values = valid_timestamps.dt.date
            all_dates.update(date_values)
            chunk_start, chunk_end = valid_timestamps.min(), valid_timestamps.max()
            source_start = (
                chunk_start if source_start is None else min(source_start, chunk_start)
            )
            source_end = chunk_end if source_end is None else max(source_end, chunk_end)
        connector_ids.update(str(value) for value in raw["CP ID"].dropna().unique())
        hashes_by_file.append(
            pd.util.hash_pandas_object(raw, index=False).to_numpy(dtype=np.uint64)
        )

    if invalid_timestamps or invalid_energy or negative_energy:
        raise ValueError(
            "GridCharge contains invalid target rows: "
            f"{invalid_timestamps} timestamps, {invalid_energy} energy values, "
            f"{negative_energy} negative energy values"
        )
    if row_count == 0 or source_start is None or source_end is None:
        raise ValueError("GridCharge contains no readable session rows")

    unique_hashes, hash_counts = np.unique(
        np.concatenate(hashes_by_file), return_counts=True
    )
    duplicate_hashes = unique_hashes[hash_counts > 1]
    exact_rows_by_hash: dict[int, set[tuple[object, ...]]] = {}
    seen_duplicate_rows = 0
    daily_totals: dict[datetime.date, list[float]] = {}
    for path, hashes in zip(files, hashes_by_file, strict=True):
        raw = pd.read_csv(path, dtype="string")[REQUIRED_COLUMNS]
        duplicate_positions = np.flatnonzero(np.isin(hashes, duplicate_hashes))
        keep = np.ones(len(raw), dtype=bool)
        if len(duplicate_positions):
            candidate_rows = raw.iloc[duplicate_positions]
            for position, row in zip(
                duplicate_positions,
                candidate_rows.itertuples(index=False, name=None),
                strict=True,
            ):
                hash_value = int(hashes[position])
                exact_row = tuple(None if pd.isna(value) else str(value) for value in row)
                known_rows = exact_rows_by_hash.setdefault(hash_value, set())
                if exact_row in known_rows:
                    keep[position] = False
                    seen_duplicate_rows += 1
                else:
                    known_rows.add(exact_row)

        selected = raw.loc[keep]
        timestamps = pd.to_datetime(
            selected["Start"].str.strip(),
            format="%Y-%m-%d %H:%M:%S",
            errors="coerce",
        )
        energy = pd.to_numeric(selected["Consumed(kWh)"], errors="coerce")
        grouped = pd.DataFrame(
            {"date": timestamps.dt.date, "energy_kwh": energy}
        ).groupby("date", sort=True)["energy_kwh"].agg(["size", "sum"])
        for date, aggregate in grouped.iterrows():
            totals = daily_totals.setdefault(date, [0.0, 0.0])
            totals[0] += float(aggregate["size"])
            totals[1] += float(aggregate["sum"])

    if seen_duplicate_rows != row_count - len(unique_hashes):
        raise RuntimeError("GridCharge exact-row deduplication count is inconsistent")
    targets = pd.DataFrame.from_dict(
        daily_totals,
        orient="index",
        columns=["session_count", "session_start_energy_kwh"],
    ).sort_index()
    targets.index = pd.DatetimeIndex(targets.index, name="date")
    targets["session_count"] = targets["session_count"].astype(int)
    targets["session_start_energy_kwh"] = targets["session_start_energy_kwh"].astype(
        float
    )
    expected_dates = pd.date_range(source_start.normalize(), source_end.normalize())
    missing_dates = [
        date.date().isoformat()
        for date in expected_dates
        if date.date() not in all_dates
    ]
    report: dict[str, object] = {
        "source": "GridCharge",
        "repository": f"https://huggingface.co/datasets/{REPOSITORY}",
        "revision": revision,
        "license": LICENSE,
        "source_rows": row_count,
        "exact_duplicate_rows_removed": seen_duplicate_rows,
        "deduplicated_rows": row_count - seen_duplicate_rows,
        "source_start": source_start.isoformat(),
        "source_end": source_end.isoformat(),
        "source_cp_id_count": len(connector_ids),
        "source_dates_with_rows": len(all_dates),
        "source_missing_calendar_dates": missing_dates,
        "source_missing_calendar_date_count": len(missing_dates),
        "missing_values_by_column": missing_value_counts,
        "invalid_timestamps": invalid_timestamps,
        "invalid_energy_values": invalid_energy,
        "negative_energy_values": negative_energy,
        "daily_target_rows": int(len(targets)),
        "daily_target_start": targets.index.min().date().isoformat(),
        "daily_target_end": targets.index.max().date().isoformat(),
        "timezone": "naive source timestamps; source timezone undocumented",
        "energy_source_field": "Consumed(kWh)",
        "energy_interpretation": (
            "reported session energy assigned to the calendar date on which the "
            "session starts; not interval-delivered energy or station power"
        ),
        "daily_targets": {
            "session_count": {
                "unit": "recorded sessions started per calendar day",
                "column": "session_count",
            },
            "session_start_energy_kwh": {
                "unit": "reported session kWh assigned to start date",
                "column": "session_start_energy_kwh",
            },
        },
        "derived_processed_time_series_used": False,
    }
    return targets, report


def compare_gridcharge_scotland_sample(
    session_files: list[Path], scotland_archive: Path
) -> dict[str, object]:
    """Compare a reproducible sample of GridCharge events to the older CPS archive."""
    sample_keys: set[tuple[str, str, str]] = set()
    for path in sorted(session_files):
        frame = pd.read_csv(
            path,
            usecols=["CP ID", "Start", "Consumed(kWh)"],
            dtype="string",
        )
        sample = frame.sample(n=min(10, len(frame)), random_state=42)
        sample_keys.update(
            (
                str(cp_id).strip(),
                str(start).strip(),
                str(energy).strip(),
            )
            for cp_id, start, energy in zip(
                sample["CP ID"],
                sample["Start"],
                sample["Consumed(kWh)"],
                strict=True,
            )
        )
    if not sample_keys:
        raise ValueError("No GridCharge records are available for overlap sampling")

    matches: set[tuple[str, str, str]] = set()
    required = ["CPID", "Start", "Time", "Consumed(kWh)"]
    with ZipFile(scotland_archive) as archive:
        csv_member = next(
            (name for name in archive.namelist() if name.endswith(".csv")), None
        )
        if csv_member is None:
            raise ValueError("The reference Scotland archive contains no CSV")
        with archive.open(csv_member) as stream:
            for chunk in pd.read_csv(
                stream,
                usecols=required,
                dtype="string",
                chunksize=200_000,
            ):
                timestamps = (
                    chunk["Start"].str.strip()
                    + " "
                    + chunk["Time"].str.strip()
                )
                for key in zip(
                    chunk["CPID"].str.strip(),
                    timestamps,
                    chunk["Consumed(kWh)"].str.strip(),
                    strict=True,
                ):
                    if key in sample_keys:
                        matches.add(key)
                if len(matches) == len(sample_keys):
                    break
    return {
        "sample_event_keys": len(sample_keys),
        "exact_matching_event_keys": len(matches),
        "match_percent": round(len(matches) / len(sample_keys) * 100, 2),
        "reference_source": "ChargePlaceScotland Zenodo 19645933",
        "key_fields": ["CPID", "Start timestamp", "Consumed(kWh)"],
        "sampling_method": (
            "Ten deterministic random_state=42 records sampled from each raw "
            "monthly GridCharge CSV."
        ),
        "interpretation": (
            "This sample demonstrates shared source events, but is not a "
            "whole-file identity test. The releases were trained and reported "
            "separately rather than treated as independent combined data."
        ),
    }
