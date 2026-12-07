"""Acquire the verified Jiaxing charging-transaction Figshare record."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pandas as pd

from evos_ml.ingestion.figshare import (
    discover_figshare_article,
    download_figshare_file,
)

ARTICLE_ID = 28182251
ARTICLE_VERSION = 3
PAPER_DOI = "10.1038/s41597-025-04982-1"
CHARGING_CSV = "Dataset/Charging_Data.csv"


def profile_jiaxing_archive(path: Path, chunksize: int = 50_000) -> dict[str, Any]:
    """Profile source transaction data in bounded chunks without extracting it."""
    required = {
        "Charging Post ID",
        "Start Time",
        "End Time",
        "Transaction power/kwh",
    }
    row_count = 0
    missing_required = {name: 0 for name in required}
    invalid_timestamp = 0
    invalid_interval = 0
    negative_energy = 0
    stations: set[str] = set()
    districts: set[str] = set()
    location_categories: set[str] = set()
    start_min = None
    end_max = None
    with ZipFile(path) as archive:
        with archive.open(CHARGING_CSV) as stream:
            for chunk in pd.read_csv(
                stream, encoding="gb18030", chunksize=chunksize
            ):
                if row_count == 0:
                    missing_columns = required - set(chunk.columns)
                    if missing_columns:
                        raise ValueError(
                            f"Jiaxing CSV missing required columns: {sorted(missing_columns)}"
                        )
                row_count += len(chunk)
                for name in required:
                    missing_required[name] += int(chunk[name].isna().sum())
                starts = pd.to_datetime(chunk["Start Time"], errors="coerce")
                ends = pd.to_datetime(chunk["End Time"], errors="coerce")
                energy = pd.to_numeric(
                    chunk["Transaction power/kwh"], errors="coerce"
                )
                invalid_timestamp += int((starts.isna() | ends.isna()).sum())
                invalid_interval += int(
                    ((ends <= starts) & starts.notna() & ends.notna()).sum()
                )
                negative_energy += int((energy < 0).sum())
                if starts.notna().any():
                    chunk_min = starts.min()
                    start_min = chunk_min if start_min is None else min(start_min, chunk_min)
                if ends.notna().any():
                    chunk_max = ends.max()
                    end_max = chunk_max if end_max is None else max(end_max, chunk_max)
                stations.update(
                    str(item)
                    for item in chunk["Charging Post ID"].dropna().unique()
                )
                if "District Name" in chunk:
                    districts.update(
                        str(item) for item in chunk["District Name"].dropna().unique()
                    )
                if "Location Information" in chunk:
                    location_categories.update(
                        str(item).strip()
                        for item in chunk["Location Information"].dropna().unique()
                    )
    return {
        "file_name": CHARGING_CSV,
        "encoding": "GB18030 (read-only decode; archive bytes are preserved)",
        "row_count": row_count,
        "columns": sorted(required),
        "missing_required_values": missing_required,
        "invalid_start_or_end_timestamp": invalid_timestamp,
        "end_not_after_start": invalid_interval,
        "negative_energy": negative_energy,
        "charging_post_count": len(stations),
        "location_information_value_count": len(location_categories),
        "location_information_values": sorted(location_categories),
        "station_ids": sorted(stations),
        "districts": sorted(districts),
        "coverage_start": start_min.isoformat() if start_min is not None else None,
        "coverage_end": end_max.isoformat() if end_max is not None else None,
        "energy_column_unit": "kWh (source field name)",
        "forecasting_target_limitation": (
            "Session kWh and duration can estimate session-average kW, but not "
            "measured 15-minute station load. No station-load forecast is trained "
            "from this table."
        ),
    }


def build_jiaxing_post_start_energy_series(
    path: Path,
    post_id: str = "77",
    chunksize: int = 50_000,
) -> tuple[pd.Series, dict[str, Any]]:
    """Aggregate session kWh by session-start bin for one source post ID.

    The result is session-start energy per bin, not energy delivered within the
    bin and not measured station power.
    """
    energy_by_bin: dict[pd.Timestamp, float] = defaultdict(float)
    first_timestamp = None
    last_timestamp = None
    selected_rows = 0
    dropped_invalid_rows = 0
    with ZipFile(path) as archive, archive.open(CHARGING_CSV) as stream:
        for chunk in pd.read_csv(stream, encoding="gb18030", chunksize=chunksize):
            starts = pd.to_datetime(chunk["Start Time"], errors="coerce")
            ends = pd.to_datetime(chunk["End Time"], errors="coerce")
            energy = pd.to_numeric(chunk["Transaction power/kwh"], errors="coerce")
            posts = chunk["Charging Post ID"].astype("string")
            is_post = posts == str(post_id)
            valid = starts.notna() & ends.gt(starts) & energy.ge(0)
            selected = is_post & valid
            dropped_invalid_rows += int((is_post & ~valid).sum())
            if not selected.any():
                continue
            times = starts.loc[selected].dt.floor("15min")
            selected_energy = energy.loc[selected]
            grouped = selected_energy.groupby(times).sum()
            for timestamp, amount in grouped.items():
                energy_by_bin[timestamp] += float(amount)
            chunk_first, chunk_last = times.min(), times.max()
            first_timestamp = (
                chunk_first if first_timestamp is None else min(first_timestamp, chunk_first)
            )
            last_timestamp = (
                chunk_last if last_timestamp is None else max(last_timestamp, chunk_last)
            )
            selected_rows += int(selected.sum())

    if not energy_by_bin or first_timestamp is None or last_timestamp is None:
        raise ValueError(f"No valid Jiaxing sessions found for charging post {post_id}")
    index = pd.date_range(first_timestamp, last_timestamp, freq="15min")
    series = pd.Series(energy_by_bin, dtype=float).reindex(index, fill_value=0.0)
    series.name = "session_start_energy_kwh"
    return series, {
        "source": "Jiaxing",
        "source_doi": "10.6084/m9.figshare.28182251.v3",
        "paper_doi": PAPER_DOI,
        "charging_post_id": str(post_id),
        "target_definition": (
            "sum of session kWh for sessions that start in each 15-minute bin"
        ),
        "unit": "kWh associated with session starts per 15-minute bin",
        "row_count_used": selected_rows,
        "invalid_rows_for_post_excluded": dropped_invalid_rows,
        "series_start": series.index.min().isoformat(),
        "series_end": series.index.max().isoformat(),
        "series_bins": int(len(series)),
        "zero_bins": int((series == 0).sum()),
        "not_a_station_load": (
            "Session energy is assigned by session start time. It is not the energy "
            "delivered during that interval and cannot be interpreted as measured kW."
        ),
    }


def acquire_jiaxing(output_dir: Path) -> tuple[Path, dict[str, object]]:
    article = discover_figshare_article(ARTICLE_ID, ARTICLE_VERSION)
    record = next(
        (item for item in article["files"] if item["name"] == "Dataset.zip"),
        None,
    )
    if record is None:
        raise ValueError("Jiaxing Figshare record has no Dataset.zip file")
    path, entry = download_figshare_file(ARTICLE_ID, record, output_dir)
    entry.update(
        {
            "dataset_name": "Jiaxing EV charging transactions",
            "paper_doi": PAPER_DOI,
            "doi": article["doi"],
            "article_version": article["version"],
            "license": article.get("license"),
            "source_url": article["url"],
        }
    )
    with ZipFile(path) as archive:
        entry["archive_members"] = [
            {"name": item.filename, "size_bytes": item.file_size}
            for item in archive.infolist()
            if not item.is_dir()
        ]
    entry["profile"] = profile_jiaxing_archive(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "acquisition.json").write_text(
        json.dumps(entry, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return path, entry
