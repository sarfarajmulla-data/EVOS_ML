"""Acquire and inspect the public IEEE-associated EV transactions dataset."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

from evos_ml.ingestion.figshare import (
    discover_figshare_article,
    download_figshare_file,
)

CATALOGUE_URL = (
    "https://ieee-pes-data-sharing.org/datasets/detail/"
    "c903145b-3ba7-4fd3-ac1b-7727abf79e73"
)
FIGSHARE_ARTICLE_ID = 22495141
FIGSHARE_ARTICLE_VERSION = 1
DOI = "10.6084/m9.figshare.22495141.v1"
TRANSACTIONS_FILE = "ChargingRecords.csv"
CODE_FILE = "Code.zip"
REQUIRED_COLUMNS = [
    "UserID",
    "ChargerID",
    "ChargerCompany",
    "Location",
    "ChargerType",
    "StartDay",
    "StartTime",
    "EndDay",
    "EndTime",
    "StartDatetime",
    "EndDatetime",
    "Duration",
    "Demand",
]


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)


def inspect_ieee_catalogue() -> dict[str, Any]:
    request = Request(CATALOGUE_URL, headers={"User-Agent": "EVOS-ML-Engine/0.1"})
    with urlopen(request, timeout=30) as response:
        body = response.read().decode("utf-8", errors="replace")
    title_match = re.search(r"<title>(.*?)</title>", body, flags=re.IGNORECASE | re.DOTALL)
    title = re.sub(r"\s+", " ", title_match.group(1)).strip() if title_match else None
    parser = _LinkParser()
    parser.feed(body)
    files = [
        href
        for href in parser.links
        if re.search(r"\.(csv|zip|xlsx|parquet)(?:$|[?#])", href, re.IGNORECASE)
    ]
    return {
        "source": "IEEE PES Data Sharing",
        "catalogue_url": CATALOGUE_URL,
        "catalogue_reachable": True,
        "title": title,
        "direct_data_file_links": files,
        "data_file_access": (
            "direct_link_available" if files else "not_exposed_by_catalogue_page"
        ),
        "verified_catalogue_metadata": {
            "format": "csv",
            "license": "CC BY 4.0",
            "access": "Public",
            "claimed_session_count": 72856,
            "catalogue_user_count": 2238,
            "charger_count": 2119,
        },
        "limitation": (
            None
            if files
            else "The public catalogue page exposes no direct file link. The dataset "
            "was independently located on its associated public Figshare record."
        ),
    }


def acquire_ieee_transactions(output_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Fetch the Figshare record and checksum-verify its CSV and companion code."""
    output_dir.mkdir(parents=True, exist_ok=True)
    article = discover_figshare_article(
        FIGSHARE_ARTICLE_ID, FIGSHARE_ARTICLE_VERSION
    )
    files = {str(item["name"]): item for item in article["files"]}
    missing = {TRANSACTIONS_FILE, CODE_FILE} - set(files)
    if missing:
        raise ValueError(f"IEEE Figshare article is missing files: {sorted(missing)}")
    csv_path, csv_manifest = download_figshare_file(
        FIGSHARE_ARTICLE_ID, files[TRANSACTIONS_FILE], output_dir
    )
    code_path, code_manifest = download_figshare_file(
        FIGSHARE_ARTICLE_ID, files[CODE_FILE], output_dir
    )
    manifest: dict[str, Any] = {
        "dataset": str(article["title"]),
        "doi": DOI,
        "article_id": FIGSHARE_ARTICLE_ID,
        "article_version": article.get("version"),
        "article_url": article.get("url"),
        "catalogue_url": CATALOGUE_URL,
        "catalogue_license": "CC BY 4.0",
        "figshare_api_license": article.get("license"),
        "license_note": (
            "The IEEE catalogue states CC BY 4.0; the Figshare API license field "
            "is empty. Review publisher terms before redistribution."
        ),
        "files": [csv_manifest, code_manifest],
        "acquired_at_utc": datetime.now(UTC).isoformat(),
    }
    (output_dir / "acquisition.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return csv_path, code_path, manifest


def build_ieee_daily_targets(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Profile source rows and aggregate valid reported session kWh by start date."""
    data = pd.read_csv(csv_path)
    missing_columns = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing_columns:
        raise ValueError(f"IEEE CSV is missing columns: {sorted(missing_columns)}")
    data = data[REQUIRED_COLUMNS]
    missing_values = {
        str(column): int(count)
        for column, count in data.isna().sum().items()
    }
    exact_duplicate_rows = int(data.duplicated(keep="first").sum())
    data = data.drop_duplicates(keep="first").copy()

    start = pd.to_datetime(
        data["StartDay"].astype("string").str.strip()
        + " "
        + data["StartTime"].astype("string").str.strip(),
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce",
    )
    end = pd.to_datetime(
        data["EndDay"].astype("string").str.strip()
        + " "
        + data["EndTime"].astype("string").str.strip(),
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce",
    )
    energy = pd.to_numeric(data["Demand"], errors="coerce")
    invalid_start = int(start.isna().sum())
    invalid_end = int(end.isna().sum())
    invalid_energy = int(energy.isna().sum())
    negative_energy = int(energy.lt(0).sum())
    valid_times = start.notna() & end.notna()
    intervals_before_start = int((valid_times & end.lt(start)).sum())
    zero_duration_intervals = int((valid_times & end.eq(start)).sum())
    nonpositive_intervals = intervals_before_start + zero_duration_intervals
    equal_minute_fields = (
        data["StartDatetime"].astype("string").str.strip()
        == data["EndDatetime"].astype("string").str.strip()
    )
    equal_minute_positive_seconds = int(
        (equal_minute_fields & start.notna() & end.gt(start)).sum()
    )
    valid = (
        start.notna()
        & end.notna()
        & end.gt(start)
        & energy.notna()
        & energy.ge(0)
    )
    selected = pd.DataFrame(
        {
            "start_date": start.loc[valid].dt.normalize(),
            "session_energy_kwh": energy.loc[valid].astype(float),
        }
    )
    daily = selected.groupby("start_date", sort=True).agg(
        session_count=("session_energy_kwh", "size"),
        session_start_energy_kwh=("session_energy_kwh", "sum"),
    )
    daily.index = pd.DatetimeIndex(daily.index, name="date")
    daily["session_count"] = daily["session_count"].astype(int)
    if daily.empty:
        raise ValueError("IEEE source has no valid session-start energy rows")
    source_dates = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    missing_dates = [
        date.date().isoformat()
        for date in source_dates
        if date not in daily.index
    ]
    report: dict[str, Any] = {
        "source": "IEEE-associated EV charging transaction dataset",
        "doi": DOI,
        "catalogue_url": CATALOGUE_URL,
        "source_rows": int(len(data) + exact_duplicate_rows),
        "exact_duplicate_rows_removed": exact_duplicate_rows,
        "valid_rows_used": int(valid.sum()),
        "invalid_start_timestamps": invalid_start,
        "invalid_end_timestamps": invalid_end,
        "nonpositive_intervals_excluded": nonpositive_intervals,
        "end_before_start_intervals_excluded": intervals_before_start,
        "zero_duration_intervals_excluded": zero_duration_intervals,
        "equal_minute_precision_intervals": int(equal_minute_fields.sum()),
        "equal_minute_but_positive_full_second_intervals_kept": (
            equal_minute_positive_seconds
        ),
        "invalid_energy_values": invalid_energy,
        "negative_energy_values": negative_energy,
        "missing_values_by_column": missing_values,
        "distinct_chargers": int(data["ChargerID"].nunique()),
        "distinct_locations": int(data["Location"].nunique()),
        "start_date": start.min().date().isoformat(),
        "end_date": start.max().date().isoformat(),
        "valid_target_start_date": daily.index.min().date().isoformat(),
        "valid_target_end_date": daily.index.max().date().isoformat(),
        "observed_daily_target_rows": int(len(daily)),
        "missing_calendar_dates_after_filtering": missing_dates,
        "demand_field": "Demand",
        "target_definition": (
            "sum of reported session Demand values for valid sessions grouped by "
            "the source StartDay"
        ),
        "target_unit": "kWh associated with sessions starting per calendar day",
        "geographic_scope": (
            "The CSV does not provide a reliable city or region field; the "
            "experiment is identified by its dataset/network, not generalized "
            "geographic coverage."
        ),
        "interpretation_limit": (
            "Demand is session energy, not interval-delivered energy, station "
            "power, or a target interchangeable with other dataset experiments."
        ),
    }
    return daily, report
