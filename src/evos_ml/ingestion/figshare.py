"""Download and verify the MP-EVData station-load workbook."""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ARTICLE_ID = 29882366
ARTICLE_VERSION = 3
ARTICLE_URL = (
    f"https://api.figshare.com/v2/articles/{ARTICLE_ID}/versions/{ARTICLE_VERSION}"
)
PROFILE_FILENAME = "station-level load Profile 15min.xlsx"
DOI = "10.6084/m9.figshare.29882366.v3"
USER_AGENT = "EVOS-ML-Engine/0.1 (public Figshare data acquisition)"


def _read_url(url: str, timeout: int = 60) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read()
        except HTTPError as error:
            if (error.code != 429 and error.code < 500) or attempt == 2:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2**attempt)
    raise RuntimeError(f"Unable to retrieve {url}")


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_figshare_article(article_id: int, version: int | None = None) -> dict[str, object]:
    url = f"https://api.figshare.com/v2/articles/{article_id}"
    if version is not None:
        url += f"/versions/{version}"
    return json.loads(_read_url(url))


def download_figshare_file(
    article_id: int,
    file_record: dict[str, object],
    output_dir: Path,
) -> tuple[Path, dict[str, object]]:
    """Stream a Figshare file to raw storage and verify its publisher checksum."""
    output_dir.mkdir(parents=True, exist_ok=True)
    file_name = Path(str(file_record["name"])).name
    expected_md5 = str(file_record["supplied_md5"])
    destination = output_dir / file_name
    if destination.exists() and _md5(destination) == expected_md5:
        return destination, {
            "article_id": article_id,
            "file_name": file_name,
            "expected_md5": expected_md5,
            "verified_md5": expected_md5,
            "local_path": str(destination),
            "status": "cached_checksum_verified",
            "acquired_at_utc": datetime.now(UTC).isoformat(),
        }

    request = Request(
        str(file_record["download_url"]), headers={"User-Agent": USER_AGENT}
    )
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
                if actual_md5 != expected_md5:
                    raise ValueError(
                        f"Checksum mismatch for Figshare file {file_name!r}"
                    )
                temporary_path.replace(destination)
                break
            finally:
                temporary_path.unlink(missing_ok=True)
    else:
        raise RuntimeError(f"Unable to download Figshare file {file_name!r}")
    return destination, {
        "article_id": article_id,
        "file_name": file_name,
        "expected_md5": expected_md5,
        "verified_md5": actual_md5,
        "local_path": str(destination),
        "status": "downloaded_checksum_verified",
        "acquired_at_utc": datetime.now(UTC).isoformat(),
    }


def acquire_mp_evdata(output_dir: Path) -> tuple[Path, dict[str, object]]:
    """Fetch the Figshare record and checksum-verify its 15-minute workbook."""
    output_dir.mkdir(parents=True, exist_ok=True)
    article = discover_figshare_article(ARTICLE_ID, ARTICLE_VERSION)
    file_record = next(
        (item for item in article["files"] if item["name"] == PROFILE_FILENAME),
        None,
    )
    if file_record is None:
        raise ValueError(f"Figshare article {ARTICLE_ID} has no {PROFILE_FILENAME!r}")

    destination = output_dir / "station-level-load-profile-15min.xlsx"
    expected_md5 = file_record["supplied_md5"]
    if not destination.exists() or _md5(destination) != expected_md5:
        with tempfile.NamedTemporaryFile(dir=output_dir, delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            temporary_path.write_bytes(_read_url(file_record["download_url"]))
            actual_md5 = _md5(temporary_path)
            if actual_md5 != expected_md5:
                raise ValueError(
                    f"Checksum mismatch for {PROFILE_FILENAME}: "
                    f"expected {expected_md5}, received {actual_md5}"
                )
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    manifest = {
        "article_id": article["id"],
        "article_title": article["title"],
        "doi": DOI,
        "article_version": article.get("version"),
        "license": article.get("license"),
        "article_url": article["url"],
        "file_name": file_record["name"],
        "download_url": file_record["download_url"],
        "expected_md5": expected_md5,
        "verified_md5": _md5(destination),
        "acquired_at_utc": datetime.now(UTC).isoformat(),
        "local_path": str(destination),
    }
    manifest_path = output_dir / "acquisition.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return destination, manifest
