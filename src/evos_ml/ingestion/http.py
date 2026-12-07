"""Shared retry, timeout, and response-cache helpers for public source APIs."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import httpx


class JsonCache:
    def __init__(self, directory: Path, ttl_seconds: int = 86400) -> None:
        self.directory = directory
        self.ttl_seconds = ttl_seconds

    def get(self, identity: str) -> Any | None:
        path = self._path(identity)
        if not path.is_file() or time.time() - path.stat().st_mtime > self.ttl_seconds:
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, identity: str, payload: Any) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(identity)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def _path(self, identity: str) -> Path:
        key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
        return self.directory / f"{key}.json"


def get_json(
    url: str,
    *,
    params: dict[str, object] | None = None,
    headers: dict[str, str] | None = None,
    timeout_seconds: float = 30,
    attempts: int = 3,
) -> Any:
    """Fetch JSON with bounded retries; errors never include URLs or headers."""
    for attempt in range(attempts):
        try:
            response = httpx.get(
                url, params=params, headers=headers, timeout=timeout_seconds
            )
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            response.raise_for_status()
            try:
                return response.json()
            except ValueError as error:
                raise ValueError("Source returned invalid JSON") from error
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 429 and error.response.status_code < 500:
                raise RuntimeError(
                    f"Source request failed with HTTP {error.response.status_code}"
                ) from error
            if attempt == attempts - 1:
                raise RuntimeError(
                    f"Source request failed with HTTP {error.response.status_code}"
                ) from error
        except httpx.RequestError as error:
            if attempt == attempts - 1:
                raise RuntimeError("Source request failed after retries") from error
        time.sleep(2**attempt)
    raise RuntimeError("Source request failed after retries")
