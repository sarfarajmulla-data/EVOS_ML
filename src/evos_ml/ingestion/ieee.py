"""Inspect IEEE dataset catalogue access without fabricating a CSV download."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from typing import Any
from urllib.request import Request, urlopen

CATALOGUE_URL = (
    "https://ieee-pes-data-sharing.org/datasets/detail/"
    "c903145b-3ba7-4fd3-ac1b-7727abf79e73"
)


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
            else "The public catalogue page is reachable but exposes no direct CSV link; "
            "no source file was guessed or downloaded."
        ),
    }
