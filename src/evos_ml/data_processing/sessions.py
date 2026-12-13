"""Rebuild what was knowable about station power at each issue time.

The published MP-EVData profile spreads a session's energy over its whole
connection, so a past value depends on when the car later unplugged. Here the
history seen at issue time T uses:

* finished sessions (disconnect <= T): their real average power;
* cars still connected at T: the average power of sessions already finished.

Each of those values is placed in the 15 minutes where it physically falls.
Slots at least 23 hours old are settled: the published value is used, because by
then the sessions have ended (2 of about 540,000 lasted longer).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from evos_ml.ingestion.figshare import (
    ARTICLE_ID,
    ARTICLE_VERSION,
    discover_figshare_article,
    download_figshare_file,
)

SESSION_FILE = "charging session.xlsx"
BIN = 900  # seconds
SETTLED_SLOTS = 92  # 23 hours


def acquire_sessions(output_dir: Path) -> Path:
    """Checksum-verified download of the publisher's session records."""
    article = discover_figshare_article(ARTICLE_ID, ARTICLE_VERSION)
    record = next(f for f in article["files"] if f["name"] == SESSION_FILE)
    return download_figshare_file(ARTICLE_ID, record, output_dir)[0]


def load_sessions(workbook: Path, station_ids: list[str]) -> dict[str, pd.DataFrame]:
    columns = ["Connection_Time", "Disconnection_Time", "Charged_Energy"]
    sheets = pd.read_excel(workbook, sheet_name=station_ids, usecols=columns)
    return {sid: sheets[sid] for sid in station_ids}


def _arrays(sessions: pd.DataFrame, origin: pd.Timestamp):
    """Start and end in seconds from origin, and average kW, for valid sessions."""
    second = np.timedelta64(1, "s")
    start = pd.to_datetime(sessions["Connection_Time"]).to_numpy()
    end = pd.to_datetime(sessions["Disconnection_Time"]).to_numpy()
    start = (start - origin.to_datetime64()) / second
    end = (end - origin.to_datetime64()) / second
    energy = pd.to_numeric(sessions["Charged_Energy"], errors="coerce").to_numpy(float)
    ok = (end > start) & (start >= 0) & np.isfinite(energy) & (energy >= 0)
    start, end, energy = start[ok], end[ok], energy[ok]
    return start, end, energy / ((end - start) / 3600)


def _expand(count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For counts [2, 3] return item [0,0,1,1,1] and offset [0,1,0,1,2]."""
    item = np.repeat(np.arange(len(count)), count)
    offset = np.arange(len(item)) - np.repeat(np.cumsum(count) - count, count)
    return item, offset


def _overlap(start, end, low, high) -> np.ndarray:
    return np.clip(np.minimum(end, high) - np.maximum(start, low), 0, None)


def physical_profile(start, end, rate, length: int) -> np.ndarray:
    """Average kW per bin, each session's power placed where it happens."""
    first = (start // BIN).astype(int)
    item, offset = _expand(np.ceil(end / BIN).astype(int) - first)
    bins = first[item] + offset
    share = _overlap(start[item], end[item], bins * BIN, (bins + 1) * BIN) / BIN
    keep = bins < length
    return np.bincount(
        bins[keep], weights=(rate[item] * share)[keep], minlength=length
    )


def publisher_profile(sessions: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """Reproduce the published profile, to prove the session file is its source.

    The publisher's script cuts each session at midnight, then into 15-minute
    chunks counted from the connect time, and books each chunk to the slot in
    which the chunk starts.
    """
    origin = index[0].normalize() - pd.Timedelta(days=31)
    start, end, rate = _arrays(sessions, origin)
    day = (start // 86400).astype(int)
    item, offset = _expand(np.ceil(end / 86400).astype(int) - day)
    low = np.maximum(start[item], (day[item] + offset) * 86400)
    high = np.minimum(end[item], (day[item] + offset + 1) * 86400)
    piece, step = _expand(np.ceil((high - low) / BIN).astype(int))
    chunk_start = low[piece] + BIN * step
    chunk_end = np.minimum(chunk_start + BIN, high[piece])
    bins = (chunk_start // BIN).astype(int)
    weights = rate[item[piece]] * (chunk_end - chunk_start) / BIN
    offset_bins = int((index[0] - origin) / pd.Timedelta(seconds=BIN))
    total = np.bincount(bins, weights=weights, minlength=offset_bins + len(index))
    return pd.Series(total[offset_bins : offset_bins + len(index)], index=index)


class AsOfView:
    """History of one station as known at the end of each slot of `index`."""

    def __init__(self, sessions: pd.DataFrame, index: pd.DatetimeIndex) -> None:
        self.index = index
        self.start, self.end, self.rate = _arrays(sessions, index[0])
        # Sessions finished before the first slot are dropped by _arrays; the
        # station profiles start at their first session, so none are lost.
        length = len(index)
        self.physical = pd.Series(
            physical_profile(self.start, self.end, self.rate, length), index=index
        )
        self.published = publisher_profile(sessions, index)
        issue = (np.arange(length) + 1) * BIN
        # Running mean power of finished sessions: energy / connected time.
        order = np.argsort(self.end)
        hours = (self.end - self.start)[order] / 3600
        energy = np.cumsum(self.rate[order] * hours)
        duration = np.cumsum(hours)
        finished = np.searchsorted(self.end[order], issue, side="right")
        self.typical_rate = np.where(
            finished > 0,
            energy[finished - 1] / duration[finished - 1],
            0.0,
        )
        # Every (session, issue slot) pair with start < T < end.
        first = (self.start // BIN).astype(int)
        last = np.minimum(np.ceil(self.end / BIN).astype(int) - 2, length - 1)
        item, offset = _expand(np.clip(last - first + 1, 0, None))
        slot = first[item] + offset
        time = (slot + 1) * BIN
        keep = (self.start[item] < time) & (time < self.end[item])
        self.item, self.slot = item[keep], slot[keep]
        self.correction = self.typical_rate[self.slot] - self.rate[self.item]

    def _corrected(self, base: pd.Series, share: np.ndarray) -> pd.Series:
        adjust = np.bincount(
            self.slot, weights=self.correction * share, minlength=len(self.index)
        )
        return (base + adjust).clip(lower=0)

    def lag(self, steps: int) -> pd.Series:
        """Value of slot t-steps as known at the end of slot t."""
        low = (self.slot - steps) * BIN
        share = _overlap(
            self.start[self.item], self.end[self.item], low, low + BIN
        )
        return self._corrected(self.physical.shift(steps), share / BIN)

    def mean(self, window: int) -> pd.Series:
        """Mean of the last `window` slots as known at the end of slot t."""
        time = (self.slot + 1) * BIN
        covered = time - np.maximum(self.start[self.item], time - window * BIN)
        return self._corrected(
            self.physical.rolling(window).mean(), covered / (window * BIN)
        )

    def windows(self, lags, means) -> dict[str, pd.Series]:
        """Same keys as training.multi_horizon.windows, as known at each slot."""
        result = {
            f"lag_{n}": self.published.shift(n) if n >= SETTLED_SLOTS else self.lag(n)
            for n in lags
        }
        recent = self.mean(SETTLED_SLOTS) * SETTLED_SLOTS
        for n in means:
            if n <= SETTLED_SLOTS:
                result[f"mean_{n}"] = self.mean(n)
            else:
                older = self.published.shift(SETTLED_SLOTS)
                older = older.rolling(n - SETTLED_SLOTS).sum()
                result[f"mean_{n}"] = (older + recent) / n
        return result

    def history(self, issue_slot: pd.Timestamp, length: int) -> pd.Series:
        """The whole history window as a client would have seen it at one time."""
        position = self.index.get_loc(issue_slot)
        time = (position + 1) * BIN
        seen = self.start < time
        rate = np.where(self.end <= time, self.rate, self.typical_rate[position])
        values = physical_profile(
            self.start[seen],
            np.minimum(self.end[seen], time),
            rate[seen],
            position + 1,
        )
        settled = max(position - SETTLED_SLOTS + 1, 0)
        values[:settled] = self.published.to_numpy()[:settled]
        return pd.Series(values, index=self.index[: position + 1]).iloc[-length:]
