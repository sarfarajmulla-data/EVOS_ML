"""Validated API request and response types."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class PredictionRequest(BaseModel):
    station_id: Literal["A1"]
    last_observed_at: datetime
    recent_load_kw: list[float] = Field(min_length=672, max_length=672)
    recent_observation_timestamps: list[datetime] = Field(
        min_length=672, max_length=672
    )

    @field_validator("last_observed_at")
    @classmethod
    def require_local_grid_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is not None:
            raise ValueError("Use the dataset's timezone-naive local clock")
        if value.minute % 15 or value.second or value.microsecond:
            raise ValueError("Timestamp must be aligned to a 15-minute interval")
        return value

    @field_validator("recent_observation_timestamps")
    @classmethod
    def require_consecutive_timestamps(
        cls, values: list[datetime]
    ) -> list[datetime]:
        if any(
            value.tzinfo is not None
            or value.minute % 15
            or value.second
            or value.microsecond
            for value in values
        ):
            raise ValueError(
                "Observation timestamps must be timezone-naive 15-minute values"
            )
        if any(
            current - previous != timedelta(minutes=15)
            for previous, current in zip(values, values[1:])
        ):
            raise ValueError(
                "Observation timestamps must be consecutive and oldest first"
            )
        return values

    @model_validator(mode="after")
    def require_last_timestamp_match(self) -> PredictionRequest:
        if self.recent_observation_timestamps[-1] != self.last_observed_at:
            raise ValueError(
                "The final observation timestamp must match last_observed_at"
            )
        return self

    @field_validator("recent_load_kw")
    @classmethod
    def require_finite_nonnegative_load(cls, values: list[float]) -> list[float]:
        if any(not math.isfinite(value) or not 0 <= value <= 5000 for value in values):
            raise ValueError("A1 load observations must be finite and between 0 and 5000 kW")
        return values


class PredictionResponse(BaseModel):
    station_id: str
    dataset: str
    target: str
    forecast_for: datetime
    predicted_load_kw: float
    unit: Literal["kW"]
    model_name: str
    model_version: str
    forecast_horizon_minutes: int


class BatchPredictionRequest(BaseModel):
    predictions: list[PredictionRequest] = Field(min_length=1, max_length=100)


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
