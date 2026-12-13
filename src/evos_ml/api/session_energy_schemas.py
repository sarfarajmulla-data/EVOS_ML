"""Validated API types for source-specific daily session-energy forecasts."""

from __future__ import annotations

import math
from datetime import date

from pydantic import BaseModel, Field, field_validator


class SessionEnergyPredictionRequest(BaseModel):
    last_observed_date: date
    recent_daily_session_energy_kwh: list[float] = Field(
        min_length=28, max_length=28
    )

    @field_validator("recent_daily_session_energy_kwh")
    @classmethod
    def require_finite_nonnegative_history(cls, values: list[float]) -> list[float]:
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("Daily energy observations must be finite and non-negative")
        return values


class SessionEnergyPredictionResponse(BaseModel):
    source_dataset: str
    target_definition: str
    forecast_for: date
    predicted_session_start_energy_kwh: float
    unit: str
    model_name: str
    model_version: str
    forecast_horizon_days: int
