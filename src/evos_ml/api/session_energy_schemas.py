"""Validated API types for source-specific daily session-energy forecasts."""

from __future__ import annotations

import math
from datetime import date, timedelta

from pydantic import BaseModel, Field, field_validator, model_validator


class DailySessionEnergyObservation(BaseModel):
    date: date
    session_start_energy_kwh: float

    @field_validator("session_start_energy_kwh")
    @classmethod
    def require_finite_nonnegative_energy(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0:
            raise ValueError("Daily energy observations must be finite and non-negative")
        return value


class SessionEnergyPredictionRequest(BaseModel):
    last_observed_date: date
    recent_observations: list[DailySessionEnergyObservation] = Field(
        min_length=28, max_length=28
    )

    @model_validator(mode="after")
    def require_consecutive_history(self) -> SessionEnergyPredictionRequest:
        expected_dates = [
            self.last_observed_date - timedelta(days=27 - offset)
            for offset in range(28)
        ]
        observed_dates = [observation.date for observation in self.recent_observations]
        if observed_dates != expected_dates:
            raise ValueError(
                "Provide 28 consecutive daily observations, oldest first, ending "
                "on last_observed_date"
            )
        return self


class SessionEnergyPredictionResponse(BaseModel):
    source_dataset: str
    target_definition: str
    forecast_for: date
    predicted_session_start_energy_kwh: float
    unit: str
    model_name: str
    model_version: str
    forecast_horizon_days: int
