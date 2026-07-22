"""Pydantic schema contracts for the telemetry WebSocket/REST API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TelemetryFrame(BaseModel):
    """A single broadcast tick of satellite telemetry."""

    sat_id: str
    sim_time: float  # seconds since scenario epoch
    r_eci: list[float] = Field(min_length=3, max_length=3)  # m
    v_eci: list[float] = Field(min_length=3, max_length=3)  # m/s
    lat: float  # deg
    lon: float  # deg
    alt: float  # m
    a: float  # m, semi-major axis
    e: float  # eccentricity
    i: float  # rad, inclination
    raan: float  # rad
    argp: float  # rad
    nu: float  # rad, true anomaly


class SatelliteConfig(BaseModel):
    """Initial classical orbital elements + identity + simulation rate."""

    sat_id: str
    name: str
    a: float  # m
    e: float
    i: float  # rad
    raan: float  # rad
    argp: float  # rad
    nu: float  # rad
    sim_rate: float = 60.0  # simulated seconds per wall-clock second
