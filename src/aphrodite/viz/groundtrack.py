"""ECI <-> ECEF <-> WGS84 geodetic conversions and ground-track generation.

Implements the iterative WGS84-ellipsoid geodetic conversion (Bowring /
Vallado Algorithm 12) rather than the spherical `asin(z/r)` approximation
most hobby projects settle for -- a cheap, high-fidelity upgrade.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..constants import R_EARTH, WGS84_E2
from ..frames import gmst_from_epoch, rotation_eci_to_ecef

if TYPE_CHECKING:
    from ..propagation.propagator import Trajectory


def eci_to_ecef(r_eci: np.ndarray, epoch: datetime) -> np.ndarray:
    """Rotate an ECI position vector into ECEF at the given epoch."""
    gmst = gmst_from_epoch(epoch)
    R = rotation_eci_to_ecef(gmst)
    return np.asarray(R @ np.asarray(r_eci, dtype=float), dtype=float)


def ecef_to_geodetic(
    r_ecef: np.ndarray, tol: float = 1e-12, max_iter: int = 20
) -> tuple[float, float, float]:
    """ECEF position -> WGS84 geodetic (lat_rad, lon_rad, alt_m).

    Iterative Bowring-style solution (Vallado Algorithm 12): converges
    to sub-millimeter altitude precision in a handful of iterations for
    any physically realistic orbital altitude.
    """
    x, y, z = np.asarray(r_ecef, dtype=float)
    lon = np.arctan2(y, x)
    r_delta = np.sqrt(x**2 + y**2)

    lat = np.arctan2(z, r_delta * (1.0 - WGS84_E2)) if r_delta > 1e-9 else np.sign(z) * np.pi / 2
    for _ in range(max_iter):
        sin_lat = np.sin(lat)
        C = R_EARTH / np.sqrt(1.0 - WGS84_E2 * sin_lat**2)
        lat_new = np.arctan2(z + C * WGS84_E2 * sin_lat, r_delta) if r_delta > 1e-9 else lat
        if abs(lat_new - lat) < tol:
            lat = lat_new
            break
        lat = lat_new

    sin_lat = np.sin(lat)
    C = R_EARTH / np.sqrt(1.0 - WGS84_E2 * sin_lat**2)
    if r_delta > 1e-9:
        alt = r_delta / np.cos(lat) - C
    else:
        S = R_EARTH * (1.0 - WGS84_E2) / np.sqrt(1.0 - WGS84_E2 * sin_lat**2)
        alt = abs(z) - S

    return float(lat), float(lon), float(alt)


def geodetic_to_ecef(lat: float, lon: float, alt: float) -> np.ndarray:
    """WGS84 geodetic (lat_rad, lon_rad, alt_m) -> ECEF position (m)."""
    sin_lat = np.sin(lat)
    C = R_EARTH / np.sqrt(1.0 - WGS84_E2 * sin_lat**2)
    S = C * (1.0 - WGS84_E2)
    x = (C + alt) * np.cos(lat) * np.cos(lon)
    y = (C + alt) * np.cos(lat) * np.sin(lon)
    z = (S + alt) * sin_lat
    return np.array([x, y, z])


def eci_to_geodetic(r_eci: np.ndarray, epoch: datetime) -> tuple[float, float, float]:
    """Convenience: ECI position -> WGS84 geodetic (lat_rad, lon_rad, alt_m)."""
    return ecef_to_geodetic(eci_to_ecef(r_eci, epoch))


def generate_ground_track(trajectory: Trajectory) -> pd.DataFrame:
    """Sample a trajectory into a ground-track DataFrame.

    Columns: time (s since epoch), lat_deg, lon_deg, alt_m, lon_plot_deg.
    `lon_plot_deg` breaks (NaN) wherever a consecutive-sample longitude
    jump exceeds 180 deg, so a naive line plot doesn't draw a spurious
    horizontal streak across the whole map at the +/-180 deg seam --
    `lon_deg` itself is left as the true wrapped value for downstream
    numeric use.
    """
    rows = []
    for idx in range(len(trajectory.times)):
        state = trajectory.state_at(idx)
        lat, lon, alt = eci_to_geodetic(state.r, state.epoch)
        rows.append(
            {
                "time": float(trajectory.times[idx]),
                "lat_deg": np.rad2deg(lat),
                "lon_deg": np.rad2deg(lon),
                "alt_m": alt,
            }
        )

    df = pd.DataFrame(rows)
    lon_plot = df["lon_deg"].to_numpy(dtype=float).copy()
    if len(lon_plot) > 1:
        jumps = np.abs(np.diff(lon_plot)) > 180.0
        break_indices = np.where(jumps)[0] + 1
        for bi in break_indices:
            lon_plot[bi] = np.nan
    df["lon_plot_deg"] = lon_plot
    return df
