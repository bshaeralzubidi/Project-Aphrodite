"""Reference frame definitions and rotation matrices.

Every `StateVector` is frame-tagged (see `state.py`); a raw `np.ndarray`
should never cross a frame boundary without going through one of the
explicit transforms in this module.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum, auto
from typing import TYPE_CHECKING

import numpy as np

from .constants import EARTH_ROTATION_RATE, JULIAN_DATE_J2000

if TYPE_CHECKING:
    from .state import StateVector


class Frame(Enum):
    """Reference frames used throughout Project Aphrodite."""

    ECI = auto()  # Earth-Centered Inertial (J2000-equivalent, geocentric equatorial)
    ECEF = auto()  # Earth-Centered Earth-Fixed
    PQW = auto()  # Perifocal (p, q, w)
    RTN = auto()  # Radial-Transverse-Normal (local orbital frame)


def rotation_pqw_to_eci(raan: float, i: float, argp: float) -> np.ndarray:
    """3x3 PQW -> ECI rotation matrix.

    Explicit 3-1-3 Euler sequence R = R3(-raan) . R1(-i) . R3(-argp),
    expanded to a single matrix (Vallado, *Fundamentals of Astrodynamics
    and Applications*, Algorithm 10) rather than three chained rotations,
    to avoid compounding floating-point error.
    """
    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(i), np.sin(i)
    cw, sw = np.cos(argp), np.sin(argp)

    return np.array(
        [
            [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
            [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
            [sw * si, cw * si, ci],
        ]
    )


def rotation_eci_to_ecef(gmst: float) -> np.ndarray:
    """3x3 ECI -> ECEF rotation matrix (rotation about +Z by GMST)."""
    c, s = np.cos(gmst), np.sin(gmst)
    return np.array(
        [
            [c, s, 0.0],
            [-s, c, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )


def gmst_from_epoch(epoch: datetime) -> float:
    """Greenwich Mean Sidereal Time (radians) via the IAU-82 polynomial.

    Vallado Algorithm 15. Reference: J2000.0 (2000-01-01 12:00 UTC) GMST
    is approximately 280.4606 degrees.
    """
    if epoch.tzinfo is None:
        epoch = epoch.replace(tzinfo=timezone.utc)

    jd = _julian_date(epoch)
    t_ut1 = (jd - JULIAN_DATE_J2000) / 36525.0

    gmst_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * t_ut1
        + 0.093104 * t_ut1**2
        - 6.2e-6 * t_ut1**3
    )
    # seconds -> degrees (1 sidereal second = 1/240 degree) -> radians, wrapped [0, 2pi)
    gmst_deg = (gmst_sec % 86400.0) / 240.0
    gmst_rad = np.deg2rad(gmst_deg) % (2.0 * np.pi)
    return float(gmst_rad)


def _julian_date(epoch: datetime) -> float:
    """Julian Date from a timezone-aware UTC datetime."""
    epoch_utc = epoch.astimezone(timezone.utc)
    y, m = epoch_utc.year, epoch_utc.month
    d = (
        epoch_utc.day
        + epoch_utc.hour / 24.0
        + epoch_utc.minute / 1440.0
        + (epoch_utc.second + epoch_utc.microsecond / 1e6) / 86400.0
    )
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + b - 1524.5


def rotation_eci_to_rtn(state: "StateVector") -> np.ndarray:
    """3x3 ECI -> RTN (Radial-Transverse-Normal) rotation matrix.

    R (radial) points along the position vector, N (normal) along the
    orbit angular-momentum vector, T completes the right-handed triad.
    Used for expressing maneuver delta-v vectors in the local orbital
    frame (see `maneuvers/budget.py`).
    """
    r_hat = state.r / np.linalg.norm(state.r)
    h_vec = np.cross(state.r, state.v)
    n_hat = h_vec / np.linalg.norm(h_vec)
    t_hat = np.cross(n_hat, r_hat)
    return np.array([r_hat, t_hat, n_hat])
