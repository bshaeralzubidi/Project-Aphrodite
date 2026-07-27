"""Hohmann transfer and plane-change delta-v computation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..constants import MU_EARTH


@dataclass(frozen=True)
class HohmannResult:
    """Delta-v budget and time-of-flight for a coplanar Hohmann transfer."""

    dv1: float  # m/s, burn at r1 (departure)
    dv2: float  # m/s, burn at r2 (arrival)
    dv_total: float  # m/s
    tof: float  # s, transfer time (half the transfer ellipse's period)


def hohmann_transfer(r1: float, r2: float, mu: float = MU_EARTH) -> HohmannResult:
    """Delta-v and time-of-flight for a circular-to-circular Hohmann transfer.

    dv1 = sqrt(mu/r1) * (sqrt(2*r2/(r1+r2)) - 1)
    dv2 = sqrt(mu/r2) * (1 - sqrt(2*r1/(r1+r2)))
    tof = pi * sqrt((r1+r2)^3 / (8*mu))
    """
    if r1 <= 0 or r2 <= 0:
        raise ValueError("Radii must be positive.")

    v1_circ = np.sqrt(mu / r1)
    v2_circ = np.sqrt(mu / r2)

    dv1 = v1_circ * (np.sqrt(2 * r2 / (r1 + r2)) - 1)
    dv2 = v2_circ * (1 - np.sqrt(2 * r1 / (r1 + r2)))
    tof = np.pi * np.sqrt((r1 + r2) ** 3 / (8 * mu))

    return HohmannResult(
        dv1=float(dv1), dv2=float(dv2), dv_total=float(abs(dv1) + abs(dv2)), tof=float(tof)
    )


def plane_change_dv(v: float, delta_i: float) -> float:
    """Pure plane-change delta-v at constant speed v (law of cosines).

    dv = 2 * v * sin(delta_i / 2)
    """
    return float(2.0 * v * np.sin(delta_i / 2.0))


def combined_plane_change_dv(v1: float, v2: float, delta_i: float) -> float:
    """Delta-v for a combined speed-change + plane-change burn.

    dv = sqrt(v1^2 + v2^2 - 2*v1*v2*cos(delta_i))

    Combining a plane change with an apoapsis-altitude burn is cheaper
    than performing them separately: the law-of-cosines term
    -2*v1*v2*cos(delta_i) is minimized (most negative, i.e. dv smallest)
    by doing the plane change where speed is lowest (apoapsis of an
    eccentric transfer), rather than splitting it across two burns at
    higher speed.
    """
    return float(np.sqrt(v1**2 + v2**2 - 2 * v1 * v2 * np.cos(delta_i)))
