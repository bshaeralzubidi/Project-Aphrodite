"""Classical orbital elements (COE)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np

from .constants import MU_EARTH


@dataclass(frozen=True)
class OrbitalElements:
    """Classical orbital elements.

    Degenerate-geometry convention (documented per the Day-1 design
    decision): for circular orbits (e ~ 0) argp is undefined and reported
    as 0.0, with `arg_latitude` populated instead; for equatorial orbits
    (i ~ 0) raan is undefined and reported as 0.0, with `true_longitude`
    populated instead. For circular+equatorial orbits, both fallbacks
    apply and `true_longitude` is the authoritative angle. This avoids
    silent NaN propagation while still surfacing well-defined angles for
    the degenerate cases.

    Fields:
        a: semi-major axis (m). `np.inf` for parabolic orbits.
        e: eccentricity (dimensionless).
        i: inclination (rad).
        raan: right ascension of the ascending node (rad).
        argp: argument of periapsis (rad).
        nu: true anomaly (rad).
    """

    a: float
    e: float
    i: float
    raan: float
    argp: float
    nu: float
    epoch: datetime | None = None
    arg_latitude: float | None = None
    true_longitude: float | None = None
    mu: float = MU_EARTH
    allow_hyperbolic: bool = False

    def __post_init__(self) -> None:
        if self.epoch is not None and self.epoch.tzinfo is None:
            object.__setattr__(self, "epoch", self.epoch.replace(tzinfo=UTC))

        if self.e < 0.0:
            raise ValueError(f"Eccentricity must be >= 0, got e={self.e}")
        if self.e >= 1.0 and not self.allow_hyperbolic:
            raise ValueError(
                f"e={self.e} describes a parabolic/hyperbolic orbit; "
                "pass allow_hyperbolic=True if this is intentional."
            )
        if self.e < 1.0 and self.a <= 0.0:
            raise ValueError(f"Elliptical orbits require a > 0, got a={self.a}")

    @property
    def period(self) -> float:
        """Orbital period (s). Undefined (inf) for non-elliptical orbits."""
        if self.e >= 1.0 or not np.isfinite(self.a):
            return float("inf")
        return float(2.0 * np.pi * np.sqrt(self.a**3 / self.mu))

    @property
    def mean_motion(self) -> float:
        """Mean motion n (rad/s)."""
        if self.e >= 1.0 or not np.isfinite(self.a):
            raise ValueError("mean_motion is undefined for non-elliptical orbits")
        return float(np.sqrt(self.mu / self.a**3))

    @property
    def apoapsis(self) -> float:
        """Apoapsis radius (m). `np.inf` for parabolic orbits (a=inf, e=1)."""
        return float(self.a * (1.0 + self.e))

    @property
    def periapsis(self) -> float:
        """Periapsis radius (m).

        Undefined for parabolic orbits: `a=inf` and `e=1` make `a*(1-e)`
        an `inf*0` indeterminate form, and `a` alone doesn't carry enough
        information to recover it (unlike `apoapsis`, which is correctly
        `inf`). Raises rather than returning the resulting NaN.
        """
        if not np.isfinite(self.a):
            raise ValueError(
                "periapsis is not derivable from (a, e) alone for a parabolic "
                "orbit -- a=inf loses the periapsis-radius information."
            )
        return float(self.a * (1.0 - self.e))

    @property
    def semi_latus_rectum(self) -> float:
        """Semi-latus rectum p = a(1 - e^2) = h^2 / mu (m).

        Undefined for parabolic orbits for the same `inf*0` reason as
        `periapsis` -- raises rather than returning NaN.
        """
        if not np.isfinite(self.a):
            raise ValueError(
                "semi_latus_rectum is not derivable from (a, e) alone for a "
                "parabolic orbit -- a=inf loses the periapsis-radius information."
            )
        return float(self.a * (1.0 - self.e**2))
