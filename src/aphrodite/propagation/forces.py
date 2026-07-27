"""Force models: two-body gravity plus J2/J3/J4 zonal-harmonic perturbations.

Strategy pattern: each `ForceModel` contributes an independent
acceleration contribution; `CompositeForceModel` sums them. Adding drag
or solar-radiation-pressure later is a new class implementing the same
protocol, with zero changes to the propagator.

The J2/J3/J4 closed forms are the gradient of the standard zonal-harmonic
geopotential
    U(r) = (mu/r) * sum_{n=2..4} Jn * (Re/r)^n * Pn(z/r)
(Pn = unnormalized Legendre polynomials, z/r = sine of geocentric
latitude), i.e. a = -grad(U_two_body + U_J2 + U_J3 + U_J4). The J2 term
below reduces to the textbook closed form (Vallado Ch. 8 / Curtis Ch. 12);
the J3/J4 terms were derived from the same potential via symbolic
differentiation (sympy) rather than transcribed from memory, specifically
to avoid the sign/coefficient errors that are easy to introduce copying
higher-order zonal harmonic formulas by hand.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..constants import J2 as J2_DEFAULT
from ..constants import J3 as J3_DEFAULT
from ..constants import J4 as J4_DEFAULT
from ..constants import MU_EARTH, R_EARTH


@runtime_checkable
class ForceModel(Protocol):
    """A single contribution to total acceleration."""

    @abstractmethod
    def acceleration(self, r: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
        """Acceleration (m/s^2) contributed by this force at state (r, v, t)."""
        ...


@dataclass(frozen=True)
class TwoBodyForce:
    """Point-mass two-body gravitational acceleration: a = -mu*r / |r|^3."""

    mu: float = MU_EARTH

    def acceleration(self, r: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
        r_mag = np.linalg.norm(r)
        return -self.mu * r / r_mag**3


@dataclass(frozen=True)
class J2Force:
    """J2 (oblateness) perturbation -- dominant non-spherical term for LEO."""

    mu: float = MU_EARTH
    r_e: float = R_EARTH
    j2: float = J2_DEFAULT

    def acceleration(self, r: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
        x, y, z = r
        r_mag = np.linalg.norm(r)
        zr2 = (z / r_mag) ** 2
        factor = -1.5 * self.j2 * (self.mu / r_mag**2) * (self.r_e / r_mag) ** 2
        ax = factor * (1 - 5 * zr2) * (x / r_mag)
        ay = factor * (1 - 5 * zr2) * (y / r_mag)
        az = factor * (3 - 5 * zr2) * (z / r_mag)
        return np.array([ax, ay, az])


@dataclass(frozen=True)
class J3Force:
    """J3 (hemispherical asymmetry / 'pear shape') perturbation."""

    mu: float = MU_EARTH
    r_e: float = R_EARTH
    j3: float = J3_DEFAULT

    def acceleration(self, r: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
        x, y, z = r
        r_mag = np.linalg.norm(r)
        zr = z / r_mag
        zr2 = zr * zr
        common = self.j3 * self.mu * self.r_e**3 / r_mag**5
        ax = 2.5 * common * (x / r_mag) * zr * (7 * zr2 - 3)
        ay = 2.5 * common * (y / r_mag) * zr * (7 * zr2 - 3)
        az = common * (1.5 - 15 * zr2 + 17.5 * zr2 * zr2)
        return np.array([ax, ay, az])


@dataclass(frozen=True)
class J4Force:
    """J4 (secondary oblateness) perturbation."""

    mu: float = MU_EARTH
    r_e: float = R_EARTH
    j4: float = J4_DEFAULT

    def acceleration(self, r: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
        x, y, z = r
        r_mag = np.linalg.norm(r)
        zr = z / r_mag
        zr2 = zr * zr
        zr4 = zr2 * zr2
        common = self.j4 * self.mu * self.r_e**4 / r_mag**6
        ax = 0.625 * common * (x / r_mag) * (3 - 42 * zr2 + 63 * zr4)
        ay = 0.625 * common * (y / r_mag) * (3 - 42 * zr2 + 63 * zr4)
        az = 0.625 * common * zr * (63 * zr4 - 70 * zr2 + 15)
        return np.array([ax, ay, az])


@dataclass(frozen=True)
class CompositeForceModel:
    """Sum of an arbitrary list of force models."""

    forces: list[ForceModel] = field(default_factory=list)

    def acceleration(self, r: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
        total = np.zeros(3)
        for force in self.forces:
            total += force.acceleration(r, v, t)
        return total


def two_body_j2(
    mu: float = MU_EARTH, r_e: float = R_EARTH, j2: float = J2_DEFAULT
) -> CompositeForceModel:
    """Convenience factory: two-body + J2 only."""
    return CompositeForceModel([TwoBodyForce(mu), J2Force(mu, r_e, j2)])


def two_body_j2_j3_j4(
    mu: float = MU_EARTH,
    r_e: float = R_EARTH,
    j2: float = J2_DEFAULT,
    j3: float = J3_DEFAULT,
    j4: float = J4_DEFAULT,
) -> CompositeForceModel:
    """Convenience factory: two-body + J2 + J3 + J4."""
    return CompositeForceModel(
        [TwoBodyForce(mu), J2Force(mu, r_e, j2), J3Force(mu, r_e, j3), J4Force(mu, r_e, j4)]
    )
