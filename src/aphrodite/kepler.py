"""Kepler's equation and anomaly conversions.

True anomaly (nu) <-> Eccentric anomaly (E) <-> Mean anomaly (M).
"""

from __future__ import annotations

import numpy as np


class KeplerConvergenceError(RuntimeError):
    """Raised when Newton-Raphson fails to converge on Kepler's equation."""


def solve_kepler_equation(
    M: float, e: float, tol: float = 1e-12, max_iter: int = 50
) -> float:
    """Solve Kepler's equation M = E - e*sin(E) for E via Newton-Raphson.

    Standard seed: E0 = M if e < 0.8 else pi (Vallado Algorithm 2), which
    keeps convergence robust even for highly eccentric orbits where the
    equation's curvature near periapsis would otherwise stall a naive
    M-seeded iteration.
    """
    if not (0.0 <= e < 1.0):
        raise ValueError(f"solve_kepler_equation requires 0 <= e < 1, got e={e}")

    M = M % (2.0 * np.pi)
    E = M if e < 0.8 else np.pi

    for _ in range(max_iter):
        f = E - e * np.sin(E) - M
        fp = 1.0 - e * np.cos(E)
        dE = f / fp
        E -= dE
        if abs(dE) < tol:
            return float(E)

    raise KeplerConvergenceError(
        f"Kepler's equation failed to converge in {max_iter} iterations "
        f"(M={M}, e={e})"
    )


def true_to_eccentric_anomaly(nu: float, e: float) -> float:
    """True anomaly -> eccentric anomaly, via the half-angle relation
    tan(nu/2) = sqrt((1+e)/(1-e)) * tan(E/2).
    """
    E = 2.0 * np.arctan2(
        np.sqrt(1.0 - e) * np.sin(nu / 2.0),
        np.sqrt(1.0 + e) * np.cos(nu / 2.0),
    )
    return float(E % (2.0 * np.pi))


def eccentric_to_true_anomaly(E: float, e: float) -> float:
    """Eccentric anomaly -> true anomaly (inverse half-angle relation)."""
    nu = 2.0 * np.arctan2(
        np.sqrt(1.0 + e) * np.sin(E / 2.0),
        np.sqrt(1.0 - e) * np.cos(E / 2.0),
    )
    return float(nu % (2.0 * np.pi))


def eccentric_to_mean_anomaly(E: float, e: float) -> float:
    """Eccentric anomaly -> mean anomaly (Kepler's equation, direct form)."""
    return float((E - e * np.sin(E)) % (2.0 * np.pi))


def mean_to_true_anomaly(M: float, e: float, tol: float = 1e-12, max_iter: int = 50) -> float:
    """Mean anomaly -> true anomaly, via the eccentric anomaly."""
    E = solve_kepler_equation(M, e, tol=tol, max_iter=max_iter)
    return eccentric_to_true_anomaly(E, e)


def true_to_mean_anomaly(nu: float, e: float) -> float:
    """True anomaly -> mean anomaly, via the eccentric anomaly."""
    E = true_to_eccentric_anomaly(nu, e)
    return eccentric_to_mean_anomaly(E, e)
