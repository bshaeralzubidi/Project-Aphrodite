"""Classical orbital elements <-> Cartesian state vector conversions.

The Day-1 centerpiece: `coe_to_rv` and `rv_to_coe`. Every `arccos` input
is clipped to [-1, 1] before the call -- floating-point drift routinely
pushes arguments to values like 1.0000000002, which NaNs the entire
downstream pipeline if left unguarded. This is the single most common
bug in orbital-mechanics code and is fixed here preemptively.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from .constants import MU_EARTH
from .elements import OrbitalElements
from .frames import Frame, rotation_pqw_to_eci
from .state import StateVector

EQUATORIAL_TOL = 1e-10
CIRCULAR_TOL = 1e-10


def coe_to_rv(el: OrbitalElements, mu: float = MU_EARTH) -> StateVector:
    """Classical orbital elements -> Cartesian state vector (ECI)."""
    p = el.semi_latus_rectum
    r_pqw = (p / (1.0 + el.e * np.cos(el.nu))) * np.array(
        [np.cos(el.nu), np.sin(el.nu), 0.0]
    )
    h = np.sqrt(mu * p)
    v_pqw = (mu / h) * np.array([-np.sin(el.nu), el.e + np.cos(el.nu), 0.0])

    R = rotation_pqw_to_eci(el.raan, el.i, el.argp)
    epoch = el.epoch if el.epoch is not None else datetime.now(timezone.utc)
    return StateVector(r=R @ r_pqw, v=R @ v_pqw, epoch=epoch, frame=Frame.ECI)


def rv_to_coe(state: StateVector, mu: float = MU_EARTH) -> OrbitalElements:
    """Cartesian state vector (ECI) -> classical orbital elements.

    See `OrbitalElements` docstring for the documented degenerate-case
    convention (circular / equatorial / circular+equatorial).
    """
    r, v = state.r, state.v
    r_mag, v_mag = np.linalg.norm(r), np.linalg.norm(v)

    h_vec = np.cross(r, v)
    h_mag = np.linalg.norm(h_vec)
    if h_mag < 1e-10:
        raise ValueError("Degenerate orbit: angular momentum is ~zero (rectilinear).")

    n_vec = np.cross([0.0, 0.0, 1.0], h_vec)  # node vector
    n_mag = np.linalg.norm(n_vec)

    e_vec = (np.cross(v, h_vec) / mu) - (r / r_mag)
    e = float(np.linalg.norm(e_vec))

    energy = v_mag**2 / 2.0 - mu / r_mag
    a = -mu / (2.0 * energy) if abs(1.0 - e) > 1e-10 else np.inf

    i = float(np.arccos(np.clip(h_vec[2] / h_mag, -1.0, 1.0)))

    is_equatorial = n_mag <= EQUATORIAL_TOL
    is_circular = e <= CIRCULAR_TOL

    if not is_equatorial:
        raan = np.arccos(np.clip(n_vec[0] / n_mag, -1.0, 1.0))
        if n_vec[1] < 0:
            raan = 2.0 * np.pi - raan
    else:
        raan = 0.0  # undefined -> convention

    if not is_circular and not is_equatorial:
        argp = np.arccos(np.clip(np.dot(n_vec, e_vec) / (n_mag * e), -1.0, 1.0))
        if e_vec[2] < 0:
            argp = 2.0 * np.pi - argp
    else:
        argp = 0.0  # undefined -> convention

    if not is_circular:
        nu = np.arccos(np.clip(np.dot(e_vec, r) / (e * r_mag), -1.0, 1.0))
        if np.dot(r, v) < 0:
            nu = 2.0 * np.pi - nu
    else:
        # circular: substitute argument of latitude (equatorial) or
        # true longitude (circular + equatorial) for nu.
        if not is_equatorial:
            nu = np.arccos(np.clip(np.dot(n_vec, r) / (n_mag * r_mag), -1.0, 1.0))
            if r[2] < 0:
                nu = 2.0 * np.pi - nu
        else:
            nu = np.arctan2(r[1], r[0]) % (2.0 * np.pi)

    arg_latitude = None
    true_longitude = None

    if is_circular and not is_equatorial:
        arg_latitude = float(nu)
    if is_equatorial:
        true_longitude = float(nu)

    return OrbitalElements(
        a=float(a),
        e=e,
        i=i,
        raan=float(raan),
        argp=float(argp),
        nu=float(nu),
        epoch=state.epoch,
        arg_latitude=arg_latitude,
        true_longitude=true_longitude,
        mu=mu,
        allow_hyperbolic=(e >= 1.0),
    )
