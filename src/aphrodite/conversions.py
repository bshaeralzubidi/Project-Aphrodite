"""Classical orbital elements <-> Cartesian state vector conversions.

The Day-1 centerpiece: `coe_to_rv` and `rv_to_coe`. Every `arccos` input
is clipped to [-1, 1] before the call -- floating-point drift routinely
pushes arguments to values like 1.0000000002, which NaNs the entire
downstream pipeline if left unguarded. This is the single most common
bug in orbital-mechanics code and is fixed here preemptively.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from .constants import MU_EARTH
from .elements import OrbitalElements
from .frames import Frame, rotation_pqw_to_eci
from .state import StateVector

EQUATORIAL_TOL = 1e-6  # rad; tolerance on sin(i), i.e. how close to i=0 or i=pi
CIRCULAR_TOL = 1e-10


def _equatorial_angle_from_x_axis(vec: np.ndarray, h_z: float) -> float:
    """Angle (rad, wrapped to [0, 2*pi)) from the ECI X-axis to an
    in-orbital-plane vector, in the sign convention that is self-consistent
    with `rotation_pqw_to_eci`'s (raan, argp) collapse for an equatorial
    orbit: (raan, argp) = (0, angle) for prograde (h_z >= 0), or
    (angle, 0) for retrograde (h_z < 0).

    `rotation_pqw_to_eci(raan, i, argp)` evaluated at i=pi maps a PQW-frame
    angle theta to ECI angle -theta, not +theta (the ci=cos(i)=-1 term
    flips the sign of the y-row relative to the i=0 case). Reusing the
    same "just take atan2(y, x)" formula for both prograde and retrograde
    equatorial orbits therefore reconstructs the wrong absolute
    orientation for every retrograde case -- silently, since it produces a
    finite, non-NaN angle, just the wrong one. Mirroring the y-component
    when h_z < 0 is the fix (mirrors Vallado's treatment of this
    degenerate case).
    """
    x, y = float(vec[0]), float(vec[1])
    if h_z < 0.0:
        y = -y
    return float(np.arctan2(y, x) % (2.0 * np.pi))


def coe_to_rv(el: OrbitalElements, mu: float = MU_EARTH) -> StateVector:
    """Classical orbital elements -> Cartesian state vector (ECI)."""
    p = el.semi_latus_rectum
    r_pqw = (p / (1.0 + el.e * np.cos(el.nu))) * np.array([np.cos(el.nu), np.sin(el.nu), 0.0])
    h = np.sqrt(mu * p)
    v_pqw = (mu / h) * np.array([-np.sin(el.nu), el.e + np.cos(el.nu), 0.0])

    R = rotation_pqw_to_eci(el.raan, el.i, el.argp)
    epoch = el.epoch if el.epoch is not None else datetime.now(UTC)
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

    # Equatorial test must be dimensionless (an angle/ratio), NOT an absolute
    # threshold on n_mag: n_vec = z_hat x h_vec has the same units and scale
    # as h_vec (typically ~1e9-1e11 m^2/s for real orbits), so an absolute
    # "n_mag <= 1e-10" check is essentially never true even for a genuinely
    # equatorial orbit -- floating-point residue in h_vec's x/y components
    # (from sin(pi) != 0 in double precision, worst-case for retrograde
    # equatorial orbits where i ~ pi) dwarfs 1e-10 long before n_mag does.
    # sin(i) is dimensionless and well-conditioned (i itself comes from the
    # robust arccos(h_z/h_mag) above), so it correctly flags near-equatorial
    # orbits regardless of prograde/retrograde or of r,v's absolute scale.
    is_equatorial = np.sin(i) <= EQUATORIAL_TOL
    is_circular = e <= CIRCULAR_TOL

    if is_equatorial:
        if is_circular:
            # Circular + equatorial: neither periapsis (e_vec ~ 0) nor node
            # (n_vec ~ 0) is defined. `nu` must carry the satellite's full
            # position angle from the X-axis, reconstruction-mirrored per
            # `_equatorial_angle_from_x_axis` for retrograde orbits.
            raan = 0.0
            argp = 0.0
            nu = _equatorial_angle_from_x_axis(r, h_vec[2])
        else:
            # Equatorial, non-circular: the node is undefined, but the
            # periapsis direction (e_vec) is well-defined and
            # well-conditioned (|e_vec| = e, not a near-zero quantity like
            # n_vec here). Fold the longitude of periapsis entirely into
            # whichever of (raan, argp) reproduces it correctly through
            # rotation_pqw_to_eci given this orbit's prograde/retrograde
            # sense, and leave `nu` as the ordinary, already-robust true
            # anomaly measured from e_vec (unaffected by the equatorial
            # degeneracy -- it never depends on n_vec).
            # NOTE: varpi is the *actual* ECI-frame angle to periapsis --
            # no y-mirroring here (that mirroring is specific to encoding
            # an angle through nu when raan=argp=0 are both fixed; here
            # raan/argp themselves are the free choice, and
            # rotation_pqw_to_eci's column-0 direction is exactly
            # (raan + argp) for i=0 or (raan - argp) for i=pi -- see the
            # derivation in this function's tests/comments below).
            varpi = float(np.arctan2(e_vec[1], e_vec[0]) % (2.0 * np.pi))
            if h_vec[2] >= 0.0:
                raan, argp = 0.0, varpi
            else:
                raan, argp = varpi, 0.0
            nu = np.arccos(np.clip(np.dot(e_vec, r) / (e * r_mag), -1.0, 1.0))
            if np.dot(r, v) < 0:
                nu = 2.0 * np.pi - nu
    else:
        raan = np.arccos(np.clip(n_vec[0] / n_mag, -1.0, 1.0))
        if n_vec[1] < 0:
            raan = 2.0 * np.pi - raan

        if is_circular:
            # Non-equatorial circular: periapsis undefined, node is fine.
            # nu carries the argument of latitude (angle from node to r).
            argp = 0.0
            nu = np.arccos(np.clip(np.dot(n_vec, r) / (n_mag * r_mag), -1.0, 1.0))
            if r[2] < 0:
                nu = 2.0 * np.pi - nu
        else:
            # General case: both node and periapsis well-defined.
            argp = np.arccos(np.clip(np.dot(n_vec, e_vec) / (n_mag * e), -1.0, 1.0))
            if e_vec[2] < 0:
                argp = 2.0 * np.pi - argp
            nu = np.arccos(np.clip(np.dot(e_vec, r) / (e * r_mag), -1.0, 1.0))
            if np.dot(r, v) < 0:
                nu = 2.0 * np.pi - nu

    arg_latitude = float(nu) if (is_circular and not is_equatorial) else None
    true_longitude = float(nu) if is_equatorial else None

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
