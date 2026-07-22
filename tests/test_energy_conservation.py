"""Energy / angular-momentum invariant tests.

Nuance codified here (per the Day-2 design note): under J2/J3/J4 the
*simple* two-body specific energy (v^2/2 - mu/r) is NOT conserved
instant-to-instant, but the *full* mechanical energy (using the complete
perturbing potential, since the field is conservative) is conserved to
integrator tolerance, and the simple two-body energy has no *secular*
drift over many orbits -- it oscillates but returns to itself each
orbit. Also: the full angular-momentum *vector* is not conserved under
J2 (only its z-component, since J2's oblateness potential is
axisymmetric about the z-axis).
"""

from datetime import datetime, timezone

import numpy as np

from aphrodite.constants import J2, MU_EARTH, R_EARTH
from aphrodite.conversions import coe_to_rv
from aphrodite.elements import OrbitalElements
from aphrodite.propagation.forces import TwoBodyForce, two_body_j2
from aphrodite.propagation.integrators import DormandPrince54Integrator
from aphrodite.propagation.propagator import Propagator
from aphrodite.state import StateVector

EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _two_body_energy(y: np.ndarray, mu: float) -> float:
    r, v = y[:3], y[3:]
    return float(np.dot(v, v) / 2.0 - mu / np.linalg.norm(r))


def _full_j2_potential_energy(y: np.ndarray, mu: float, r_e: float, j2: float) -> float:
    r = y[:3]
    r_mag = np.linalg.norm(r)
    z = r[2]
    p2 = (3 * (z / r_mag) ** 2 - 1) / 2.0
    u_two_body = -mu / r_mag
    u_j2 = mu * j2 * r_e**2 / r_mag**3 * p2
    return float(u_two_body + u_j2)


def test_two_body_energy_conserved_tight_tolerance():
    a = 7000e3
    v_circ = np.sqrt(MU_EARTH / a)
    state0 = StateVector(r=[a, 0, 0], v=[0, v_circ, 0], epoch=EPOCH)
    T = 2 * np.pi * np.sqrt(a**3 / MU_EARTH)

    prop = Propagator(TwoBodyForce(), DormandPrince54Integrator())
    traj = prop.propagate(state0, (0.0, T), tol=1e-13)

    energies = np.array([_two_body_energy(y, MU_EARTH) for y in traj.states])
    assert np.std(energies) / abs(np.mean(energies)) < 1e-10


def test_j2_full_mechanical_energy_conserved():
    a, e, i = 7000e3, 0.01, np.deg2rad(60.0)
    el0 = OrbitalElements(a=a, e=e, i=i, raan=0.0, argp=0.0, nu=0.0, epoch=EPOCH)
    state0 = coe_to_rv(el0, MU_EARTH)
    T = el0.period

    force = two_body_j2()
    prop = Propagator(force, DormandPrince54Integrator())
    traj = prop.propagate(state0, (0.0, 5 * T), tol=1e-12)

    full_energy = np.array(
        [
            np.dot(y[3:], y[3:]) / 2.0 + _full_j2_potential_energy(y, MU_EARTH, R_EARTH, J2)
            for y in traj.states
        ]
    )
    assert np.std(full_energy) / abs(np.mean(full_energy)) < 1e-8


def test_j2_simple_two_body_energy_has_no_secular_drift():
    a, e, i = 7000e3, 0.01, np.deg2rad(60.0)
    el0 = OrbitalElements(a=a, e=e, i=i, raan=0.0, argp=0.0, nu=0.0, epoch=EPOCH)
    state0 = coe_to_rv(el0, MU_EARTH)
    T = el0.period

    force = two_body_j2()
    prop = Propagator(force, DormandPrince54Integrator())
    n_orbits = 20
    traj = prop.propagate(state0, (0.0, n_orbits * T), tol=1e-11)

    # Sample simple two-body energy once per orbit at the same phase (t = k*T)
    # -- this should show no secular trend even though the instantaneous
    # two-body energy oscillates within an orbit.
    sample_times = np.arange(n_orbits + 1) * T
    energies_per_orbit = []
    for st in sample_times:
        idx = min(int(np.searchsorted(traj.times, st)), len(traj.times) - 1)
        energies_per_orbit.append(_two_body_energy(traj.states[idx], MU_EARTH))

    energies_per_orbit = np.array(energies_per_orbit)
    slope, intercept = np.polyfit(sample_times, energies_per_orbit, 1)
    # Secular slope should be negligible relative to the energy magnitude
    # over the full sampled duration.
    assert abs(slope * sample_times[-1]) / abs(intercept) < 1e-4


def test_j2_angular_momentum_z_conserved_xy_not_necessarily():
    a, e, i = 7000e3, 0.01, np.deg2rad(60.0)
    el0 = OrbitalElements(a=a, e=e, i=i, raan=0.0, argp=0.0, nu=0.0, epoch=EPOCH)
    state0 = coe_to_rv(el0, MU_EARTH)
    T = el0.period

    force = two_body_j2()
    prop = Propagator(force, DormandPrince54Integrator())
    traj = prop.propagate(state0, (0.0, 10 * T), tol=1e-11)

    h_vectors = np.array([np.cross(y[:3], y[3:]) for y in traj.states])
    hz = h_vectors[:, 2]
    assert np.std(hz) / abs(np.mean(hz)) < 1e-8

    # h_x, h_y precess (are not constant) under J2 -- the perturbation
    # exerts a torque out of the z-axis whenever the orbit is inclined.
    hx_range = h_vectors[:, 0].max() - h_vectors[:, 0].min()
    assert hx_range > 1e3  # m^2/s -- clearly non-constant, unlike hz
