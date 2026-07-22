from datetime import datetime, timezone

import numpy as np
import pytest

from aphrodite.constants import J2, MU_EARTH, R_EARTH
from aphrodite.conversions import coe_to_rv, rv_to_coe
from aphrodite.elements import OrbitalElements
from aphrodite.propagation.forces import J2Force, TwoBodyForce, two_body_j2
from aphrodite.propagation.integrators import DormandPrince54Integrator
from aphrodite.propagation.propagator import Propagator
from aphrodite.state import StateVector

EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def test_two_body_circular_orbit_periodicity():
    a = 7000e3
    v_circ = np.sqrt(MU_EARTH / a)
    state0 = StateVector(r=[a, 0, 0], v=[0, v_circ, 0], epoch=EPOCH)
    T = 2 * np.pi * np.sqrt(a**3 / MU_EARTH)

    prop = Propagator(TwoBodyForce(), DormandPrince54Integrator())
    traj = prop.propagate(state0, (0.0, T), tol=1e-12)

    final = traj.final_state
    assert np.linalg.norm(final.r - state0.r) < 1.0  # meters
    assert np.linalg.norm(final.v - state0.v) < 1e-3  # m/s


def test_propagator_step_matches_propagate():
    a = 7000e3
    v_circ = np.sqrt(MU_EARTH / a)
    state0 = StateVector(r=[a, 0, 0], v=[0, v_circ, 0], epoch=EPOCH)

    prop = Propagator(TwoBodyForce())
    dt = 300.0
    via_propagate = prop.propagate(state0, (0.0, dt), dt=1.0).final_state
    via_step = prop.step(state0, dt, substeps=300)

    assert np.linalg.norm(via_propagate.r - via_step.r) < 10.0


def test_j2_secular_raan_drift_matches_analytical_rate():
    """Numerically observed nodal regression vs. the analytical J2 rate.

    Omega_dot = -(3/2) * n * J2 * (Re/p)^2 * cos(i)
    """
    a = 7000e3
    e = 0.001
    i = np.deg2rad(60.0)
    el0 = OrbitalElements(a=a, e=e, i=i, raan=0.0, argp=0.0, nu=0.0, epoch=EPOCH)
    state0 = coe_to_rv(el0, MU_EARTH)

    n = el0.mean_motion
    p = el0.semi_latus_rectum
    raan_dot_analytical = -1.5 * n * J2 * (R_EARTH / p) ** 2 * np.cos(i)

    T = el0.period
    n_orbits = 40
    force = two_body_j2()
    prop = Propagator(force, DormandPrince54Integrator())
    traj = prop.propagate(state0, (0.0, n_orbits * T), tol=1e-10)

    # Sample RAAN at each of several points and linear-fit the secular slope.
    sample_times = np.linspace(0, n_orbits * T, n_orbits + 1)
    raans = []
    for st in sample_times:
        idx = int(np.searchsorted(traj.times, st))
        idx = min(idx, len(traj.times) - 1)
        coe = rv_to_coe(traj.state_at(idx), MU_EARTH)
        raans.append(coe.raan)

    raans = np.unwrap(np.array(raans))
    slope, _ = np.polyfit(sample_times, raans, 1)

    rel_err = abs(slope - raan_dot_analytical) / abs(raan_dot_analytical)
    assert rel_err < 0.05  # within a few percent, per roadmap validation target


def test_j2_force_zero_at_pole_has_no_xy_component():
    force = J2Force()
    a = force.acceleration(np.array([0.0, 0.0, 7000e3]), np.zeros(3), 0.0)
    assert abs(a[0]) < 1e-12
    assert abs(a[1]) < 1e-12
