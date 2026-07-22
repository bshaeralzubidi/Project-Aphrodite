from datetime import datetime, timezone

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from aphrodite.constants import MU_EARTH
from aphrodite.propagation.forces import TwoBodyForce
from aphrodite.propagation.integrators import DormandPrince54Integrator, RK4Integrator
from aphrodite.propagation.propagator import Propagator
from aphrodite.state import StateVector

EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _leo_circular_state() -> StateVector:
    a = 7000e3
    v_circ = np.sqrt(MU_EARTH / a)
    return StateVector(r=[a, 0, 0], v=[0, v_circ, 0], epoch=EPOCH)


def _period(a: float) -> float:
    return 2 * np.pi * np.sqrt(a**3 / MU_EARTH)


def test_rk4_dp54_scipy_agree_over_one_orbit():
    state0 = _leo_circular_state()
    T = _period(7000e3)
    force = TwoBodyForce()

    prop_rk4 = Propagator(force, RK4Integrator())
    traj_rk4 = prop_rk4.propagate(state0, (0.0, T), dt=1.0)

    prop_dp54 = Propagator(force, DormandPrince54Integrator())
    traj_dp54 = prop_dp54.propagate(state0, (0.0, T), tol=1e-12)

    def deriv(t, y):
        r, v = y[:3], y[3:]
        a = force.acceleration(r, v, t)
        return np.concatenate([v, a])

    sol = solve_ivp(deriv, (0.0, T), state0.as_array(), method="DOP853", rtol=1e-13, atol=1e-6)

    r_rk4 = traj_rk4.final_state.r
    r_dp54 = traj_dp54.final_state.r
    r_scipy = sol.y[:3, -1]

    assert np.linalg.norm(r_rk4 - r_scipy) < 1.0  # meters
    assert np.linalg.norm(r_dp54 - r_scipy) < 1.0  # meters


def test_rk4_order_of_accuracy():
    """Halving the step size should shrink RK4 error by ~2^4 = 16x."""
    state0 = _leo_circular_state()
    T = _period(7000e3) / 20  # short arc, avoid full-orbit error saturation
    force = TwoBodyForce()

    def deriv(t, y):
        r, v = y[:3], y[3:]
        a = force.acceleration(r, v, t)
        return np.concatenate([v, a])

    reference = solve_ivp(
        deriv, (0.0, T), state0.as_array(), method="DOP853", rtol=1e-13, atol=1e-8
    ).y[:, -1]

    errors = []
    for dt in (20.0, 10.0, 5.0):
        prop = Propagator(force, RK4Integrator())
        traj = prop.propagate(state0, (0.0, T), dt=dt)
        errors.append(np.linalg.norm(traj.final_state.as_array() - reference))

    ratio_1 = errors[0] / errors[1]
    ratio_2 = errors[1] / errors[2]
    # Expect ~16x reduction per halving; allow generous margin for a coarse test.
    assert 8.0 < ratio_1 < 32.0
    assert 8.0 < ratio_2 < 32.0


def test_dp54_error_estimate_decreases_with_step_size():
    state0 = _leo_circular_state()
    force = TwoBodyForce()
    integ = DormandPrince54Integrator()

    def deriv(t, y):
        r, v = y[:3], y[3:]
        a = force.acceleration(r, v, t)
        return np.concatenate([v, a])

    y0 = state0.as_array()
    _, err_big = integ.step(deriv, 0.0, y0, 100.0)
    _, err_small = integ.step(deriv, 0.0, y0, 10.0)
    assert err_small < err_big
