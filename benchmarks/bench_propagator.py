"""Propagator performance benchmarks: RK4 vs. DP54 vs. scipy DOP853.

Run with: uv run pytest benchmarks/ --benchmark-only --benchmark-json=bench.json

Workload is scaled down from a literal "100-orbit" LEO propagation (which
would dominate CI wall-clock) to 10 orbits at a fixed 5 s step -- still
representative of steps/sec throughput, just bounded for CI.
"""

from datetime import UTC, datetime

import numpy as np
from scipy.integrate import solve_ivp

from aphrodite.constants import MU_EARTH
from aphrodite.propagation.forces import TwoBodyForce
from aphrodite.propagation.integrators import DormandPrince54Integrator, RK4Integrator
from aphrodite.propagation.propagator import Propagator
from aphrodite.state import StateVector

EPOCH = datetime(2000, 1, 1, tzinfo=UTC)
A_LEO = 7000e3
N_ORBITS = 10
DT_FIXED = 5.0


def _leo_state() -> StateVector:
    v_circ = np.sqrt(MU_EARTH / A_LEO)
    return StateVector(r=[A_LEO, 0, 0], v=[0, v_circ, 0], epoch=EPOCH)


def _period() -> float:
    return 2 * np.pi * np.sqrt(A_LEO**3 / MU_EARTH)


def test_bench_rk4(benchmark):
    state0 = _leo_state()
    force = TwoBodyForce()
    prop = Propagator(force, RK4Integrator())
    T = N_ORBITS * _period()
    result = benchmark(prop.propagate, state0, (0.0, T), DT_FIXED)
    assert len(result.times) > 1


def test_bench_dp54(benchmark):
    state0 = _leo_state()
    force = TwoBodyForce()
    prop = Propagator(force, DormandPrince54Integrator())
    T = N_ORBITS * _period()
    result = benchmark(prop.propagate, state0, (0.0, T))
    assert len(result.times) > 1


def test_bench_scipy_dop853(benchmark):
    state0 = _leo_state()
    force = TwoBodyForce()
    T = N_ORBITS * _period()

    def deriv(t, y):
        r, v = y[:3], y[3:]
        a = force.acceleration(r, v, t)
        return np.concatenate([v, a])

    def run():
        return solve_ivp(deriv, (0.0, T), state0.as_array(), method="DOP853", rtol=1e-10, atol=1e-6)

    result = benchmark(run)
    assert result.success
