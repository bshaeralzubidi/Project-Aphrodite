import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aphrodite.kepler import (
    KeplerConvergenceError,
    eccentric_to_mean_anomaly,
    eccentric_to_true_anomaly,
    mean_to_true_anomaly,
    solve_kepler_equation,
    true_to_eccentric_anomaly,
    true_to_mean_anomaly,
)


def test_solve_kepler_circular():
    # e=0 => E == M exactly.
    for M in np.linspace(0, 2 * np.pi, 20, endpoint=False):
        E = solve_kepler_equation(M, 0.0)
        assert E == pytest.approx(M, abs=1e-10)


def test_solve_kepler_known_case():
    # Classic textbook check case: M=235.4 deg, e=0.4 -> E ~ 220.512 deg (Curtis-style)
    M = np.deg2rad(235.4)
    e = 0.4
    E = solve_kepler_equation(M, e)
    # Verify by re-substitution rather than a memorized output value.
    assert (E - e * np.sin(E)) % (2 * np.pi) == pytest.approx(M % (2 * np.pi), abs=1e-9)


def test_solve_kepler_high_eccentricity_converges():
    for e in [0.9, 0.95, 0.99]:
        for M in np.linspace(0.001, 2 * np.pi - 0.001, 15):
            E = solve_kepler_equation(M, e, tol=1e-12, max_iter=100)
            assert (E - e * np.sin(E)) % (2 * np.pi) == pytest.approx(M % (2 * np.pi), abs=1e-8)


def test_solve_kepler_rejects_hyperbolic_eccentricity():
    with pytest.raises(ValueError):
        solve_kepler_equation(1.0, 1.2)


def test_solve_kepler_raises_on_non_convergence():
    with pytest.raises(KeplerConvergenceError):
        solve_kepler_equation(2.5, 0.9, tol=1e-15, max_iter=1)


def test_eccentric_to_mean_anomaly_matches_keplers_equation():
    E, e = 1.234, 0.3
    M = eccentric_to_mean_anomaly(E, e)
    assert M == pytest.approx(E - e * np.sin(E), abs=1e-12)


@given(
    e=st.floats(min_value=0.0, max_value=0.99, allow_nan=False),
    nu=st.floats(min_value=0.0, max_value=2 * np.pi, allow_nan=False, exclude_max=True),
)
@settings(max_examples=500)
def test_anomaly_round_trip(e: float, nu: float):
    M = true_to_mean_anomaly(nu, e)
    nu_back = mean_to_true_anomaly(M, e)
    # Handle the 0/2pi wrap boundary.
    diff = min(abs(nu - nu_back), abs(nu - nu_back + 2 * np.pi), abs(nu - nu_back - 2 * np.pi))
    assert diff < 1e-6


@given(
    e=st.floats(min_value=0.0, max_value=0.99, allow_nan=False),
    E=st.floats(min_value=0.0, max_value=2 * np.pi, allow_nan=False, exclude_max=True),
)
@settings(max_examples=500)
def test_eccentric_true_anomaly_round_trip(e: float, E: float):
    nu = eccentric_to_true_anomaly(E, e)
    E_back = true_to_eccentric_anomaly(nu, e)
    diff = min(abs(E - E_back), abs(E - E_back + 2 * np.pi), abs(E - E_back - 2 * np.pi))
    assert diff < 1e-6
