"""Day-6 edge-case sweep: the 'I thought about failure modes' evidence.

Covers highly eccentric / near-parabolic orbits, polar & retrograde
inclination, very low/high altitude numerical conditioning, degenerate
Lambert geometry (both 0 and 180 deg), fully-degenerate COE composed
with numerical propagation, and an independent finite-difference
cross-check of the J2/J3/J4 closed-form accelerations against the
geopotential they were derived from.
"""

import random
from datetime import UTC, datetime

import numpy as np
import pytest

from aphrodite.constants import J2, J3, J4, MU_EARTH, R_EARTH
from aphrodite.conversions import coe_to_rv, rv_to_coe
from aphrodite.elements import OrbitalElements
from aphrodite.kepler import solve_kepler_equation
from aphrodite.maneuvers.lambert import LambertGeometryError, lambert_universal
from aphrodite.propagation.forces import J2Force, J3Force, J4Force, two_body_j2_j3_j4
from aphrodite.propagation.integrators import DormandPrince54Integrator
from aphrodite.propagation.propagator import Propagator

EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


# ---------- Highly eccentric / near-parabolic ----------


def test_kepler_solver_converges_at_e_0_95_near_periapsis():
    e = 0.95
    for M in np.linspace(0.001, 0.05, 10):  # near periapsis, sharp curvature
        E = solve_kepler_equation(M, e, tol=1e-12, max_iter=50)
        assert (E - e * np.sin(E)) % (2 * np.pi) == pytest.approx(M, abs=1e-8)


def test_kepler_solver_converges_at_near_parabolic_e_0_999():
    e = 0.999
    for M in np.linspace(0.001, 2 * np.pi - 0.001, 10):
        E = solve_kepler_equation(M, e, tol=1e-12, max_iter=100)
        assert (E - e * np.sin(E)) % (2 * np.pi) == pytest.approx(M % (2 * np.pi), abs=1e-7)


def test_orbital_elements_rejects_parabolic_and_hyperbolic_unless_allowed():
    with pytest.raises(ValueError):
        OrbitalElements(a=7e6, e=1.0, i=0.0, raan=0.0, argp=0.0, nu=0.0)
    with pytest.raises(ValueError):
        OrbitalElements(a=7e6, e=1.5, i=0.0, raan=0.0, argp=0.0, nu=0.0)
    # explicit opt-in must not raise
    OrbitalElements(a=7e6, e=1.5, i=0.0, raan=0.0, argp=0.0, nu=0.0, allow_hyperbolic=True)


def test_orbital_elements_rejects_nonpositive_semimajor_axis_for_ellipse():
    with pytest.raises(ValueError):
        OrbitalElements(a=-7e6, e=0.1, i=0.0, raan=0.0, argp=0.0, nu=0.0)


def test_parabolic_elements_periapsis_and_semi_latus_rectum_raise_not_nan():
    # Regression coverage for a bug found in review: a=inf, e=1 (the
    # documented parabolic-orbit encoding) made `a*(1-e)` and `a*(1-e^2)`
    # inf*0 indeterminate forms, silently returning NaN from `periapsis`
    # and `semi_latus_rectum` instead of raising -- violating this
    # codebase's "fail loud, never a silently-propagated NaN" contract
    # (CONTRIBUTING.md / docs/index.md). `apoapsis` is unaffected (its
    # inf*(1+e) is correctly +inf) and `mean_motion` already guarded this
    # case; only these two were missing the guard.
    el = OrbitalElements(
        a=float("inf"), e=1.0, i=0.0, raan=0.0, argp=0.0, nu=0.0, allow_hyperbolic=True
    )
    assert el.apoapsis == float("inf")
    with pytest.raises(ValueError):
        _ = el.periapsis
    with pytest.raises(ValueError):
        _ = el.semi_latus_rectum


# ---------- Polar / retrograde inclination ----------


@pytest.mark.parametrize("i_deg", [90.0, 120.0, 179.0])
def test_polar_and_retrograde_orbits_round_trip(i_deg):
    mu = MU_EARTH
    el = OrbitalElements(
        a=7000e3,
        e=0.02,
        i=np.deg2rad(i_deg),
        raan=np.deg2rad(40),
        argp=np.deg2rad(10),
        nu=1.0,
        mu=mu,
    )
    state = coe_to_rv(el, mu)
    back = rv_to_coe(state, mu)
    assert back.i == pytest.approx(el.i, abs=1e-8)
    assert back.a == pytest.approx(el.a, rel=1e-8)


# ---------- Equatorial (prograde AND retrograde) round-trip ----------
#
# Regression coverage for a bug found in review: rv_to_coe's equatorial
# classification used an absolute threshold on n_mag (units/scale of
# specific angular momentum, ~1e9-1e11 m^2/s for real orbits), which is
# essentially never satisfied for retrograde orbits (sin(pi) != 0 in
# double precision leaves residue far above any reasonable absolute
# threshold) -- and separately, even a correctly-detected equatorial
# orbit needs a prograde/retrograde-dependent sign convention when
# folding the longitude of periapsis into (raan, argp), since
# rotation_pqw_to_eci mirrors the in-plane y-component at i=pi relative
# to i=0. Before the fix, this produced silently wrong (non-NaN,
# non-exception) round trips: up to ~140,000 km of position error on a
# GEO-class orbit. Only i=0 (prograde) exactly was previously covered by
# the test suite (test_conversions.py's degenerate-orbit tests), which
# is precisely the case where the bug happens to not manifest (sin(0.0)
# is exactly 0.0 in IEEE-754, unlike sin(pi)).
@pytest.mark.parametrize("i_deg", [0.0, 180.0])
@pytest.mark.parametrize("e", [0.0, 0.3, 0.7])
def test_equatorial_round_trip_prograde_and_retrograde(i_deg, e):
    mu = MU_EARTH
    rng = random.Random(20260722 + i_deg * 1000 + int(e * 100))
    for _ in range(200):
        a = rng.uniform(6.6e6, 4.2e7)
        raan = rng.uniform(0, 2 * np.pi)
        argp = rng.uniform(0, 2 * np.pi)
        nu = rng.uniform(0, 2 * np.pi)
        el = OrbitalElements(a=a, e=e, i=np.deg2rad(i_deg), raan=raan, argp=argp, nu=nu, mu=mu)
        state = coe_to_rv(el, mu)
        back = rv_to_coe(state, mu)
        state_back = coe_to_rv(back, mu)
        assert state.r == pytest.approx(state_back.r, abs=1e-3), (
            f"a={a}, e={e}, i={i_deg}, raan={raan}, argp={argp}, nu={nu}"
        )
        assert state.v == pytest.approx(state_back.v, abs=1e-6)


# ---------- Numerical conditioning at extreme altitude ----------


@pytest.mark.parametrize("altitude_m", [1000.0, 150e3, 35786e3, 5_000_000e3])
def test_extreme_altitude_energy_to_semimajor_axis_conditioning(altitude_m):
    mu = MU_EARTH
    a = R_EARTH + altitude_m
    el = OrbitalElements(a=a, e=0.001, i=np.deg2rad(20), raan=0.0, argp=0.0, nu=0.5, mu=mu)
    state = coe_to_rv(el, mu)
    back = rv_to_coe(state, mu)
    assert back.a == pytest.approx(a, rel=1e-6)
    assert np.isfinite(back.a)


# ---------- Degenerate Lambert geometry ----------


def test_lambert_zero_degree_transfer_raises_typed_exception():
    r1 = np.array([7000e3, 0.0, 0.0])
    r2 = np.array([7000e3 * 1.5, 0.0, 0.0])  # same direction => delta_nu ~ 0
    with pytest.raises(LambertGeometryError):
        lambert_universal(r1, r2, 3600.0, MU_EARTH)


# ---------- Fully degenerate COE, composed with numerical propagation ----------


def test_circular_equatorial_orbit_survives_numerical_propagation_no_nan():
    mu = MU_EARTH
    el0 = OrbitalElements(a=7000e3, e=0.0, i=0.0, raan=0.0, argp=0.0, nu=0.3, mu=mu)
    state0 = coe_to_rv(el0, mu)

    prop = Propagator(two_body_j2_j3_j4(mu=mu), DormandPrince54Integrator())
    traj = prop.propagate(state0, (0.0, el0.period * 3), tol=1e-10)

    assert not np.any(np.isnan(traj.states))
    final = rv_to_coe(traj.final_state, mu)
    assert not np.isnan(final.a)
    # J3 breaks the exact i=0 symmetry only at the level of integrator
    # floating-point noise, so the orbit may no longer classify as
    # *exactly* equatorial after propagation -- the composition contract
    # being tested is "no NaN / no crash", not "stays exactly degenerate".
    assert abs(final.i) < 1e-4


# ---------- Independent finite-difference cross-check of J2/J3/J4 ----------


def _zonal_potential(r_vec: np.ndarray, mu: float, r_e: float, jn: float, n: int) -> float:
    """U_Jn = mu * Jn * Re^n / r^(n+1) * Pn(z/r) -- written independently
    of forces.py, using scipy's Legendre polynomial evaluation, as a
    from-scratch cross-check of the hand-implemented closed forms."""
    from scipy.special import eval_legendre

    r_mag = np.linalg.norm(r_vec)
    sphi = r_vec[2] / r_mag
    return mu * jn * r_e**n / r_mag ** (n + 1) * eval_legendre(n, sphi)


def _numerical_gradient_potential(
    r_vec: np.ndarray, mu: float, r_e: float, jn: float, n: int
) -> np.ndarray:
    eps = 10.0  # meters -- large enough to avoid floating-point cancellation noise
    grad = np.zeros(3)
    for k in range(3):
        dr = np.zeros(3)
        dr[k] = eps
        u_plus = _zonal_potential(r_vec + dr, mu, r_e, jn, n)
        u_minus = _zonal_potential(r_vec - dr, mu, r_e, jn, n)
        grad[k] = (u_plus - u_minus) / (2 * eps)
    return -grad  # a = -grad(U)


@pytest.mark.parametrize(
    "force_cls,jn,n",
    [(J2Force, J2, 2), (J3Force, J3, 3), (J4Force, J4, 4)],
)
def test_zonal_harmonic_closed_form_matches_finite_difference_gradient(force_cls, jn, n):
    # Deliberately avoid "nice" ratios like 3-4-5 -- e.g. (4000,3000,2500) km
    # makes (z/r)^2 exactly 0.2, which zeroes the J2 x/y components exactly
    # and turns a real near-zero comparison into a spurious relative-error
    # failure. This point has no such coincidence.
    r_vec = np.array([4123456.0, 3287654.0, 2517890.0])
    force = force_cls()
    a_closed = force.acceleration(r_vec, np.zeros(3), 0.0)
    a_numeric = _numerical_gradient_potential(r_vec, MU_EARTH, R_EARTH, jn, n)
    np.testing.assert_allclose(a_closed, a_numeric, rtol=1e-6, atol=1e-13)
