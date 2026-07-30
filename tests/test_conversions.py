from datetime import UTC, datetime

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aphrodite.conversions import CIRCULAR_TOL, EQUATORIAL_TOL, coe_to_rv, rv_to_coe
from aphrodite.elements import OrbitalElements
from aphrodite.frames import Frame
from aphrodite.state import StateVector

EPOCH = datetime(2000, 1, 1, 12, 0, 0, tzinfo=UTC)


def _coe_from_deg(d: dict, mu: float, epoch=EPOCH) -> OrbitalElements:
    return OrbitalElements(
        a=d["a_m"],
        e=d["e"],
        i=np.deg2rad(d["i_deg"]),
        raan=np.deg2rad(d["raan_deg"]),
        argp=np.deg2rad(d["argp_deg"]),
        nu=np.deg2rad(d["nu_deg"]),
        epoch=epoch,
        mu=mu,
    )


def test_vallado_worked_example(golden_vectors):
    case = golden_vectors["vallado_2_5"]
    mu = case["mu"]
    el = _coe_from_deg(case["coe_deg"], mu)
    state = coe_to_rv(el, mu)

    r_expected = np.array(case["r_m"])
    v_expected = np.array(case["v_m"])
    rtol = case["rel_tol"]

    assert state.r == pytest.approx(r_expected, rel=rtol)
    assert state.v == pytest.approx(v_expected, rel=rtol)

    # And the inverse: rv -> coe should recover the published elements.
    back = rv_to_coe(StateVector(r=r_expected, v=v_expected, epoch=EPOCH), mu)
    assert back.a == pytest.approx(case["coe_deg"]["a_m"], rel=rtol)
    assert back.e == pytest.approx(case["coe_deg"]["e"], rel=rtol)
    assert np.rad2deg(back.i) == pytest.approx(case["coe_deg"]["i_deg"], rel=rtol)


@pytest.mark.parametrize(
    "case_name",
    [
        "analytic_circular_equatorial_nu0",
        "analytic_circular_polar_nu90",
        # Regression coverage for the equatorial round-trip bug: rv_to_coe's
        # equatorial-orbit detection (n_mag <= 1e-10) never triggers for
        # realistic-magnitude retrograde orbits (n_vec's absolute scale
        # tracks h_mag, ~1e9-1e11 m^2/s, so floating-point residue from
        # sin(pi) != 0 always exceeds that absolute threshold), and even
        # once detected, folding the longitude of periapsis into
        # (raan, argp) needs a prograde/retrograde-dependent sign
        # convention (rotation_pqw_to_eci at i=pi mirrors the y-component
        # relative to i=0). Both the prograde and retrograde cases here,
        # circular and elliptical, previously round-tripped incorrectly
        # (up to ~140,000 km position error for the elliptical retrograde
        # case) without raising any exception or producing a NaN.
        "analytic_circular_equatorial_retrograde_nu50",
        "analytic_elliptical_equatorial_prograde",
        "analytic_elliptical_equatorial_retrograde",
    ],
)
def test_analytic_round_trip_tight_tolerance(golden_vectors, case_name):
    case = golden_vectors[case_name]
    mu = case["mu"]
    el = _coe_from_deg(case["coe_deg"], mu)
    state = coe_to_rv(el, mu)
    back = rv_to_coe(state, mu)
    state_back = coe_to_rv(back, mu)

    tol = case["abs_tol_m"]
    assert state.r == pytest.approx(state_back.r, abs=tol)
    assert state.v == pytest.approx(state_back.v, abs=max(tol, 1e-9))


@given(
    a=st.floats(min_value=6.6e6, max_value=4.2e7, allow_nan=False),
    e=st.floats(min_value=0.0, max_value=0.9, allow_nan=False),
    i=st.floats(min_value=0.0, max_value=np.pi, allow_nan=False),
    raan=st.floats(min_value=0.0, max_value=2 * np.pi, allow_nan=False, exclude_max=True),
    argp=st.floats(min_value=0.0, max_value=2 * np.pi, allow_nan=False, exclude_max=True),
    nu=st.floats(min_value=0.0, max_value=2 * np.pi, allow_nan=False, exclude_max=True),
)
@settings(max_examples=500, deadline=None)
def test_coe_rv_round_trip_property(a, e, i, raan, argp, nu):
    mu = 3.986004418e14
    el = OrbitalElements(a=a, e=e, i=i, raan=raan, argp=argp, nu=nu, epoch=EPOCH, mu=mu)
    state = coe_to_rv(el, mu)
    back = rv_to_coe(state, mu)

    assert back.a == pytest.approx(el.a, rel=1e-6)
    assert back.e == pytest.approx(el.e, abs=1e-8)
    assert back.i == pytest.approx(el.i, abs=1e-6)

    # raan/argp/nu are only meaningful (and round-trippable) away from the
    # degenerate boundaries; skip the angle checks near e~0 or i~0/pi where
    # the documented fallback convention (arg_latitude / true_longitude)
    # takes over instead. Reuse rv_to_coe's *actual* classification
    # constants/predicate (rather than a hand-copied approximation) so this
    # skip condition can't drift out of sync with when production actually
    # takes the degenerate branch -- a strict "i < 1e-6" here previously
    # missed the inclusive "np.sin(i) <= EQUATORIAL_TOL" boundary at
    # i == 1e-6 exactly, which Hypothesis found (i=1e-6 is a hard boundary
    # example, so it's actively likely to be tried).
    is_circular = e <= CIRCULAR_TOL
    is_equatorial = np.sin(i) <= EQUATORIAL_TOL
    if not is_circular and not is_equatorial:
        assert np.cos(back.raan) == pytest.approx(np.cos(raan), abs=1e-5)
        assert np.sin(back.raan) == pytest.approx(np.sin(raan), abs=1e-5)
        assert np.cos(back.argp) == pytest.approx(np.cos(argp), abs=1e-5)
        assert np.sin(back.argp) == pytest.approx(np.sin(argp), abs=1e-5)
        assert np.cos(back.nu) == pytest.approx(np.cos(nu), abs=1e-5)
        assert np.sin(back.nu) == pytest.approx(np.sin(nu), abs=1e-5)


def test_degenerate_circular_orbit_no_nan():
    mu = 3.986004418e14
    el = OrbitalElements(
        a=7e6, e=0.0, i=np.deg2rad(45), raan=np.deg2rad(30), argp=0.0, nu=1.0, mu=mu
    )
    state = coe_to_rv(el, mu)
    back = rv_to_coe(state, mu)
    assert not np.isnan(back.a)
    assert back.argp == 0.0
    assert back.arg_latitude is not None


def test_degenerate_equatorial_orbit_no_nan():
    mu = 3.986004418e14
    el = OrbitalElements(a=7e6, e=0.3, i=0.0, raan=0.0, argp=np.deg2rad(40), nu=1.0, mu=mu)
    state = coe_to_rv(el, mu)
    back = rv_to_coe(state, mu)
    assert not np.isnan(back.a)
    assert back.raan == 0.0
    assert back.true_longitude is not None


def test_degenerate_circular_equatorial_orbit_no_nan():
    mu = 3.986004418e14
    el = OrbitalElements(a=7e6, e=0.0, i=0.0, raan=0.0, argp=0.0, nu=2.1, mu=mu)
    state = coe_to_rv(el, mu)
    back = rv_to_coe(state, mu)
    assert not np.isnan(back.a)
    assert back.raan == 0.0
    assert back.argp == 0.0
    assert back.true_longitude is not None


def test_rv_to_coe_rejects_rectilinear_orbit():
    with pytest.raises(ValueError):
        rv_to_coe(StateVector(r=[7e6, 0, 0], v=[0, 0, 0], epoch=EPOCH), 3.986004418e14)


def test_state_vector_is_frame_tagged():
    state = StateVector(r=[7e6, 0, 0], v=[0, 7500, 0], epoch=EPOCH)
    assert state.frame == Frame.ECI
