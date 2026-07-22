from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from aphrodite.constants import MU_EARTH
from aphrodite.conversions import coe_to_rv, rv_to_coe
from aphrodite.elements import OrbitalElements
from aphrodite.maneuvers.budget import Burn, ManeuverPlanner, propellant_mass_required
from aphrodite.maneuvers.hohmann import combined_plane_change_dv, hohmann_transfer, plane_change_dv
from aphrodite.maneuvers.lambert import (
    LambertGeometryError,
    lambert_universal,
    stumpff_c,
    stumpff_s,
)
from aphrodite.propagation.forces import TwoBodyForce
from aphrodite.propagation.integrators import DormandPrince54Integrator
from aphrodite.propagation.propagator import Propagator
from aphrodite.state import StateVector

EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def test_stumpff_functions_at_zero_match_taylor_limits():
    assert stumpff_c(0.0) == pytest.approx(0.5)
    assert stumpff_s(0.0) == pytest.approx(1.0 / 6.0)


def test_stumpff_continuity_across_zero():
    # C(z) = 1/2 - z/24 + O(z^2), S(z) = 1/6 - z/120 + O(z^2): the first-order
    # term means C(eps) - C(-eps) ~ eps/12, not O(eps^2) -- tolerance below
    # reflects that linear term rather than assuming a flat extremum at z=0.
    eps = 1e-4
    assert stumpff_c(-eps) == pytest.approx(stumpff_c(eps), abs=2e-5)
    assert stumpff_s(-eps) == pytest.approx(stumpff_s(eps), abs=2e-5)


def test_hohmann_transfer_leo_to_geo_known_relation():
    r1 = 6678e3  # ~300 km altitude LEO
    r2 = 42164e3  # GEO
    result = hohmann_transfer(r1, r2, MU_EARTH)
    assert result.dv1 > 0
    assert result.dv2 > 0
    assert result.dv_total == pytest.approx(result.dv1 + result.dv2)
    # Transfer time should be a few hours for a LEO->GEO Hohmann transfer.
    assert 3600 * 4 < result.tof < 3600 * 8


def test_hohmann_vs_numerical_propagation():
    r1, r2 = 7000e3, 10000e3
    result = hohmann_transfer(r1, r2, MU_EARTH)

    v1_circ = np.sqrt(MU_EARTH / r1)
    state0 = StateVector(r=[r1, 0, 0], v=[0, v1_circ + result.dv1, 0], epoch=EPOCH)

    prop = Propagator(TwoBodyForce(), DormandPrince54Integrator())
    traj = prop.propagate(state0, (0.0, result.tof), tol=1e-12)

    apogee = np.linalg.norm(traj.final_state.r)
    assert abs(apogee - r2) < 1e3  # within 1 km


def test_plane_change_dv_matches_law_of_cosines():
    v = 7500.0
    di = np.deg2rad(10.0)
    dv = plane_change_dv(v, di)
    assert dv == pytest.approx(2 * v * np.sin(di / 2))

    combined = combined_plane_change_dv(v, v, di)
    assert combined == pytest.approx(dv)  # v1==v2 reduces to the pure plane-change formula


def test_lambert_round_trip_against_propagated_arc():
    a, e, i = 8000e3, 0.05, np.deg2rad(30.0)
    el0 = OrbitalElements(a=a, e=e, i=i, raan=0.1, argp=0.2, nu=0.0, epoch=EPOCH)
    state0 = coe_to_rv(el0, MU_EARTH)

    tof = el0.period / 6.0
    prop = Propagator(TwoBodyForce(), DormandPrince54Integrator())
    traj = prop.propagate(state0, (0.0, tof), tol=1e-13)
    state1 = traj.final_state

    v1_lambert, v2_lambert = lambert_universal(state0.r, state1.r, tof, MU_EARTH)

    assert np.linalg.norm(v1_lambert - state0.v) < 1e-3  # m/s
    assert np.linalg.norm(v2_lambert - state1.v) < 1e-3  # m/s


def test_lambert_degenerate_180_degree_transfer_raises_typed_exception():
    r1 = np.array([7000e3, 0.0, 0.0])
    r2 = np.array([-7000e3, 0.0, 0.0])  # delta_nu == pi
    with pytest.raises(LambertGeometryError):
        lambert_universal(r1, r2, 3600.0, MU_EARTH)


def test_maneuver_planner_hohmann_budget_matches_analytical():
    r1, r2 = 7000e3, 9000e3
    result = hohmann_transfer(r1, r2, MU_EARTH)

    state0 = StateVector(r=[r1, 0, 0], v=[0, np.sqrt(MU_EARTH / r1), 0], epoch=EPOCH)
    burn1 = Burn(dv_vector=[0, result.dv1, 0], epoch=EPOCH)
    burn2 = Burn(dv_vector=[0, result.dv2, 0], epoch=EPOCH + timedelta(seconds=result.tof))

    prop = Propagator(TwoBodyForce(), DormandPrince54Integrator())
    planner = ManeuverPlanner(prop, MU_EARTH)
    traj, budget = planner.execute(state0, [burn1, burn2], t_end=result.tof + 10.0, dt=5.0)

    assert budget.total_dv == pytest.approx(result.dv_total, rel=1e-6)

    coe_final = rv_to_coe(traj.final_state, MU_EARTH)
    assert coe_final.a == pytest.approx(r2, rel=1e-3)
    assert coe_final.e == pytest.approx(0.0, abs=1e-3)


def test_propellant_mass_required_tsiolkovsky():
    m0 = 1000.0
    isp = 300.0
    dv = 1500.0
    dm = propellant_mass_required(dv, m0, isp)
    assert 0 < dm < m0
    # sanity re-derivation
    expected = m0 * (1 - np.exp(-dv / (isp * 9.80665)))
    assert dm == pytest.approx(expected)
