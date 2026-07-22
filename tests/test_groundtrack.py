from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from aphrodite.constants import MU_EARTH, R_EARTH
from aphrodite.propagation.propagator import Trajectory
from aphrodite.viz.groundtrack import (
    ecef_to_geodetic,
    eci_to_ecef,
    generate_ground_track,
    geodetic_to_ecef,
)

EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


@given(
    lat=st.floats(min_value=-np.pi / 2 + 1e-6, max_value=np.pi / 2 - 1e-6, allow_nan=False),
    lon=st.floats(min_value=-np.pi, max_value=np.pi, allow_nan=False),
    alt=st.floats(min_value=-1000.0, max_value=2_000_000.0, allow_nan=False),
)
@settings(max_examples=1000)
def test_wgs84_round_trip(lat, lon, alt):
    ecef = geodetic_to_ecef(lat, lon, alt)
    lat2, lon2, alt2 = ecef_to_geodetic(ecef)
    ecef2 = geodetic_to_ecef(lat2, lon2, alt2)
    assert np.linalg.norm(ecef - ecef2) < 1.0  # sub-meter round trip


def test_wgs84_round_trip_poles():
    for lat in (np.pi / 2 - 1e-9, -np.pi / 2 + 1e-9):
        ecef = geodetic_to_ecef(lat, 0.0, 500_000.0)
        lat2, lon2, alt2 = ecef_to_geodetic(ecef)
        assert abs(alt2 - 500_000.0) < 1.0


def test_eci_to_ecef_preserves_magnitude():
    r_eci = np.array([7000e3, 0.0, 0.0])
    r_ecef = eci_to_ecef(r_eci, EPOCH)
    assert np.linalg.norm(r_ecef) == pytest.approx(np.linalg.norm(r_eci), rel=1e-9)


def _equatorial_trajectory_crossing_seam() -> Trajectory:
    # A satellite in a low equatorial orbit will cross the +/-180 deg
    # longitude seam every orbit (Earth rotation aside) -- build a
    # synthetic ground track that does exactly that.
    n = 50
    times = np.linspace(0, 6000, n)
    a = R_EARTH + 500e3
    states = []
    for t in times:
        theta = 2 * np.pi * t / 6000  # one full revolution over the sample window
        r = a * np.array([np.cos(theta), np.sin(theta), 0.0])
        v = np.zeros(3)
        states.append(np.concatenate([r, v]))
    return Trajectory(times=times, states=np.array(states), epoch=EPOCH)


def test_ground_track_longitude_wrap_has_no_spurious_line():
    traj = _equatorial_trajectory_crossing_seam()
    df = generate_ground_track(traj)

    # The true (wrapped) longitude must show at least one large jump,
    # since the orbit crosses the seam.
    raw_jumps = np.abs(np.diff(df["lon_deg"].to_numpy()))
    assert raw_jumps.max() > 180.0

    # But the plotting-safe column must break (NaN) at every such jump:
    # for every pair of *adjacent* samples (not "adjacent after dropping
    # NaNs", which would just skip over the break) that are both finite,
    # the jump must be < 180 deg -- a NaN at the seam severs the line
    # there instead of connecting across it.
    lon_plot = df["lon_plot_deg"].to_numpy()
    finite = ~np.isnan(lon_plot)
    both_finite = finite[:-1] & finite[1:]
    diffs = np.abs(np.diff(lon_plot))
    assert diffs[both_finite].max() < 180.0
    assert np.isnan(lon_plot).sum() > 0
