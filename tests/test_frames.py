from datetime import datetime, timezone

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from aphrodite.frames import gmst_from_epoch, rotation_eci_to_ecef, rotation_pqw_to_eci


@given(
    raan=st.floats(min_value=0, max_value=2 * np.pi, allow_nan=False),
    i=st.floats(min_value=0, max_value=np.pi, allow_nan=False),
    argp=st.floats(min_value=0, max_value=2 * np.pi, allow_nan=False),
)
@settings(max_examples=100)
def test_pqw_to_eci_rotation_is_orthonormal(raan, i, argp):
    R = rotation_pqw_to_eci(raan, i, argp)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-9)


@given(gmst=st.floats(min_value=0, max_value=2 * np.pi, allow_nan=False))
@settings(max_examples=50)
def test_eci_to_ecef_rotation_is_orthonormal(gmst):
    R = rotation_eci_to_ecef(gmst)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-12)


def test_gmst_at_j2000_matches_known_reference():
    # J2000.0 epoch (2000-01-01 12:00 UTC) GMST ~= 280.4606 deg (Vallado).
    epoch = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    gmst = gmst_from_epoch(epoch)
    gmst_deg = np.rad2deg(gmst)
    # 1 arcsecond = 1/3600 deg
    assert abs(gmst_deg - 280.4606) < (1.0 / 3600.0) * 5  # small margin over 1 arcsec
