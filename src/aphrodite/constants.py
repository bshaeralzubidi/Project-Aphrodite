"""Physical and geodetic constants.

All units SI (meters, seconds, radians) unless explicitly suffixed
(`_deg`, `_km`). Unit discipline is enforced at every module boundary in
this codebase -- see `StateVector` / `Frame` in `state.py` for why.
"""

MU_EARTH = 3.986004418e14  # m^3/s^2 (WGS84 gravitational parameter)
R_EARTH = 6378137.0  # m, WGS84 equatorial radius
R_EARTH_POLAR = 6356752.314245  # m, WGS84 polar radius
WGS84_F = 1.0 / 298.257223563  # WGS84 flattening
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)  # WGS84 first eccentricity squared

J2 = 1.08262668e-3
J3 = -2.53266e-6
J4 = -1.61962e-6

EARTH_ROTATION_RATE = 7.2921150e-5  # rad/s (sidereal)

SECONDS_PER_DAY = 86400.0
JULIAN_DATE_J2000 = 2451545.0
