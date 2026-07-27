# API Reference

Project Aphrodite's public API is organized by concern:

| Module | Contents |
|---|---|
| `aphrodite.constants` | SI physical/geodetic constants (`MU_EARTH`, `R_EARTH`, `J2`-`J4`, ...) |
| `aphrodite.elements` | `OrbitalElements` -- classical orbital elements dataclass |
| `aphrodite.state` | `StateVector` -- frame-tagged Cartesian state |
| `aphrodite.frames` | `Frame` enum, rotation matrices, GMST |
| `aphrodite.kepler` | Kepler's-equation solver, anomaly conversions |
| `aphrodite.conversions` | `coe_to_rv` / `rv_to_coe` |
| `aphrodite.propagation.forces` | `ForceModel` protocol, `TwoBodyForce`, `J2Force`, `J3Force`, `J4Force`, `CompositeForceModel` |
| `aphrodite.propagation.integrators` | `RK4Integrator`, `DormandPrince54Integrator`, `adaptive_integrate` |
| `aphrodite.propagation.propagator` | `Propagator`, `Trajectory` |
| `aphrodite.maneuvers.hohmann` | `hohmann_transfer`, plane-change delta-v |
| `aphrodite.maneuvers.lambert` | `lambert_universal`, Stumpff functions |
| `aphrodite.maneuvers.budget` | `Burn`, `ManeuverPlanner`, `DeltaVBudget`, Tsiolkovsky propellant estimate |
| `aphrodite.telemetry.schemas` | `TelemetryFrame`, `SatelliteConfig` (Pydantic contracts) |
| `aphrodite.telemetry.connection_manager` | `ConnectionManager` |
| `aphrodite.telemetry.server` | FastAPI app, `SimulationState`, WebSocket + REST endpoints |
| `aphrodite.viz.groundtrack` | ECI/ECEF/WGS84-geodetic conversions, ground-track generation |
| `aphrodite.viz.plot3d` | 3D Plotly trajectory visualization |

Every module docstring states its unit convention and any documented
degenerate-case handling; see [Theory](../theory.md) for the underlying
mathematics.
