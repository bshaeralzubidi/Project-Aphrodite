# Project Aphrodite

A high-fidelity astrodynamics engine with real-time mission-control telemetry.

Project Aphrodite implements the classical-orbital-elements / state-vector
conversion pipeline, a force-model-agnostic numerical propagator (two-body
plus J2-J4 zonal harmonics), impulsive maneuver planning (Hohmann, Lambert),
and a live WebSocket telemetry stream with a Three.js mission-control
dashboard -- all validated against textbook reference solutions.

## Where to go next

- **[Theory](theory.md)** -- the mathematical foundations: coordinate
  frames, Kepler's equation, the propagator's equations of motion, J2-J4
  perturbation formulas, Lambert's problem.
- **[API Reference](api/index.md)** -- module-by-module reference.
- The repository [README](https://github.com/) has the quickstart,
  validation tables, and benchmark results.

## Architecture

```mermaid
graph LR
    A[elements / state / frames] --> B[conversions / kepler]
    B --> C[propagation]
    C --> D[maneuvers]
    C --> E[telemetry]
    C --> F[viz]
    E --> G[frontend: mission_control.html]
```

## Design principles

- **Units discipline**: SI everywhere internally; conversions only at I/O
  boundaries.
- **Frame discipline**: every `StateVector` is frame-tagged (`Frame.ECI`,
  `Frame.ECEF`, ...); a raw array never crosses a frame boundary without an
  explicit transform.
- **Fail loud, not silent**: degenerate geometry, non-convergence, and
  out-of-range inputs raise typed exceptions -- never a silently-propagated
  `NaN`.
