"""The propagator: wires a ForceModel + Integrator to a StateVector.

Internally vectorizable for batch propagation (important for the Day-4
telemetry server, which may run several satellites concurrently) --
`Trajectory.states` is a plain (N, 6) array, so downstream consumers
(viz, telemetry) never need to know which integrator produced it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from ..frames import Frame
from ..state import StateVector
from .forces import ForceModel
from .integrators import DormandPrince54Integrator, Integrator, RK4Integrator, adaptive_integrate


@dataclass(frozen=True)
class Trajectory:
    """A propagated trajectory: parallel arrays of simulation time and state."""

    times: np.ndarray  # shape (N,), seconds since `epoch`
    states: np.ndarray  # shape (N, 6): [x, y, z, vx, vy, vz]
    epoch: datetime
    frame: Frame = Frame.ECI

    def state_at(self, index: int) -> StateVector:
        y = self.states[index]
        t = float(self.times[index])
        return StateVector.from_array(y, self.epoch + timedelta(seconds=t), frame=self.frame)

    @property
    def final_state(self) -> StateVector:
        return self.state_at(-1)

    @property
    def initial_state(self) -> StateVector:
        return self.state_at(0)


class Propagator:
    """Propagates a `StateVector` forward under a given `ForceModel`."""

    def __init__(self, force_model: ForceModel, integrator: Integrator | None = None):
        self.force_model = force_model
        self.integrator = integrator if integrator is not None else RK4Integrator()

    def _derivative(self, t: float, y: np.ndarray) -> np.ndarray:
        r, v = y[:3], y[3:]
        a = self.force_model.acceleration(r, v, t)
        return np.concatenate([v, a])

    def propagate(
        self,
        initial_state: StateVector,
        t_span: tuple[float, float],
        dt: float | None = None,
        tol: float = 1e-9,
    ) -> Trajectory:
        """Propagate from t_span[0] to t_span[1] (seconds, relative to epoch).

        If `dt` is given, fixed-step integration is used (stepping by
        exactly `dt`, with a final partial step to land exactly on
        t_span[1]). If `dt` is None, adaptive Dormand-Prince integration
        is used regardless of the configured `self.integrator`.
        """
        y0 = initial_state.as_array()
        t0, t1 = t_span

        if dt is None:
            times, states = adaptive_integrate(
                self._derivative,
                t0,
                y0,
                t1,
                h0=min(60.0, abs(t1 - t0) or 60.0),
                tol=tol,
                integrator=DormandPrince54Integrator(),
            )
            return Trajectory(
                times=times, states=states, epoch=initial_state.epoch, frame=initial_state.frame
            )

        t_list: list[float] = [t0]
        y_list: list[np.ndarray] = [y0]
        t, y = t0, y0
        direction = 1.0 if t1 >= t0 else -1.0
        step_h = direction * abs(dt)
        while (direction > 0 and t < t1) or (direction < 0 and t > t1):
            h = step_h
            if (direction > 0 and t + h > t1) or (direction < 0 and t + h < t1):
                h = t1 - t
            y, _ = self.integrator.step(self._derivative, t, y, h)
            t += h
            t_list.append(t)
            y_list.append(y)

        return Trajectory(
            times=np.array(t_list),
            states=np.array(y_list),
            epoch=initial_state.epoch,
            frame=initial_state.frame,
        )

    def step(self, state: StateVector, dt: float, substeps: int = 8) -> StateVector:
        """Advance a single `StateVector` forward by `dt` seconds.

        Used by the real-time telemetry loop (Day 4), where each tick
        advances simulation time by a possibly large `dt` (compressed
        real-time multiplier). Internally sub-steps to keep each RK4
        (or configured integrator) step small relative to orbital
        dynamics.
        """
        y = state.as_array()
        t = 0.0
        h = dt / max(1, substeps)
        for _ in range(max(1, substeps)):
            y, _ = self.integrator.step(self._derivative, t, y, h)
            t += h
        return StateVector.from_array(y, state.epoch + timedelta(seconds=dt), frame=state.frame)
