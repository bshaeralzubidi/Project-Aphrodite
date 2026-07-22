"""Maneuver sequencing and delta-v budgeting.

`ManeuverPlanner` orchestrates a sequence of impulsive `Burn`s (specified
in the local RTN frame -- see `frames.rotation_eci_to_rtn`), applies them
to a propagated `Trajectory`, and reports a `DeltaVBudget` including a
Tsiolkovsky propellant-mass estimate -- a small systems-engineering
extra on top of the pure astrodynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from ..constants import MU_EARTH
from ..frames import rotation_eci_to_rtn
from ..propagation.propagator import Propagator, Trajectory
from ..state import StateVector

G0 = 9.80665  # m/s^2, standard gravity (for Tsiolkovsky's equation)


@dataclass(frozen=True)
class Burn:
    """An impulsive delta-v, expressed in the local RTN frame at `epoch`."""

    dv_vector: np.ndarray  # m/s, [radial, transverse, normal]
    epoch: datetime

    def __post_init__(self) -> None:
        dv = np.asarray(self.dv_vector, dtype=float).reshape(3)
        object.__setattr__(self, "dv_vector", dv)

    @property
    def magnitude(self) -> float:
        return float(np.linalg.norm(self.dv_vector))


@dataclass(frozen=True)
class DeltaVBudget:
    """Summary of a maneuver sequence's cost."""

    total_dv: float  # m/s
    per_burn_dv: list  # list[float], m/s, one per burn in sequence order
    propellant_mass_kg: float | None = None


class ManeuverPlanner:
    """Applies a sequence of impulsive burns to a propagated trajectory."""

    def __init__(self, propagator: Propagator, mu: float = MU_EARTH):
        self.propagator = propagator
        self.mu = mu

    def apply_burn(self, state: StateVector, burn: Burn) -> StateVector:
        """Apply an RTN-frame delta-v to a state, returning the post-burn state."""
        R_eci_to_rtn = rotation_eci_to_rtn(state)
        dv_eci = R_eci_to_rtn.T @ burn.dv_vector  # RTN -> ECI (rotation is orthonormal)
        return StateVector(r=state.r, v=state.v + dv_eci, epoch=state.epoch, frame=state.frame)

    def execute(
        self, initial_state: StateVector, burns: list[Burn], t_end: float, dt: float = 10.0
    ) -> tuple[Trajectory, DeltaVBudget]:
        """Propagate `initial_state`, applying each burn at its epoch.

        `t_end` is seconds since `initial_state.epoch`. Burns are applied
        in ascending epoch order; each burn instantaneously changes
        velocity only (impulsive-maneuver assumption).
        """
        burns_sorted = sorted(burns, key=lambda b: b.epoch)

        all_times: list[float] = []
        all_states: list[np.ndarray] = []
        current_state = initial_state
        current_t = 0.0

        for burn in burns_sorted:
            burn_t = (burn.epoch - initial_state.epoch).total_seconds()
            if burn_t < current_t:
                raise ValueError("Burn epoch precedes current propagation time.")
            if burn_t > current_t:
                seg = self.propagator.propagate(current_state, (current_t, burn_t), dt=dt)
                offset = 0 if not all_times else 1  # avoid duplicating the seam sample
                all_times.extend((seg.times[offset:] ).tolist())
                all_states.extend(seg.states[offset:].tolist())
                current_state = seg.final_state
            current_state = self.apply_burn(current_state, burn)
            current_t = burn_t

        if t_end > current_t:
            seg = self.propagator.propagate(current_state, (current_t, t_end), dt=dt)
            offset = 0 if not all_times else 1
            all_times.extend(seg.times[offset:].tolist())
            all_states.extend(seg.states[offset:].tolist())

        trajectory = Trajectory(
            times=np.array(all_times),
            states=np.array(all_states),
            epoch=initial_state.epoch,
            frame=initial_state.frame,
        )

        per_burn_dv = [b.magnitude for b in burns_sorted]
        total_dv = float(sum(per_burn_dv))
        return trajectory, DeltaVBudget(total_dv=total_dv, per_burn_dv=per_burn_dv)


def propellant_mass_required(dv: float, m0: float, isp: float, g0: float = G0) -> float:
    """Tsiolkovsky rocket equation: propellant mass for a given total delta-v.

    delta_m = m0 * (1 - exp(-dv / (Isp * g0)))
    """
    if m0 <= 0 or isp <= 0:
        raise ValueError("m0 and isp must be positive.")
    return float(m0 * (1.0 - np.exp(-dv / (isp * g0))))
