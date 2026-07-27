"""3D trajectory visualization (Plotly): Earth + trajectory + optional
unperturbed two-body overlay for visual contrast against J2 perturbation.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from ..constants import MU_EARTH, R_EARTH
from ..conversions import coe_to_rv, rv_to_coe
from ..elements import OrbitalElements
from ..propagation.forces import CompositeForceModel, ForceModel, J2Force
from ..propagation.propagator import Trajectory


def _includes_j2(force_model: ForceModel | None) -> bool:
    if isinstance(force_model, J2Force):
        return True
    if isinstance(force_model, CompositeForceModel):
        return any(isinstance(f, J2Force) for f in force_model.forces)
    return False


def _earth_surface(resolution: int = 60) -> go.Surface:
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution // 2)
    x = R_EARTH * np.outer(np.cos(u), np.sin(v))
    y = R_EARTH * np.outer(np.sin(u), np.sin(v))
    z = R_EARTH * np.outer(np.ones_like(u), np.cos(v))
    return go.Surface(
        x=x,
        y=y,
        z=z,
        colorscale=[[0.0, "#0b2545"], [0.5, "#134a7d"], [1.0, "#2f7dc4"]],
        showscale=False,
        opacity=0.95,
        name="Earth",
        hoverinfo="skip",
    )


def plot_trajectory_3d(
    trajectory: Trajectory, force_model: ForceModel | None = None, mu: float = MU_EARTH
) -> go.Figure:
    """Render Earth + a propagated trajectory in 3D.

    If `force_model` includes a `J2Force` term, the unperturbed two-body
    ellipse (from the trajectory's initial elements) is overlaid so the
    perturbation is visible, not just numerically present.
    """
    fig = go.Figure()
    fig.add_trace(_earth_surface())

    r = trajectory.states[:, :3]
    fig.add_trace(
        go.Scatter3d(
            x=r[:, 0],
            y=r[:, 1],
            z=r[:, 2],
            mode="lines",
            line=dict(color="#ffb703", width=4),
            name="Trajectory",
        )
    )

    if force_model is not None and _includes_j2(force_model):
        el0 = rv_to_coe(trajectory.initial_state, mu)
        nus = np.linspace(0, 2 * np.pi, 200)
        pts = np.array(
            [
                coe_to_rv(
                    OrbitalElements(
                        a=el0.a,
                        e=el0.e,
                        i=el0.i,
                        raan=el0.raan,
                        argp=el0.argp,
                        nu=nu,
                        epoch=el0.epoch,
                        mu=mu,
                    ),
                    mu,
                ).r
                for nu in nus
            ]
        )
        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="lines",
                line=dict(color="#8ecae6", width=2, dash="dash"),
                name="Unperturbed two-body ellipse",
            )
        )

    fig.update_layout(
        template="plotly_dark",
        title="Project Aphrodite -- Trajectory",
        scene=dict(
            aspectmode="data",
            xaxis_title="x (m, ECI)",
            yaxis_title="y (m, ECI)",
            zaxis_title="z (m, ECI)",
        ),
        legend=dict(x=0.02, y=0.98),
    )
    return fig
