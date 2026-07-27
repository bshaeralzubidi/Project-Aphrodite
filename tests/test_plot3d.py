from datetime import UTC, datetime

import numpy as np
import plotly.graph_objects as go

from aphrodite.constants import MU_EARTH
from aphrodite.conversions import coe_to_rv
from aphrodite.elements import OrbitalElements
from aphrodite.propagation.forces import TwoBodyForce, two_body_j2
from aphrodite.propagation.integrators import DormandPrince54Integrator
from aphrodite.propagation.propagator import Propagator
from aphrodite.viz.plot3d import plot_trajectory_3d

EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


def _short_trajectory(force):
    el0 = OrbitalElements(
        a=7000e3, e=0.01, i=np.deg2rad(45), raan=0.1, argp=0.2, nu=0.0, epoch=EPOCH
    )
    state0 = coe_to_rv(el0, MU_EARTH)
    prop = Propagator(force, DormandPrince54Integrator())
    return prop.propagate(state0, (0.0, el0.period), tol=1e-9)


def test_plot_trajectory_3d_two_body_returns_figure():
    traj = _short_trajectory(TwoBodyForce())
    fig = plot_trajectory_3d(traj)
    assert isinstance(fig, go.Figure)
    # Earth surface + trajectory line, no unperturbed-overlay trace.
    assert len(fig.data) == 2


def test_plot_trajectory_3d_with_j2_adds_overlay_trace():
    force = two_body_j2()
    traj = _short_trajectory(force)
    fig = plot_trajectory_3d(traj, force_model=force)
    assert isinstance(fig, go.Figure)
    # Earth + trajectory + unperturbed two-body overlay.
    assert len(fig.data) == 3
    names = [trace.name for trace in fig.data]
    assert "Unperturbed two-body ellipse" in names
