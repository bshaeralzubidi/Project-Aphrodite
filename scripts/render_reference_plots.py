"""Regenerate the validation/analysis figures referenced from the README
and docs site. Every plotted number here comes from actually running the
propagator -- no hand-crafted screenshots that silently go stale.

Usage: uv run python scripts/render_reference_plots.py
Outputs: docs/assets/*.html (self-contained Plotly figures)
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from aphrodite.constants import J2, MU_EARTH, R_EARTH
from aphrodite.conversions import coe_to_rv, rv_to_coe
from aphrodite.elements import OrbitalElements
from aphrodite.propagation.forces import TwoBodyForce, two_body_j2
from aphrodite.propagation.integrators import DormandPrince54Integrator
from aphrodite.propagation.propagator import Propagator
from aphrodite.state import StateVector
from aphrodite.viz.groundtrack import generate_ground_track
from aphrodite.viz.plot3d import plot_trajectory_3d

REPO_ROOT = Path(__file__).parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
EPOCH = datetime(2000, 1, 1, tzinfo=UTC)


def render_j2_raan_drift() -> None:
    a, e, i = 7000e3, 0.001, np.deg2rad(60.0)
    el0 = OrbitalElements(a=a, e=e, i=i, raan=0.0, argp=0.0, nu=0.0, epoch=EPOCH)
    state0 = coe_to_rv(el0, MU_EARTH)

    n = el0.mean_motion
    p = el0.semi_latus_rectum
    raan_dot_analytical = -1.5 * n * J2 * (R_EARTH / p) ** 2 * np.cos(i)

    T = el0.period
    n_orbits = 40
    prop = Propagator(two_body_j2(), DormandPrince54Integrator())
    traj = prop.propagate(state0, (0.0, n_orbits * T), tol=1e-10)

    sample_times = np.linspace(0, n_orbits * T, n_orbits + 1)
    raans = []
    for st in sample_times:
        idx = min(int(np.searchsorted(traj.times, st)), len(traj.times) - 1)
        coe = rv_to_coe(traj.state_at(idx), MU_EARTH)
        raans.append(coe.raan)
    raans = np.unwrap(np.array(raans))

    analytical_line = np.rad2deg(el0.raan + raan_dot_analytical * sample_times)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sample_times / 3600,
            y=np.rad2deg(raans),
            mode="markers",
            name="Numerically propagated (J2)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sample_times / 3600, y=analytical_line, mode="lines", name="Analytical secular rate"
        )
    )
    fig.update_layout(
        template="plotly_dark",
        title="J2 Nodal Regression: Numerical vs. Analytical",
        xaxis_title="Time (hours)",
        yaxis_title="RAAN (deg)",
    )
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(ASSETS_DIR / "j2_raan_drift.html", include_plotlyjs="cdn")


def render_energy_drift_vs_tolerance() -> None:
    a = 7000e3
    v_circ = np.sqrt(MU_EARTH / a)
    state0 = StateVector(r=[a, 0, 0], v=[0, v_circ, 0], epoch=EPOCH)
    T = 2 * np.pi * np.sqrt(a**3 / MU_EARTH)
    force = TwoBodyForce()

    tolerances = [1e-6, 1e-8, 1e-10, 1e-12]
    drifts = []
    for tol in tolerances:
        prop = Propagator(force, DormandPrince54Integrator())
        traj = prop.propagate(state0, (0.0, 20 * T), tol=tol)
        energies = np.array(
            [np.dot(y[3:], y[3:]) / 2.0 - MU_EARTH / np.linalg.norm(y[:3]) for y in traj.states]
        )
        drifts.append(abs(np.std(energies) / np.mean(energies)))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=tolerances, y=drifts, mode="markers+lines", name="|dE/E| (std/mean)")
    )
    fig.update_layout(
        template="plotly_dark",
        title="Energy Drift vs. Integrator Tolerance (DP54, 20-orbit two-body)",
        xaxis_title="Integrator tolerance",
        yaxis_title="Relative energy drift",
        xaxis_type="log",
        yaxis_type="log",
    )
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(ASSETS_DIR / "energy_drift_vs_tolerance.html", include_plotlyjs="cdn")


def render_ground_track_and_3d() -> None:
    el0 = OrbitalElements(
        a=6798e3, e=0.001, i=np.deg2rad(51.6), raan=0.2, argp=0.1, nu=0.0, epoch=EPOCH
    )
    state0 = coe_to_rv(el0, MU_EARTH)
    prop = Propagator(two_body_j2(), DormandPrince54Integrator())
    traj = prop.propagate(state0, (0.0, 3 * el0.period), tol=1e-10)

    df = generate_ground_track(traj)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=df["lon_plot_deg"], y=df["lat_deg"], mode="lines", name="Ground track")
    )
    fig.update_layout(
        template="plotly_dark",
        title="Ground Track (3 orbits, ISS-like LEO)",
        xaxis_title="Longitude (deg)",
        yaxis_title="Latitude (deg)",
        xaxis_range=[-180, 180],
        yaxis_range=[-90, 90],
    )
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig.write_html(ASSETS_DIR / "ground_track.html", include_plotlyjs="cdn")

    fig3d = plot_trajectory_3d(traj, force_model=two_body_j2())
    fig3d.write_html(ASSETS_DIR / "trajectory_3d.html", include_plotlyjs="cdn")


if __name__ == "__main__":
    render_j2_raan_drift()
    render_energy_drift_vs_tolerance()
    render_ground_track_and_3d()
    print(f"Wrote reference plots to {ASSETS_DIR}")
