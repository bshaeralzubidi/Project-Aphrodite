"""FastAPI + WebSocket real-time mission-control telemetry server.

A background asyncio task owns the simulation state and steps every
tracked satellite forward at a configurable real-time multiplier
(`sim_rate`), broadcasting a `TelemetryFrame` per satellite per tick.
REST endpoints sit alongside the WebSocket for one-shot queries --
deliberately demonstrating request/response vs. streaming where each is
the right tool.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from ..constants import MU_EARTH
from ..conversions import coe_to_rv, rv_to_coe
from ..elements import OrbitalElements
from ..propagation.forces import two_body_j2
from ..propagation.integrators import RK4Integrator
from ..propagation.propagator import Propagator
from ..state import StateVector
from ..viz.groundtrack import eci_to_geodetic
from .connection_manager import ConnectionManager
from .schemas import SatelliteConfig, TelemetryFrame

DEFAULT_SCENARIO: list[SatelliteConfig] = [
    SatelliteConfig(
        sat_id="APHRODITE-1",
        name="Aphrodite-1 (ISS-like LEO)",
        a=6798e3,
        e=0.0015,
        i=np.deg2rad(51.6),
        raan=0.0,
        argp=0.0,
        nu=0.0,
        sim_rate=60.0,
    )
]


class SimulationState:
    """Owns every tracked satellite's current `StateVector` and steps them."""

    def __init__(
        self,
        configs: list[SatelliteConfig],
        sim_rate: float = 60.0,
        mu: float = MU_EARTH,
        epoch: datetime | None = None,
    ):
        self.mu = mu
        self.sim_rate = sim_rate
        self.propagator = Propagator(two_body_j2(mu=mu), RK4Integrator())
        self.configs: dict[str, SatelliteConfig] = {c.sat_id: c for c in configs}
        self.epoch = epoch if epoch is not None else datetime.now(UTC)
        self.states: dict[str, StateVector] = {}
        for c in configs:
            el = OrbitalElements(
                a=c.a, e=c.e, i=c.i, raan=c.raan, argp=c.argp, nu=c.nu, epoch=self.epoch, mu=mu
            )
            self.states[c.sat_id] = coe_to_rv(el, mu)
        self.sim_time = 0.0

    def step(self, dt_wall: float, substeps: int = 4) -> None:
        dt_sim = dt_wall * self.sim_rate
        for sat_id, state in self.states.items():
            self.states[sat_id] = self.propagator.step(state, dt_sim, substeps=substeps)
        self.sim_time += dt_sim

    def frame_for(self, sat_id: str) -> TelemetryFrame:
        state = self.states[sat_id]
        coe = rv_to_coe(state, self.mu)
        lat, lon, alt = eci_to_geodetic(state.r, state.epoch)
        return TelemetryFrame(
            sat_id=sat_id,
            sim_time=self.sim_time,
            r_eci=state.r.tolist(),
            v_eci=state.v.tolist(),
            lat=float(np.rad2deg(lat)),
            lon=float(np.rad2deg(lon)),
            alt=alt,
            a=coe.a,
            e=coe.e,
            i=coe.i,
            raan=coe.raan,
            argp=coe.argp,
            nu=coe.nu,
        )


manager = ConnectionManager()
sim: SimulationState | None = None
_bg_task: asyncio.Task[None] | None = None


async def simulation_loop(state: SimulationState, dt_wall: float = 1.0) -> None:
    while True:
        state.step(dt_wall)
        for sat_id in state.states:
            await manager.broadcast(state.frame_for(sat_id))
        await asyncio.sleep(dt_wall)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    global sim, _bg_task
    sim = SimulationState(DEFAULT_SCENARIO)
    _bg_task = asyncio.create_task(simulation_loop(sim))
    yield
    _bg_task.cancel()
    try:
        await _bg_task
    except asyncio.CancelledError:
        pass


app = FastAPI(title="Project Aphrodite Mission Control", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/satellites")
def list_satellites() -> list[dict[str, str]]:
    assert sim is not None
    return [{"sat_id": sid, "name": cfg.name} for sid, cfg in sim.configs.items()]


@app.get("/satellites/{sat_id}/elements", response_model=TelemetryFrame)
def get_satellite_elements(sat_id: str) -> TelemetryFrame:
    assert sim is not None
    if sat_id not in sim.states:
        raise HTTPException(status_code=404, detail=f"Unknown satellite: {sat_id}")
    return sim.frame_for(sat_id)


@app.websocket("/ws/telemetry")
async def telemetry_ws(ws: WebSocket) -> None:
    await manager.connect(ws)
    try:
        while True:
            await ws.receive_text()  # keepalive / ignore client pings
    except WebSocketDisconnect:
        manager.disconnect(ws)
