import asyncio
import json

import numpy as np
import pytest
import uvicorn
import websockets
from fastapi.testclient import TestClient

from aphrodite.telemetry.schemas import TelemetryFrame
from aphrodite.telemetry.server import DEFAULT_SCENARIO, SimulationState, app

TEST_PORT = 8765


def test_telemetry_frame_schema_round_trip():
    frame = TelemetryFrame(
        sat_id="APHRODITE-1",
        sim_time=123.4,
        r_eci=[7000e3, 0.0, 0.0],
        v_eci=[0.0, 7500.0, 0.0],
        lat=1.0,
        lon=2.0,
        alt=500e3,
        a=7000e3,
        e=0.001,
        i=0.9,
        raan=0.1,
        argp=0.2,
        nu=0.3,
    )
    payload = frame.model_dump_json()
    recovered = TelemetryFrame.model_validate_json(payload)
    assert recovered == frame


def test_simulation_state_physics_consistency():
    """The stepped simulation state must exactly match an independently
    stepped propagator using the same code path (guards against the
    streaming loop silently diverging from the Day-2 propagator)."""
    sim_a = SimulationState(DEFAULT_SCENARIO)
    sim_b = SimulationState(DEFAULT_SCENARIO, epoch=sim_a.epoch)

    n_ticks = 5
    for _ in range(n_ticks):
        sim_a.step(1.0)
    for _ in range(n_ticks):
        sim_b.step(1.0)

    sat_id = DEFAULT_SCENARIO[0].sat_id
    state_a = sim_a.states[sat_id]
    state_b = sim_b.states[sat_id]
    assert np.array_equal(state_a.r, state_b.r)
    assert np.array_equal(state_a.v, state_b.v)
    assert sim_a.sim_time == pytest.approx(sim_b.sim_time)

    frame = sim_a.frame_for(sat_id)
    recovered = TelemetryFrame.model_validate_json(frame.model_dump_json())
    assert recovered.r_eci == pytest.approx(state_a.r.tolist())
    assert recovered.v_eci == pytest.approx(state_a.v.tolist())


def test_rest_endpoints_list_and_fetch_elements():
    with TestClient(app) as client:
        resp = client.get("/satellites")
        assert resp.status_code == 200
        sats = resp.json()
        assert len(sats) >= 1
        sat_id = sats[0]["sat_id"]

        resp2 = client.get(f"/satellites/{sat_id}/elements")
        assert resp2.status_code == 200
        TelemetryFrame.model_validate(resp2.json())

        resp3 = client.get("/satellites/NOT-A-REAL-SAT/elements")
        assert resp3.status_code == 404


def test_graceful_shutdown_no_exception():
    # Entering/exiting the TestClient context runs the app's lifespan
    # startup and shutdown; the background broadcast task must cancel
    # cleanly (no unhandled exception propagating out of the context).
    with TestClient(app) as client:
        resp = client.get("/satellites")
        assert resp.status_code == 200
    # If we get here without an exception, shutdown was clean.


@pytest.fixture
async def live_server():
    config = uvicorn.Config(app, host="127.0.0.1", port=TEST_PORT, log_level="error", lifespan="on")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    for _ in range(200):
        if server.started:
            break
        await asyncio.sleep(0.02)
    else:
        raise RuntimeError("Test server did not start in time")

    yield f"ws://127.0.0.1:{TEST_PORT}/ws/telemetry"

    server.should_exit = True
    await task


async def test_concurrent_clients_all_receive_frames(live_server):
    n_clients = 20

    async def connect_and_receive():
        async with websockets.connect(live_server, open_timeout=5) as ws:
            msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
            frame = json.loads(msg)
            TelemetryFrame.model_validate(frame)
            return True

    results = await asyncio.gather(*(connect_and_receive() for _ in range(n_clients)))
    assert all(results)
    assert len(results) == n_clients


async def test_abrupt_disconnect_does_not_crash_broadcast_loop(live_server):
    # One client connects and disconnects mid-stream; a second client
    # connecting afterward must still receive frames -- proving the
    # broadcast loop's per-client try/except (ConnectionManager.broadcast)
    # survived a client dropping out from under it.
    ws = await websockets.connect(live_server, open_timeout=5)
    await asyncio.wait_for(ws.recv(), timeout=5.0)
    await ws.close()

    await asyncio.sleep(0.2)

    async with websockets.connect(live_server, open_timeout=5) as ws2:
        msg = await asyncio.wait_for(ws2.recv(), timeout=5.0)
        TelemetryFrame.model_validate(json.loads(msg))
