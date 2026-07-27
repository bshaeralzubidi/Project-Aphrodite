"""Headless-browser smoke test for the mission_control.html frontend.

Loads the real frontend file against a real running telemetry server and
asserts the DOM telemetry panel updates from a live WebSocket frame --
cheap, high-signal, and the kind of end-to-end check most portfolio
projects skip entirely.
"""

import asyncio
import http.server
import threading
from pathlib import Path

import pytest
import uvicorn
from playwright.async_api import async_playwright

from aphrodite.telemetry.server import app

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
STATIC_PORT = 8091
TELEMETRY_PORT = 8000  # must match mission_control.html's defaultWsUrl() assumption


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(FRONTEND_DIR), **kwargs)

    def log_message(self, fmt, *args):
        pass


@pytest.fixture
def static_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", STATIC_PORT), _QuietHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{STATIC_PORT}/mission_control.html"
    server.shutdown()
    thread.join(timeout=5)


@pytest.fixture
async def telemetry_server():
    config = uvicorn.Config(
        app, host="127.0.0.1", port=TELEMETRY_PORT, log_level="error", lifespan="on"
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    for _ in range(200):
        if server.started:
            break
        await asyncio.sleep(0.02)
    else:
        raise RuntimeError("Telemetry test server did not start in time")
    yield
    server.should_exit = True
    await task


async def test_mission_control_html_updates_telemetry_panel(static_server, telemetry_server):
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        try:
            page = await browser.new_page()
            await page.goto(static_server)

            # Wait for the WebSocket to connect and the first frame to render.
            await page.wait_for_selector("#status.connected", timeout=15000)
            await page.wait_for_function(
                "document.getElementById('v-lat').textContent !== '--'", timeout=15000
            )

            status_text = await page.text_content("#status-text")
            lat_text = await page.text_content("#v-lat")
            a_text = await page.text_content("#v-a")

            assert status_text == "LIVE"
            assert "deg" in lat_text
            assert "km" in a_text
        finally:
            await browser.close()
