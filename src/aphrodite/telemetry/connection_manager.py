"""WebSocket client bookkeeping and defensive broadcast."""

from __future__ import annotations

from fastapi import WebSocket

from .schemas import TelemetryFrame


class ConnectionManager:
    """Tracks connected WebSocket clients and broadcasts telemetry frames.

    `broadcast` iterates a *snapshot* of the client set and drops any
    client whose send fails -- one bad/closed connection must never be
    able to crash the shared broadcast loop that every other client
    depends on.
    """

    def __init__(self) -> None:
        self._clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def broadcast(self, frame: TelemetryFrame) -> None:
        payload = frame.model_dump_json()
        for ws in list(self._clients):
            try:
                await ws.send_text(payload)
            except Exception:
                self._clients.discard(ws)
