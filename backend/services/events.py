"""Real-time event hub for WebSocket broadcasts (job progress, telemetry, updates)."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger("vidstudio.events")


class EventBus:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        with self._lock:
            self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        with self._lock:
            self._clients.discard(ws)

    def publish_threadsafe(self, event_type: str, payload: dict[str, Any]) -> None:
        """Broadcast an event from any worker thread."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        msg = json.dumps({"type": event_type, "data": payload})
        asyncio.run_coroutine_threadsafe(self._broadcast_raw(msg), loop)

    async def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        msg = json.dumps({"type": event_type, "data": payload})
        await self._broadcast_raw(msg)

    async def _broadcast_raw(self, raw: str) -> None:
        with self._lock:
            targets = list(self._clients)
        if not targets:
            return
        dead: list[WebSocket] = []
        for ws in targets:
            try:
                await ws.send_text(raw)
            except Exception:
                dead.append(ws)
        if dead:
            with self._lock:
                for ws in dead:
                    self._clients.discard(ws)


EVENT_BUS = EventBus()
