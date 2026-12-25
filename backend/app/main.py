"""FastAPI application entry point for VidStudio."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.config import FRONTEND_DIST_DIR, LOGS_DIR, ROOT_DIR
from backend.app.db import Database
from backend.engines.hardware import sample_telemetry
from backend.services.events import EVENT_BUS
from backend.services.queue import JobQueue

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOGS_DIR / "vidstudio.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("vidstudio")

db = Database()
job_queue = JobQueue(db)


async def _telemetry_loop() -> None:
    while True:
        try:
            await EVENT_BUS.broadcast("telemetry", sample_telemetry())
        except Exception:
            pass
        await asyncio.sleep(2.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    EVENT_BUS.set_loop(asyncio.get_running_loop())
    db.reopen()
    job_queue.start()
    tel_task = asyncio.create_task(_telemetry_loop())
    logger.info("VidStudio backend started")
    try:
        yield
    finally:
        tel_task.cancel()
        job_queue.stop()
        db.close()
        logger.info("VidStudio backend stopped")


app = FastAPI(title="VidStudio", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers
from backend.api.routes import build_router  # noqa: E402

app.include_router(build_router(db, job_queue), prefix="/api")


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await EVENT_BUS.connect(ws)
    try:
        await ws.send_json({"type": "telemetry", "data": sample_telemetry()})
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        EVENT_BUS.disconnect(ws)
    except Exception:
        EVENT_BUS.disconnect(ws)


# Serve built frontend SPA when available
if FRONTEND_DIST_DIR.exists():
    assets_sub = FRONTEND_DIST_DIR / "assets"
    if assets_sub.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_sub)), name="spa-assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        candidate = (FRONTEND_DIST_DIR / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(FRONTEND_DIST_DIR.resolve())):
            return FileResponse(str(candidate))
        index = FRONTEND_DIST_DIR / "index.html"
        if index.exists():
            return FileResponse(str(index))
        return {"status": "ok", "message": "VidStudio API running. Frontend not built yet."}
else:
    @app.get("/")
    async def root():
        return {"status": "ok", "message": "VidStudio API running. Run npm run build in frontend/."}


# Expose samples dir directly for inspection/demo playback
SAMPLES_PATH = ROOT_DIR / "samples"
if SAMPLES_PATH.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLES_PATH)), name="samples")
