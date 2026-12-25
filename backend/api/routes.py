"""REST API routes for VidStudio."""

from __future__ import annotations

import json
import mimetypes
import shutil
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.app.config import (
    ASSETS_DIR,
    AUDIO_DIR,
    BENCHMARK_RESULTS_PATH,
    DATA_DIR,
    LORAS_DIR,
    ROOT_DIR,
)
from backend.app.db import Database, new_id
from backend.engines.hardware import inspect_hardware, sample_telemetry
from backend.engines.memory import PIPELINE_CACHE, flush_cuda
from backend.engines.registry import (
    MODEL_REGISTRY,
    STYLE_PRESETS,
    TASK_RECOMMENDATIONS,
    get_model_spec,
    list_models,
    recommend_model,
)
from backend.services.audio import analyze_audio, synthesize_demo_beat
from backend.services.media import extract_video_frames
from backend.services.queue import JobQueue


# --- Request schemas ---


class ProjectCreate(BaseModel):
    name: str
    description: str = ""
    aspect_ratio: str = "16:9"
    target_fps: int = 24
    style_preset: str = "none"
    style_prompt: str = ""


class ProjectUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    aspect_ratio: str | None = None
    target_fps: int | None = None
    style_preset: str | None = None
    style_prompt: str | None = None


class CharacterCreate(BaseModel):
    project_id: str | None = None
    name: str
    description: str = ""
    appearance_prompt: str = ""
    outfit_prompt: str = ""
    style_prompt: str = ""


class CharacterUpdate(BaseModel):
    name: str | None = None
    description: str | None = None
    appearance_prompt: str | None = None
    outfit_prompt: str | None = None
    style_prompt: str | None = None
    primary_asset_id: str | None = None


class SceneCreate(BaseModel):
    project_id: str
    title: str
    description: str = ""
    order_index: int = 0


class ShotCreate(BaseModel):
    project_id: str
    scene_id: str
    title: str
    prompt: str = ""
    motion_prompt: str = ""
    negative_prompt: str = ""
    camera_control: str = ""
    duration_s: float = 2.0
    start_s: float = 0.0
    lyric_line: str = ""
    order_index: int = 0
    character_ids: list[str] = Field(default_factory=list)
    style_ref_asset_id: str | None = None
    keyframe_asset_id: str | None = None
    mid_frame_asset_id: str | None = None
    last_frame_asset_id: str | None = None
    lora_path: str = ""
    lora_scale: float = 0.8


class ShotUpdate(BaseModel):
    title: str | None = None
    prompt: str | None = None
    motion_prompt: str | None = None
    negative_prompt: str | None = None
    camera_control: str | None = None
    duration_s: float | None = None
    start_s: float | None = None
    lyric_line: str | None = None
    order_index: int | None = None
    character_ids: list[str] | None = None
    style_ref_asset_id: str | None = None
    keyframe_asset_id: str | None = None
    mid_frame_asset_id: str | None = None
    last_frame_asset_id: str | None = None
    video_asset_id: str | None = None
    lora_path: str | None = None
    lora_scale: float | None = None
    status: str | None = None


class ChainAnimateRequest(BaseModel):
    model_id: str = "ltx-video-2b"
    preset: str = "fast"
    steps: int | None = None
    width: int | None = None
    height: int | None = None
    fps: int = 24
    seed: int = -1
    lora_path: str = ""
    lora_scale: float = 0.8


class ShotReorderRequest(BaseModel):
    shot_ids: list[str]


class ExtractFramesRequest(BaseModel):
    count: int = 6
    character_id: str | None = None
    label_prefix: str = "video_frame"


class ImageGenRequest(BaseModel):
    project_id: str | None = "proj_default"
    model_id: str = "flux2-klein-4b"
    preset: str = "balanced"
    prompt: str
    negative_prompt: str = ""
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    guidance_scale: float | None = None
    seed: int = -1
    reference_asset_ids: list[str] = Field(default_factory=list)
    character_ids: list[str] = Field(default_factory=list)
    strength: float = 0.75
    shot_id: str | None = None
    target: str = "keyframe"  # keyframe | mid_frame | last_frame
    character_id: str | None = None
    ref_label: str = "reference"
    tags: list[str] = Field(default_factory=list)
    priority: int = 5
    offload_profile: str = "HighRAM_LowVRAM"
    quantize: bool | None = None
    lora_path: str = ""
    lora_scale: float = 0.8


class VideoGenRequest(BaseModel):
    project_id: str | None = "proj_default"
    model_id: str = "ltx-video-2b"
    preset: str = "fast"
    prompt: str
    negative_prompt: str = ""
    width: int | None = None
    height: int | None = None
    num_frames: int | None = None
    fps: int | None = None
    steps: int | None = None
    guidance_scale: float | None = None
    seed: int = -1
    first_frame_asset_id: str | None = None
    last_frame_asset_id: str | None = None
    shot_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    priority: int = 5
    offload_profile: str = "HighRAM_LowVRAM"
    quantize: bool | None = None
    lora_path: str = ""
    lora_scale: float = 0.8


class PriorityUpdate(BaseModel):
    priority: int


class TimelineClipCreate(BaseModel):
    project_id: str
    shot_id: str | None = None
    asset_id: str
    track_index: int = 0
    start_s: float
    duration_s: float
    trim_start_s: float = 0.0
    label: str = ""


class TimelineClipUpdate(BaseModel):
    start_s: float | None = None
    duration_s: float | None = None
    trim_start_s: float | None = None
    label: str | None = None
    track_index: int | None = None


class LyricSectionCreate(BaseModel):
    project_id: str
    audio_track_id: str | None = None
    title: str
    lyrics_text: str = ""
    start_s: float = 0.0
    end_s: float = 4.0
    order_index: int = 0


class LyricSectionUpdate(BaseModel):
    audio_track_id: str | None = None
    title: str | None = None
    lyrics_text: str | None = None
    start_s: float | None = None
    end_s: float | None = None
    order_index: int | None = None
    scene_id: str | None = None


class LyricToSceneRequest(BaseModel):
    shot_duration_s: float = 3.5


class ExportRequest(BaseModel):
    project_id: str = "proj_default"
    audio_track_id: str | None = None
    clips: list[dict[str, Any]]
    width: int = 1280
    height: int = 720
    fps: int = 24
    upscale: int = 1
    upscaler: str = "lanczos"
    interpolate_fps: int = 0
    transition: str = "cut"
    crossfade_s: float = 0.35
    codec: str = "libx264"
    crf: int = 20
    audio_fade_out_s: float = 1.0


def _serve_range_file(path: Path, request: Request, media_type: str):
    file_size = path.stat().st_size
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(str(path), media_type=media_type)
    try:
        byte_range = range_header.replace("bytes=", "").split("-")
        start = int(byte_range[0]) if byte_range[0] else 0
        end = int(byte_range[1]) if len(byte_range) > 1 and byte_range[1] else file_size - 1
        end = min(end, file_size - 1)
    except ValueError:
        return FileResponse(str(path), media_type=media_type)

    chunk_size = (end - start) + 1

    def _iter():
        with open(path, "rb") as f:
            f.seek(start)
            remaining = chunk_size
            while remaining > 0:
                data = f.read(min(65536, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    return StreamingResponse(
        _iter(),
        status_code=206,
        media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(chunk_size),
        },
    )


def build_router(db: Database, queue: JobQueue) -> APIRouter:
    router = APIRouter()

    # ---- System & Hardware ----

    @router.get("/health")
    def health():
        return {"status": "ok", "time": time.time()}

    @router.get("/system/hardware")
    def get_hardware():
        return {
            "hardware": inspect_hardware().to_dict(),
            "loaded_pipelines": PIPELINE_CACHE.list_loaded(),
        }

    @router.get("/system/telemetry")
    def get_telemetry():
        return sample_telemetry()

    @router.post("/system/clear-cache")
    def clear_cache():
        PIPELINE_CACHE.clear()
        flush_cuda()
        return {"status": "cleared", "telemetry": sample_telemetry()}

    # ---- Models & Recommendations ----

    @router.get("/models")
    def get_models(kind: str | None = None, supported_only: bool = False):
        return {
            "models": list_models(kind=kind, supported_only=supported_only),
            "recommendations": TASK_RECOMMENDATIONS,
            "style_presets": STYLE_PRESETS,
            "loaded": [x["key"] for x in PIPELINE_CACHE.list_loaded()],
        }

    @router.get("/models/recommend")
    def get_recommendation(task: str = Query("t2i_fast")):
        rec = recommend_model(task)
        spec = get_model_spec(rec["model_id"])
        return {**rec, "model": spec.to_dict()}

    # ---- Projects ----

    @router.get("/projects")
    def list_projects():
        return {"projects": db.fetch_all("SELECT * FROM projects ORDER BY updated_at DESC")}

    @router.post("/projects")
    def create_project(body: ProjectCreate):
        pid = new_id("proj")
        now = time.time()
        db.execute(
            "INSERT INTO projects (id, name, description, aspect_ratio, target_fps, style_preset, style_prompt, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (pid, body.name, body.description, body.aspect_ratio, body.target_fps, body.style_preset, body.style_prompt, now, now),
        )
        db.execute(
            "INSERT INTO scenes (id, project_id, title, description, order_index, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (new_id("scene"), pid, "Scene 1 — Opening", "Opening sequence", 0, now),
        )
        return db.fetch_one("SELECT * FROM projects WHERE id=?", (pid,))

    @router.get("/projects/{project_id}")
    def get_project(project_id: str):
        p = db.fetch_one("SELECT * FROM projects WHERE id=?", (project_id,))
        if not p:
            raise HTTPException(404, "Project not found")
        return p

    @router.patch("/projects/{project_id}")
    def update_project(project_id: str, body: ProjectUpdate):
        existing = db.fetch_one("SELECT * FROM projects WHERE id=?", (project_id,))
        if not existing:
            raise HTTPException(404, "Project not found")
        fields = body.model_dump(exclude_none=True)
        if fields:
            fields["updated_at"] = time.time()
            cols = ", ".join(f"{k}=?" for k in fields)
            db.execute(f"UPDATE projects SET {cols} WHERE id=?", (*fields.values(), project_id))
        return db.fetch_one("SELECT * FROM projects WHERE id=?", (project_id,))

    @router.delete("/projects/{project_id}")
    def delete_project(project_id: str):
        if project_id == "proj_default":
            raise HTTPException(400, "Cannot delete default project")
        db.execute("DELETE FROM projects WHERE id=?", (project_id,))
        return {"deleted": project_id}

    # ---- Characters ----

    @router.get("/characters")
    def list_characters(project_id: str | None = None):
        if project_id:
            chars = db.fetch_all("SELECT * FROM characters WHERE project_id=? ORDER BY updated_at DESC", (project_id,))
        else:
            chars = db.fetch_all("SELECT * FROM characters ORDER BY updated_at DESC")
        for c in chars:
            c["refs"] = db.fetch_all(
                "SELECT r.*, a.rel_path, a.width, a.height FROM character_refs r "
                "LEFT JOIN assets a ON a.id = r.asset_id WHERE r.character_id=? ORDER BY r.created_at DESC",
                (c["id"],),
            )
            if c.get("primary_asset_id"):
                c["primary_asset"] = db.fetch_one("SELECT * FROM assets WHERE id=?", (c["primary_asset_id"],))
        return {"characters": chars}

    @router.post("/characters")
    def create_character(body: CharacterCreate):
        cid = new_id("char")
        now = time.time()
        db.execute(
            "INSERT INTO characters (id, project_id, name, description, appearance_prompt, outfit_prompt, style_prompt, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (cid, body.project_id, body.name, body.description, body.appearance_prompt, body.outfit_prompt, body.style_prompt, now, now),
        )
        return db.fetch_one("SELECT * FROM characters WHERE id=?", (cid,))

    @router.patch("/characters/{char_id}")
    def update_character(char_id: str, body: CharacterUpdate):
        existing = db.fetch_one("SELECT * FROM characters WHERE id=?", (char_id,))
        if not existing:
            raise HTTPException(404, "Character not found")
        fields = body.model_dump(exclude_none=True)
        if fields:
            fields["updated_at"] = time.time()
            cols = ", ".join(f"{k}=?" for k in fields)
            db.execute(f"UPDATE characters SET {cols} WHERE id=?", (*fields.values(), char_id))
        return db.fetch_one("SELECT * FROM characters WHERE id=?", (char_id,))

    @router.post("/characters/{char_id}/refs")
    def add_character_ref(char_id: str, payload: dict[str, Any]):
        asset_id = payload.get("asset_id")
        if not asset_id:
            raise HTTPException(400, "asset_id required")
        rid = new_id("cref")
        db.execute(
            "INSERT INTO character_refs (id, character_id, asset_id, label, created_at) VALUES (?, ?, ?, ?, ?)",
            (rid, char_id, asset_id, payload.get("label", "reference"), time.time()),
        )
        ch = db.fetch_one("SELECT primary_asset_id FROM characters WHERE id=?", (char_id,))
        if ch and not ch.get("primary_asset_id"):
            db.execute("UPDATE characters SET primary_asset_id=?, updated_at=? WHERE id=?", (asset_id, time.time(), char_id))
        return {"id": rid, "character_id": char_id, "asset_id": asset_id}

    @router.post("/characters/{char_id}/upload-photos")
    async def upload_character_photos(char_id: str, files: list[UploadFile] = File(...)):
        ch = db.fetch_one("SELECT * FROM characters WHERE id=?", (char_id,))
        if not ch:
            raise HTTPException(404, "Character not found")
        project_id = ch.get("project_id") or "proj_default"
        created: list[dict[str, Any]] = []
        primary_id = ch.get("primary_asset_id")
        for file in files:
            suffix = Path(file.filename or "photo.png").suffix.lower() or ".png"
            aid = new_id("ast")
            dest = ASSETS_DIR / f"char_{aid}{suffix}"
            with open(dest, "wb") as f:
                shutil.copyfileobj(file.file, f)
            mime = mimetypes.guess_type(str(dest))[0] or file.content_type or "image/png"
            w = h = 0
            try:
                from PIL import Image

                with Image.open(dest) as im:
                    w, h = im.size
            except Exception:
                pass
            rel = str(dest.relative_to(ROOT_DIR))
            now = time.time()
            db.execute(
                "INSERT INTO assets (id, project_id, kind, filename, rel_path, mime_type, width, height, size_bytes, model_id, tags_json, created_at) "
                "VALUES (?, ?, 'image', ?, ?, ?, ?, ?, ?, 'upload', ?, ?)",
                (aid, project_id, file.filename or dest.name, rel, mime, w, h, dest.stat().st_size, json.dumps(["character_ref"]), now),
            )
            rid = new_id("cref")
            db.execute(
                "INSERT INTO character_refs (id, character_id, asset_id, label, created_at) VALUES (?, ?, ?, ?, ?)",
                (rid, char_id, aid, file.filename or "photo", now),
            )
            if not primary_id:
                primary_id = aid
                db.execute("UPDATE characters SET primary_asset_id=?, updated_at=? WHERE id=?", (aid, now, char_id))
            asset = db.fetch_one("SELECT * FROM assets WHERE id=?", (aid,))
            created.append({"ref_id": rid, "asset_id": aid, "asset": asset})
        return {"character_id": char_id, "uploaded": created, "primary_asset_id": primary_id}

    @router.delete("/characters/{char_id}/refs/{ref_id}")
    def delete_character_ref(char_id: str, ref_id: str):
        db.execute("DELETE FROM character_refs WHERE id=? AND character_id=?", (ref_id, char_id))
        return {"deleted": ref_id, "character_id": char_id}

    @router.post("/characters/{char_id}/primary/{asset_id}")
    def set_character_primary(char_id: str, asset_id: str):
        ch = db.fetch_one("SELECT * FROM characters WHERE id=?", (char_id,))
        if not ch:
            raise HTTPException(404, "Character not found")
        db.execute("UPDATE characters SET primary_asset_id=?, updated_at=? WHERE id=?", (asset_id, time.time(), char_id))
        return db.fetch_one("SELECT * FROM characters WHERE id=?", (char_id,))

    @router.delete("/characters/{char_id}")
    def delete_character(char_id: str):
        db.execute("DELETE FROM characters WHERE id=?", (char_id,))
        return {"deleted": char_id}

    # ---- Scenes & Shots (Storyboard) ----

    @router.get("/projects/{project_id}/storyboard")
    def get_storyboard(project_id: str):
        scenes = db.fetch_all("SELECT * FROM scenes WHERE project_id=? ORDER BY order_index ASC, created_at ASC", (project_id,))
        for sc in scenes:
            shots = db.fetch_all("SELECT * FROM shots WHERE scene_id=? ORDER BY order_index ASC, created_at ASC", (sc["id"],))
            for sh in shots:
                for col in ("keyframe", "mid_frame", "last_frame", "video", "style_ref"):
                    aid = sh.get(f"{col}_asset_id")
                    sh[f"{col}_asset"] = db.fetch_one("SELECT * FROM assets WHERE id=?", (aid,)) if aid else None
            sc["shots"] = shots
        return {"scenes": scenes}

    @router.post("/scenes")
    def create_scene(body: SceneCreate):
        sid = new_id("scene")
        db.execute(
            "INSERT INTO scenes (id, project_id, title, description, order_index, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (sid, body.project_id, body.title, body.description, body.order_index, time.time()),
        )
        return db.fetch_one("SELECT * FROM scenes WHERE id=?", (sid,))

    @router.delete("/scenes/{scene_id}")
    def delete_scene(scene_id: str):
        db.execute("DELETE FROM scenes WHERE id=?", (scene_id,))
        return {"deleted": scene_id}

    @router.post("/shots")
    def create_shot(body: ShotCreate):
        shid = new_id("shot")
        now = time.time()
        db.execute(
            "INSERT INTO shots (id, project_id, scene_id, title, prompt, motion_prompt, negative_prompt, "
            "camera_control, duration_s, start_s, lyric_line, order_index, character_ids_json, style_ref_asset_id, "
            "keyframe_asset_id, mid_frame_asset_id, last_frame_asset_id, lora_path, lora_scale, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?, ?)",
            (
                shid,
                body.project_id,
                body.scene_id,
                body.title,
                body.prompt,
                body.motion_prompt,
                body.negative_prompt,
                body.camera_control,
                body.duration_s,
                body.start_s,
                body.lyric_line,
                body.order_index,
                json.dumps(body.character_ids),
                body.style_ref_asset_id,
                body.keyframe_asset_id,
                body.mid_frame_asset_id,
                body.last_frame_asset_id,
                body.lora_path,
                body.lora_scale,
                now,
                now,
            ),
        )
        return db.fetch_one("SELECT * FROM shots WHERE id=?", (shid,))

    @router.patch("/shots/{shot_id}")
    def update_shot(shot_id: str, body: ShotUpdate):
        existing = db.fetch_one("SELECT * FROM shots WHERE id=?", (shot_id,))
        if not existing:
            raise HTTPException(404, "Shot not found")
        fields = body.model_dump(exclude_none=True)
        if "character_ids" in fields:
            fields["character_ids_json"] = json.dumps(fields.pop("character_ids"))
        if fields:
            fields["updated_at"] = time.time()
            cols = ", ".join(f"{k}=?" for k in fields)
            db.execute(f"UPDATE shots SET {cols} WHERE id=?", (*fields.values(), shot_id))
        return db.fetch_one("SELECT * FROM shots WHERE id=?", (shot_id,))

    @router.delete("/shots/{shot_id}")
    def delete_shot(shot_id: str):
        db.execute("DELETE FROM shots WHERE id=?", (shot_id,))
        return {"deleted": shot_id}

    @router.post("/shots/{shot_id}/chain-animate")
    def chain_animate_shot(shot_id: str, body: ChainAnimateRequest):
        shot = db.fetch_one("SELECT * FROM shots WHERE id=?", (shot_id,))
        if not shot:
            raise HTTPException(404, "Shot not found")
        if body.model_id not in MODEL_REGISTRY:
            raise HTTPException(400, f"Unknown model: {body.model_id}")
        spec = get_model_spec(body.model_id)
        if spec.kind != "video":
            raise HTTPException(400, f"Model {body.model_id} is not a video model")
        preset_cfg = spec.presets.get(body.preset) or next(iter(spec.presets.values()), None)
        payload = body.model_dump()
        payload["shot_id"] = shot_id
        if preset_cfg:
            payload["width"] = body.width or preset_cfg.width
            payload["height"] = body.height or preset_cfg.height
            payload["steps"] = body.steps or preset_cfg.steps
            payload["guidance_scale"] = preset_cfg.guidance_scale
        return queue.enqueue("video_chain", payload, model_id=body.model_id, project_id=shot.get("project_id"), priority=6)

    @router.post("/projects/{project_id}/shots/reorder")
    def reorder_shots(project_id: str, body: ShotReorderRequest):
        now = time.time()
        for idx, shot_id in enumerate(body.shot_ids):
            db.execute(
                "UPDATE shots SET order_index=?, updated_at=? WHERE id=? AND project_id=?",
                (idx, now, shot_id, project_id),
            )
        return {"reordered": body.shot_ids}

    @router.post("/projects/{project_id}/storyboard-to-timeline")
    def storyboard_to_timeline(project_id: str):
        scenes = db.fetch_all(
            "SELECT * FROM scenes WHERE project_id=? ORDER BY order_index ASC, created_at ASC",
            (project_id,),
        )
        db.execute("DELETE FROM timeline_clips WHERE project_id=?", (project_id,))
        cursor_s = 0.0
        created: list[dict[str, Any]] = []
        now = time.time()
        for sc in scenes:
            shots = db.fetch_all(
                "SELECT * FROM shots WHERE scene_id=? ORDER BY order_index ASC, created_at ASC",
                (sc["id"],),
            )
            for sh in shots:
                asset_id = sh.get("video_asset_id") or sh.get("keyframe_asset_id")
                if not asset_id:
                    continue
                dur = max(0.25, float(sh.get("duration_s") or 2.0))
                cid = new_id("clip")
                db.execute(
                    "INSERT INTO timeline_clips (id, project_id, shot_id, asset_id, track_index, start_s, duration_s, trim_start_s, label, created_at) "
                    "VALUES (?, ?, ?, ?, 0, ?, ?, 0.0, ?, ?)",
                    (cid, project_id, sh["id"], asset_id, round(cursor_s, 3), round(dur, 3), sh.get("title") or "Shot", now),
                )
                clip = db.fetch_one("SELECT * FROM timeline_clips WHERE id=?", (cid,))
                if clip:
                    clip["asset"] = db.fetch_one("SELECT * FROM assets WHERE id=?", (asset_id,))
                    created.append(clip)
                cursor_s += dur
        return {"clips": created, "total_duration_s": round(cursor_s, 3)}

    # ---- Generation ----

    @router.post("/generate/image")
    def enqueue_image(body: ImageGenRequest):
        if body.model_id not in MODEL_REGISTRY:
            raise HTTPException(400, f"Unknown model: {body.model_id}")
        spec = get_model_spec(body.model_id)
        if spec.kind != "image":
            raise HTTPException(400, f"Model {body.model_id} is not an image model")
        preset_cfg = spec.presets.get(body.preset) or next(iter(spec.presets.values()), None)
        payload = body.model_dump()
        if preset_cfg:
            payload["width"] = body.width or preset_cfg.width
            payload["height"] = body.height or preset_cfg.height
            payload["steps"] = body.steps or preset_cfg.steps
            payload["guidance_scale"] = body.guidance_scale if body.guidance_scale is not None else preset_cfg.guidance_scale
        return queue.enqueue("image", payload, model_id=body.model_id, project_id=body.project_id, priority=body.priority)

    @router.post("/generate/video")
    def enqueue_video(body: VideoGenRequest):
        if body.model_id not in MODEL_REGISTRY:
            raise HTTPException(400, f"Unknown model: {body.model_id}")
        spec = get_model_spec(body.model_id)
        if spec.kind != "video":
            raise HTTPException(400, f"Model {body.model_id} is not a video model")
        preset_cfg = spec.presets.get(body.preset) or next(iter(spec.presets.values()), None)
        payload = body.model_dump()
        if preset_cfg:
            payload["width"] = body.width or preset_cfg.width
            payload["height"] = body.height or preset_cfg.height
            payload["num_frames"] = body.num_frames or preset_cfg.num_frames
            payload["fps"] = body.fps or preset_cfg.fps
            payload["steps"] = body.steps or preset_cfg.steps
            payload["guidance_scale"] = body.guidance_scale if body.guidance_scale is not None else preset_cfg.guidance_scale
        return queue.enqueue("video", payload, model_id=body.model_id, project_id=body.project_id, priority=body.priority)

    # ---- Jobs ----

    @router.get("/jobs")
    def list_jobs(status: str | None = None, limit: int = 100):
        if status:
            rows = db.fetch_all("SELECT * FROM jobs WHERE status=? ORDER BY created_at DESC LIMIT ?", (status, limit))
        else:
            rows = db.fetch_all("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))
        return {"jobs": rows}

    @router.get("/jobs/{job_id}")
    def get_job(job_id: str):
        j = db.fetch_one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not j:
            raise HTTPException(404, "Job not found")
        return j

    @router.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        ok = queue.cancel(job_id)
        if not ok:
            raise HTTPException(404, "Job not found or not cancellable")
        return {"cancelled": job_id}

    @router.post("/jobs/{job_id}/retry")
    def retry_job(job_id: str):
        j = queue.retry(job_id)
        if not j:
            raise HTTPException(404, "Job not found")
        return j

    @router.patch("/jobs/{job_id}/priority")
    def update_job_priority(job_id: str, body: PriorityUpdate):
        j = queue.set_priority(job_id, body.priority)
        if not j:
            raise HTTPException(404, "Job not found")
        return j

    # ---- Assets ----

    @router.get("/assets")
    def list_assets(kind: str | None = None, q: str = "", model_id: str | None = None, limit: int = 200):
        clauses: list[str] = []
        params: list[Any] = []
        if kind:
            clauses.append("kind=?")
            params.append(kind)
        if model_id:
            clauses.append("model_id=?")
            params.append(model_id)
        if q:
            clauses.append("(prompt LIKE ? OR filename LIKE ? OR model_id LIKE ?)")
            like = f"%{q}%"
            params.extend([like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = db.fetch_all(f"SELECT * FROM assets {where} ORDER BY created_at DESC LIMIT ?", (*params, limit))
        total_bytes = sum(r.get("size_bytes") or 0 for r in rows)
        return {"assets": rows, "total_bytes": total_bytes, "count": len(rows)}

    @router.post("/assets/upload")
    async def upload_asset(
        file: UploadFile = File(...),
        project_id: str = Form("proj_default"),
        tags: str = Form("[]"),
    ):
        suffix = Path(file.filename or "upload.bin").suffix.lower() or ".bin"
        aid = new_id("ast")
        dest = ASSETS_DIR / f"upload_{aid}{suffix}"
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)

        mime = mimetypes.guess_type(str(dest))[0] or file.content_type or "application/octet-stream"
        kind = "video" if mime.startswith("video/") else "image" if mime.startswith("image/") else "other"
        w = h = 0
        if kind == "image":
            try:
                from PIL import Image

                with Image.open(dest) as im:
                    w, h = im.size
            except Exception:
                pass
        rel = str(dest.relative_to(ROOT_DIR))
        now = time.time()
        db.execute(
            "INSERT INTO assets (id, project_id, kind, filename, rel_path, mime_type, width, height, size_bytes, model_id, tags_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'upload', ?, ?)",
            (aid, project_id, kind, file.filename or dest.name, rel, mime, w, h, dest.stat().st_size, tags, now),
        )
        return db.fetch_one("SELECT * FROM assets WHERE id=?", (aid,))

    @router.get("/assets/{asset_id}")
    def get_asset(asset_id: str):
        a = db.fetch_one("SELECT * FROM assets WHERE id=?", (asset_id,))
        if not a:
            raise HTTPException(404, "Asset not found")
        return a

    @router.get("/assets/{asset_id}/file")
    def get_asset_file(asset_id: str, request: Request):
        a = db.fetch_one("SELECT * FROM assets WHERE id=?", (asset_id,))
        if not a:
            raise HTTPException(404, "Asset not found")
        p = ROOT_DIR / a["rel_path"]
        if not p.exists():
            raise HTTPException(404, "Asset file missing on disk")
        return _serve_range_file(p, request, a["mime_type"])

    @router.post("/assets/{asset_id}/extract-frames")
    def extract_frames_from_asset(asset_id: str, body: ExtractFramesRequest):
        a = db.fetch_one("SELECT * FROM assets WHERE id=?", (asset_id,))
        if not a:
            raise HTTPException(404, "Asset not found")
        if a.get("kind") not in ("video", "export"):
            raise HTTPException(400, "Asset is not a video")
        video_path = ROOT_DIR / a["rel_path"]
        if not video_path.exists():
            raise HTTPException(404, "Video file missing on disk")
        frames = extract_video_frames(video_path, ASSETS_DIR, count=max(1, min(24, body.count)))
        created_assets: list[dict[str, Any]] = []
        now = time.time()
        project_id = a.get("project_id") or "proj_default"
        for idx, fr in enumerate(frames):
            f_path: Path = fr["path"]
            aid = new_id("ast")
            dest = ASSETS_DIR / f"frame_{aid}.png"
            f_path.replace(dest)
            rel = str(dest.relative_to(ROOT_DIR))
            db.execute(
                "INSERT INTO assets (id, project_id, kind, filename, rel_path, mime_type, width, height, size_bytes, model_id, prompt, tags_json, created_at) "
                "VALUES (?, ?, 'image', ?, ?, 'image/png', ?, ?, ?, 'frame-extract', ?, ?, ?)",
                (
                    aid,
                    project_id,
                    f"{body.label_prefix}_{idx:02d}.png",
                    rel,
                    fr["width"],
                    fr["height"],
                    dest.stat().st_size,
                    f"Extracted from {a.get('filename', asset_id)} @ {fr['timestamp_s']}s",
                    json.dumps(["extracted_frame", body.label_prefix]),
                    now,
                ),
            )
            if body.character_id:
                db.execute(
                    "INSERT INTO character_refs (id, character_id, asset_id, label, created_at) VALUES (?, ?, ?, ?, ?)",
                    (new_id("cref"), body.character_id, aid, f"{body.label_prefix}_{idx:02d}", now),
                )
                ch = db.fetch_one("SELECT primary_asset_id FROM characters WHERE id=?", (body.character_id,))
                if ch and not ch.get("primary_asset_id"):
                    db.execute("UPDATE characters SET primary_asset_id=?, updated_at=? WHERE id=?", (aid, now, body.character_id))
            row = db.fetch_one("SELECT * FROM assets WHERE id=?", (aid,))
            if row:
                created_assets.append(row)
        return {"assets": created_assets, "count": len(created_assets)}

    @router.delete("/assets/{asset_id}")
    def delete_asset(asset_id: str):
        a = db.fetch_one("SELECT * FROM assets WHERE id=?", (asset_id,))
        if not a:
            raise HTTPException(404, "Asset not found")
        p = ROOT_DIR / a["rel_path"]
        if p.exists() and str(p.resolve()).startswith(str(DATA_DIR.resolve())):
            try:
                p.unlink()
            except OSError:
                pass
        db.execute("DELETE FROM assets WHERE id=?", (asset_id,))
        return {"deleted": asset_id}

    # ---- Audio & Timeline ----

    @router.get("/audio")
    def list_audio(project_id: str | None = None):
        if project_id:
            rows = db.fetch_all("SELECT * FROM audio_tracks WHERE project_id=? ORDER BY created_at DESC", (project_id,))
        else:
            rows = db.fetch_all("SELECT * FROM audio_tracks ORDER BY created_at DESC")
        return {"tracks": rows}

    @router.post("/audio/upload")
    async def upload_audio(file: UploadFile = File(...), project_id: str = Form("proj_default"), name: str = Form("")):
        tid = new_id("aud")
        ext = Path(file.filename or "track.wav").suffix.lower() or ".wav"
        dest = AUDIO_DIR / f"{tid}{ext}"
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        analysis = analyze_audio(dest)
        rel = str(dest.relative_to(ROOT_DIR))
        db.execute(
            "INSERT INTO audio_tracks (id, project_id, name, rel_path, duration_s, sample_rate, bpm, beats_json, transitions_json, waveform_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                tid,
                project_id,
                name or (file.filename or "Uploaded Track"),
                rel,
                analysis["duration_s"],
                analysis["sample_rate"],
                analysis["bpm"],
                json.dumps(analysis["beats"]),
                json.dumps(analysis["transitions"]),
                json.dumps(analysis["waveform"]),
                time.time(),
            ),
        )
        return db.fetch_one("SELECT * FROM audio_tracks WHERE id=?", (tid,))

    @router.post("/audio/demo-beat")
    def create_demo_beat(project_id: str = "proj_default", bpm: float = 120.0, duration_s: float = 8.0):
        tid = new_id("aud")
        dest = AUDIO_DIR / f"{tid}_demo.wav"
        synthesize_demo_beat(dest, duration_s=duration_s, bpm=bpm)
        analysis = analyze_audio(dest)
        rel = str(dest.relative_to(ROOT_DIR))
        db.execute(
            "INSERT INTO audio_tracks (id, project_id, name, rel_path, duration_s, sample_rate, bpm, beats_json, transitions_json, waveform_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                tid,
                project_id,
                f"Demo Beat ({int(bpm)} BPM)",
                rel,
                analysis["duration_s"],
                analysis["sample_rate"],
                analysis["bpm"],
                json.dumps(analysis["beats"]),
                json.dumps(analysis["transitions"]),
                json.dumps(analysis["waveform"]),
                time.time(),
            ),
        )
        return db.fetch_one("SELECT * FROM audio_tracks WHERE id=?", (tid,))

    @router.get("/audio/{track_id}/file")
    def get_audio_file(track_id: str, request: Request):
        t = db.fetch_one("SELECT * FROM audio_tracks WHERE id=?", (track_id,))
        if not t:
            raise HTTPException(404, "Audio track not found")
        p = ROOT_DIR / t["rel_path"]
        if not p.exists():
            raise HTTPException(404, "Audio file missing")
        mime = mimetypes.guess_type(str(p))[0] or "audio/wav"
        return _serve_range_file(p, request, mime)

    @router.delete("/audio/{track_id}")
    def delete_audio(track_id: str):
        t = db.fetch_one("SELECT * FROM audio_tracks WHERE id=?", (track_id,))
        if t:
            p = ROOT_DIR / t["rel_path"]
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
            db.execute("DELETE FROM audio_tracks WHERE id=?", (track_id,))
        return {"deleted": track_id}

    @router.get("/projects/{project_id}/timeline")
    def get_timeline(project_id: str):
        clips = db.fetch_all(
            "SELECT * FROM timeline_clips WHERE project_id=? ORDER BY track_index ASC, start_s ASC",
            (project_id,),
        )
        for c in clips:
            c["asset"] = db.fetch_one("SELECT * FROM assets WHERE id=?", (c["asset_id"],))
        return {"clips": clips}

    @router.post("/timeline/clips")
    def add_timeline_clip(body: TimelineClipCreate):
        cid = new_id("clip")
        db.execute(
            "INSERT INTO timeline_clips (id, project_id, shot_id, asset_id, track_index, start_s, duration_s, trim_start_s, label, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (cid, body.project_id, body.shot_id, body.asset_id, body.track_index, body.start_s, body.duration_s, body.trim_start_s, body.label, time.time()),
        )
        return db.fetch_one("SELECT * FROM timeline_clips WHERE id=?", (cid,))

    @router.patch("/timeline/clips/{clip_id}")
    def update_timeline_clip(clip_id: str, body: TimelineClipUpdate):
        existing = db.fetch_one("SELECT * FROM timeline_clips WHERE id=?", (clip_id,))
        if not existing:
            raise HTTPException(404, "Timeline clip not found")
        fields = body.model_dump(exclude_none=True)
        if fields:
            cols = ", ".join(f"{k}=?" for k in fields)
            db.execute(f"UPDATE timeline_clips SET {cols} WHERE id=?", (*fields.values(), clip_id))
        return db.fetch_one("SELECT * FROM timeline_clips WHERE id=?", (clip_id,))

    @router.delete("/timeline/clips/{clip_id}")
    def delete_timeline_clip(clip_id: str):
        db.execute("DELETE FROM timeline_clips WHERE id=?", (clip_id,))
        return {"deleted": clip_id}

    # ---- Lyrics ----

    @router.get("/projects/{project_id}/lyrics")
    def list_lyrics(project_id: str):
        rows = db.fetch_all(
            "SELECT * FROM lyrics_sections WHERE project_id=? ORDER BY order_index ASC, start_s ASC",
            (project_id,),
        )
        return {"sections": rows}

    @router.post("/lyrics")
    def create_lyric_section(body: LyricSectionCreate):
        lid = new_id("lyr")
        db.execute(
            "INSERT INTO lyrics_sections (id, project_id, audio_track_id, title, lyrics_text, start_s, end_s, order_index, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (lid, body.project_id, body.audio_track_id, body.title, body.lyrics_text, body.start_s, body.end_s, body.order_index, time.time()),
        )
        return db.fetch_one("SELECT * FROM lyrics_sections WHERE id=?", (lid,))

    @router.patch("/lyrics/{section_id}")
    def update_lyric_section(section_id: str, body: LyricSectionUpdate):
        existing = db.fetch_one("SELECT * FROM lyrics_sections WHERE id=?", (section_id,))
        if not existing:
            raise HTTPException(404, "Lyric section not found")
        fields = body.model_dump(exclude_none=True)
        if fields:
            cols = ", ".join(f"{k}=?" for k in fields)
            db.execute(f"UPDATE lyrics_sections SET {cols} WHERE id=?", (*fields.values(), section_id))
        return db.fetch_one("SELECT * FROM lyrics_sections WHERE id=?", (section_id,))

    @router.delete("/lyrics/{section_id}")
    def delete_lyric_section(section_id: str):
        db.execute("DELETE FROM lyrics_sections WHERE id=?", (section_id,))
        return {"deleted": section_id}

    @router.post("/lyrics/{section_id}/to-scene")
    def lyric_section_to_scene(section_id: str, body: LyricToSceneRequest):
        sec = db.fetch_one("SELECT * FROM lyrics_sections WHERE id=?", (section_id,))
        if not sec:
            raise HTTPException(404, "Lyric section not found")
        project_id = sec["project_id"]
        now = time.time()
        max_sc = db.fetch_one("SELECT COALESCE(MAX(order_index), -1) AS m FROM scenes WHERE project_id=?", (project_id,))
        sc_order = int((max_sc or {}).get("m", -1)) + 1
        sc_id = new_id("scene")
        db.execute(
            "INSERT INTO scenes (id, project_id, title, description, order_index, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (sc_id, project_id, sec["title"], sec.get("lyrics_text") or "", sc_order, now),
        )
        db.execute("UPDATE lyrics_sections SET scene_id=? WHERE id=?", (sc_id, section_id))

        start_s = float(sec.get("start_s") or 0.0)
        end_s = float(sec.get("end_s") or (start_s + 4.0))
        total_dur = max(1.0, end_s - start_s)
        target_dur = max(1.0, min(10.0, float(body.shot_duration_s or 3.5)))
        num_shots = max(1, int(round(total_dur / target_dur)))
        shot_dur = total_dur / num_shots

        lines = [ln.strip() for ln in (sec.get("lyrics_text") or "").splitlines() if ln.strip()]
        created_shots: list[dict[str, Any]] = []
        for i in range(num_shots):
            if lines:
                line_start = (i * len(lines)) // num_shots
                line_end = ((i + 1) * len(lines)) // num_shots
                chunk = " / ".join(lines[line_start:max(line_start + 1, line_end)]) if line_start < len(lines) else ""
            else:
                chunk = ""
            shid = new_id("shot")
            sh_start = start_s + i * shot_dur
            db.execute(
                "INSERT INTO shots (id, project_id, scene_id, title, prompt, duration_s, start_s, lyric_line, order_index, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?, ?)",
                (
                    shid,
                    project_id,
                    sc_id,
                    f"{sec['title']} — Shot {i + 1}",
                    chunk or sec["title"],
                    round(shot_dur, 3),
                    round(sh_start, 3),
                    chunk,
                    i,
                    now,
                    now,
                ),
            )
            sh = db.fetch_one("SELECT * FROM shots WHERE id=?", (shid,))
            if sh:
                created_shots.append(sh)

        scene = db.fetch_one("SELECT * FROM scenes WHERE id=?", (sc_id,))
        return {"scene": scene, "shots": created_shots, "section_id": section_id}

    # ---- LoRAs ----

    @router.get("/loras")
    def list_loras():
        LORAS_DIR.mkdir(parents=True, exist_ok=True)
        loras = []
        for p in sorted(LORAS_DIR.glob("*.safetensors")):
            loras.append({"name": p.name, "path": str(p), "size_bytes": p.stat().st_size})
        return {"loras": loras}

    @router.post("/loras/upload")
    async def upload_lora(file: UploadFile = File(...)):
        fname = Path(file.filename or "lora.safetensors").name
        if not fname.endswith(".safetensors"):
            raise HTTPException(400, "Only .safetensors LoRA files are supported")
        LORAS_DIR.mkdir(parents=True, exist_ok=True)
        dest = LORAS_DIR / fname
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        return {"name": dest.name, "path": str(dest), "size_bytes": dest.stat().st_size}

    # ---- Benchmarks ----

    @router.get("/benchmarks")
    def get_benchmarks():
        results: dict[str, Any] = {"hardware": inspect_hardware().to_dict(), "runs": []}
        if BENCHMARK_RESULTS_PATH.exists():
            try:
                results = json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            **results,
            "models": list_models(),
            "recommendations": TASK_RECOMMENDATIONS,
        }

    # ---- Export ----

    @router.get("/exports")
    def list_exports(project_id: str | None = None):
        if project_id:
            rows = db.fetch_all("SELECT * FROM exports WHERE project_id=? ORDER BY created_at DESC", (project_id,))
        else:
            rows = db.fetch_all("SELECT * FROM exports ORDER BY created_at DESC")
        return {"exports": rows}

    @router.post("/export")
    def create_export(body: ExportRequest):
        if not body.clips:
            raise HTTPException(400, "At least one clip is required for export")
        eid = new_id("exp")
        settings = {
            "width": body.width,
            "height": body.height,
            "fps": body.fps,
            "upscale": body.upscale,
            "upscaler": body.upscaler,
            "interpolate_fps": body.interpolate_fps,
            "transition": body.transition,
            "crossfade_s": body.crossfade_s,
            "codec": body.codec,
            "crf": body.crf,
            "audio_fade_out_s": body.audio_fade_out_s,
        }
        db.execute(
            "INSERT INTO exports (id, project_id, audio_track_id, settings_json, status, created_at) "
            "VALUES (?, ?, ?, ?, 'queued', ?)",
            (eid, body.project_id, body.audio_track_id, json.dumps(settings), time.time()),
        )
        job = queue.enqueue(
            "export",
            {
                "export_id": eid,
                "clips": body.clips,
                "audio_track_id": body.audio_track_id,
                "settings": settings,
            },
            model_id="ffmpeg-export",
            project_id=body.project_id,
            priority=8,
        )
        return {"export_id": eid, "job": job}

    @router.get("/exports/{export_id}/file")
    def download_export(export_id: str, request: Request):
        e = db.fetch_one("SELECT * FROM exports WHERE id=?", (export_id,))
        if not e or not e.get("rel_path"):
            raise HTTPException(404, "Export not found or not finished")
        p = ROOT_DIR / e["rel_path"]
        if not p.exists():
            raise HTTPException(404, "Export file missing on disk")
        return _serve_range_file(p, request, "video/mp4")

    return router
