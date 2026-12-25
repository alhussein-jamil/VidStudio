"""Full-featured VidStudio MCP server using the official `mcp` 2.x SDK (`MCPServer`).

Covers every endpoint in VidStudio:
- System, hardware telemetry, cache, models, style presets, recommendations, benchmarks
- Projects (create/list/get/update/delete)
- Characters (CRUD, multi-photo upload, primary/ref management)
- Storyboard (scenes, shots, Start/Mid/End frames, reorder, chain-animate, sync to timeline)
- Generation (image, video, chained FLF2V/I2V with optional wait + live progress)
- Jobs (list, inspect, wait, cancel, retry, set_priority)
- Assets & LoRAs (list, inspect, upload, video frame extraction, delete, LoRA upload/list)
- Audio, Lyrics & Timeline (upload, demo beat, lyrics sections CRUD & to-scene, clip editor)
- Exports (timeline, storyboard, or explicit clips with Real-ESRGAN Anime/Photo upscaling)
- Resources & Prompts for agent workflows
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Literal

from mcp.server.mcpserver import Context, MCPServer

from backend.mcp_server.client import VidStudioAPIError, VidStudioClient

mcp = MCPServer(
    name="vidstudio",
    title="VidStudio",
    description=(
        "Local-first AI filmmaking and music-video production studio. Controls projects, "
        "characters with multi-photo consistency, storyboards (Start/Mid/End frames), "
        "image/video generation (FLUX.2 Klein, Z-Image Turbo, LTX-Video 2B, Wan 2.2 TI2V-5B), "
        "audio beat detection, lyrics-to-scene chunking, timeline editing, and Real-ESRGAN export."
    ),
    version="1.0.0",
    instructions=(
        "Use vidstudio_list_models / vidstudio_recommend_model to choose the best local model for "
        "each task. For real-person consistency (e.g. turning photos into anime characters), upload "
        "all reference photos via vidstudio_upload_character_photos and pass character_ids into "
        "vidstudio_generate_image. For 3.5-minute music videos, upload the soundtrack with "
        "vidstudio_upload_audio, create timed lyric sections with vidstudio_manage_lyrics, split "
        "them into storyboard scenes/shots, animate shots with vidstudio_chain_animate_shot, "
        "sync to timeline, and export with vidstudio_export_video (upscaler='realesrgan-anime')."
    ),
)

_client = VidStudioClient()


def configure_client(base_url: str | None = None, autostart: bool | None = None) -> VidStudioClient:
    global _client
    _client.close()
    _client = VidStudioClient(base_url=base_url, autostart=autostart)
    return _client


def _c() -> VidStudioClient:
    return _client


async def _wait_for_job_async(
    job_id: str,
    timeout_s: float = 600.0,
    poll_interval_s: float = 1.5,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Poll a VidStudio job until terminal state, reporting MCP progress when available."""
    t0 = time.monotonic()
    last_progress = -1.0
    while True:
        job = _c().get(f"/api/jobs/{job_id}")
        status = job.get("status", "")
        prog = float(job.get("progress") or 0.0)
        stage = str(job.get("stage") or status)
        if ctx is not None and prog != last_progress:
            try:
                await ctx.report_progress(
                    progress=round(prog * 100.0, 1),
                    total=100.0,
                    message=f"{job.get('job_type', 'job')} [{job.get('model_id', '')}] {stage} "
                    f"({job.get('current_step', 0)}/{job.get('total_steps', 0)})",
                )
            except Exception:
                pass
            last_progress = prog

        if status in ("completed", "failed", "cancelled", "interrupted"):
            return job
        if time.monotonic() - t0 >= timeout_s:
            raise VidStudioAPIError(
                f"Timed out waiting for job {job_id} after {timeout_s:.0f}s (last status={status}, stage={stage})."
            )
        await asyncio.sleep(poll_interval_s)


# =============================================================================
# System, Models & Benchmarks
# =============================================================================


@mcp.tool()
def vidstudio_system_status() -> dict[str, Any]:
    """Return VidStudio health, GPU/CPU/RAM hardware profile, live telemetry, and loaded pipelines."""
    health = _c().get("/api/health")
    hw = _c().get("/api/system/hardware")
    tel = _c().get("/api/system/telemetry")
    return {"health": health, **hw, "telemetry": tel}


@mcp.tool()
def vidstudio_clear_cache() -> dict[str, Any]:
    """Evict cached models from RAM and flush CUDA VRAM immediately."""
    return _c().post("/api/system/clear-cache")


@mcp.tool()
def vidstudio_list_models(
    kind: Literal["image", "video"] | None = None,
    supported_only: bool = False,
) -> dict[str, Any]:
    """List image/video models, presets, style_presets, task recommendations, and currently loaded pipelines."""
    return _c().get(
        "/api/models",
        params={"kind": kind, "supported_only": True if supported_only else None},
    )


@mcp.tool()
def vidstudio_recommend_model(task: str = "t2i_fast") -> dict[str, Any]:
    """Return the auto-recommended model and preset for a production task.

    Common tasks: t2i_fast, t2i_quality, image_edit, character_consistency,
    storyboard_keyframe, anime_keyframe, anime_environment, anime_video,
    t2v_fast, t2v_quality, i2v_quality, first_last_frame, music_video_cuts.
    """
    return _c().get("/api/models/recommend", params={"task": task})


@mcp.tool()
def vidstudio_get_benchmarks() -> dict[str, Any]:
    """Return measured RTX hardware benchmark results, license audit, and task recommendations."""
    return _c().get("/api/benchmarks")


# =============================================================================
# Projects
# =============================================================================


@mcp.tool()
def vidstudio_list_projects() -> dict[str, Any]:
    """List all VidStudio projects."""
    return _c().get("/api/projects")


@mcp.tool()
def vidstudio_get_project(project_id: str) -> dict[str, Any]:
    """Fetch a single project's metadata, aspect ratio, FPS, style preset, and Style Bible prompt."""
    return _c().get(f"/api/projects/{project_id}")


@mcp.tool()
def vidstudio_create_project(
    name: str,
    description: str = "",
    aspect_ratio: str = "16:9",
    target_fps: int = 24,
    style_preset: str = "none",
    style_prompt: str = "",
) -> dict[str, Any]:
    """Create a new VidStudio project (and default opening scene).

    style_preset options: none, anime_film, anime_cel, ghibli_painterly,
    cinematic_live, cyberpunk_noir, 3d_stylized.
    """
    created = _c().post(
        "/api/projects",
        {
            "name": name,
            "description": description,
            "aspect_ratio": aspect_ratio,
            "target_fps": target_fps,
            "style_prompt": style_prompt,
        },
    )
    if style_preset and style_preset != "none":
        patch: dict[str, Any] = {"style_preset": style_preset}
        if not style_prompt:
            models = _c().get("/api/models")
            preset_info = (models.get("style_presets") or {}).get(style_preset)
            if preset_info and preset_info.get("prompt"):
                patch["style_prompt"] = preset_info["prompt"]
        created = _c().patch(f"/api/projects/{created['id']}", patch)
    return created


@mcp.tool()
def vidstudio_update_project(
    project_id: str,
    name: str | None = None,
    description: str | None = None,
    aspect_ratio: str | None = None,
    target_fps: int | None = None,
    style_preset: str | None = None,
    style_prompt: str | None = None,
) -> dict[str, Any]:
    """Update a project's metadata, aspect ratio, FPS, style preset, or Style Bible prompt."""
    body = {
        k: v
        for k, v in {
            "name": name,
            "description": description,
            "aspect_ratio": aspect_ratio,
            "target_fps": target_fps,
            "style_preset": style_preset,
            "style_prompt": style_prompt,
        }.items()
        if v is not None
    }
    return _c().patch(f"/api/projects/{project_id}", body)


@mcp.tool()
def vidstudio_delete_project(project_id: str) -> dict[str, Any]:
    """Delete a project (cannot delete proj_default)."""
    return _c().delete(f"/api/projects/{project_id}")


# =============================================================================
# Characters
# =============================================================================


@mcp.tool()
def vidstudio_list_characters(project_id: str | None = None) -> dict[str, Any]:
    """List characters with their primary photo and reference sheet images."""
    return _c().get("/api/characters", params={"project_id": project_id})


@mcp.tool()
def vidstudio_create_character(
    name: str,
    project_id: str = "proj_default",
    description: str = "",
    appearance_prompt: str = "",
    outfit_prompt: str = "",
    style_prompt: str = "",
) -> dict[str, Any]:
    """Create a persistent character profile for consistent identity across scenes."""
    return _c().post(
        "/api/characters",
        {
            "project_id": project_id,
            "name": name,
            "description": description,
            "appearance_prompt": appearance_prompt,
            "outfit_prompt": outfit_prompt,
            "style_prompt": style_prompt,
        },
    )


@mcp.tool()
def vidstudio_update_character(
    character_id: str,
    name: str | None = None,
    description: str | None = None,
    appearance_prompt: str | None = None,
    outfit_prompt: str | None = None,
    style_prompt: str | None = None,
    primary_asset_id: str | None = None,
) -> dict[str, Any]:
    """Update a character's traits or primary reference image."""
    body = {
        k: v
        for k, v in {
            "name": name,
            "description": description,
            "appearance_prompt": appearance_prompt,
            "outfit_prompt": outfit_prompt,
            "style_prompt": style_prompt,
            "primary_asset_id": primary_asset_id,
        }.items()
        if v is not None
    }
    return _c().patch(f"/api/characters/{character_id}", body)


@mcp.tool()
def vidstudio_upload_character_photos(character_id: str, file_paths: list[str]) -> dict[str, Any]:
    """Upload one or more real local photos directly into a character's reference gallery."""
    return _c().upload_files(f"/api/characters/{character_id}/upload-photos", file_paths)


@mcp.tool()
def vidstudio_manage_character_ref(
    action: Literal["add_asset", "set_primary", "delete_ref"],
    character_id: str,
    asset_id: str | None = None,
    ref_id: str | None = None,
    label: str = "reference",
) -> dict[str, Any]:
    """Add an existing image asset as a character reference, set primary image, or delete a reference."""
    if action == "add_asset":
        if not asset_id:
            raise VidStudioAPIError("asset_id is required for action='add_asset'")
        return _c().post(
            f"/api/characters/{character_id}/refs",
            {"asset_id": asset_id, "label": label},
        )
    if action == "set_primary":
        if not asset_id:
            raise VidStudioAPIError("asset_id is required for action='set_primary'")
        return _c().post(f"/api/characters/{character_id}/primary/{asset_id}")
    if not ref_id:
        raise VidStudioAPIError("ref_id is required for action='delete_ref'")
    return _c().delete(f"/api/characters/{character_id}/refs/{ref_id}")


@mcp.tool()
def vidstudio_delete_character(character_id: str) -> dict[str, Any]:
    """Delete a character profile."""
    return _c().delete(f"/api/characters/{character_id}")


# =============================================================================
# Storyboard (Scenes & Shots)
# =============================================================================


@mcp.tool()
def vidstudio_get_storyboard(project_id: str = "proj_default") -> dict[str, Any]:
    """Return all scenes and shots for a project, including Start/Mid/End frame and video asset objects."""
    return _c().get(f"/api/projects/{project_id}/storyboard")


@mcp.tool()
def vidstudio_create_scene(
    project_id: str,
    title: str,
    description: str = "",
    order_index: int = 0,
) -> dict[str, Any]:
    """Create a new scene inside a project's storyboard."""
    return _c().post(
        "/api/scenes",
        {
            "project_id": project_id,
            "title": title,
            "description": description,
            "order_index": order_index,
        },
    )


@mcp.tool()
def vidstudio_delete_scene(scene_id: str) -> dict[str, Any]:
    """Delete a scene and its shots."""
    return _c().delete(f"/api/scenes/{scene_id}")


@mcp.tool()
def vidstudio_create_shot(
    project_id: str,
    scene_id: str,
    title: str,
    prompt: str = "",
    motion_prompt: str = "",
    negative_prompt: str = "",
    camera_control: str = "",
    duration_s: float = 3.0,
    start_s: float = 0.0,
    lyric_line: str = "",
    order_index: int = 0,
    character_ids: list[str] | None = None,
    style_ref_asset_id: str | None = None,
    keyframe_asset_id: str | None = None,
    mid_frame_asset_id: str | None = None,
    last_frame_asset_id: str | None = None,
    lora_path: str = "",
    lora_scale: float = 0.8,
) -> dict[str, Any]:
    """Create a shot in a scene with optional Start/Mid/End frame refs, character IDs, lyric line, and LoRA."""
    return _c().post(
        "/api/shots",
        {
            "project_id": project_id,
            "scene_id": scene_id,
            "title": title,
            "prompt": prompt,
            "motion_prompt": motion_prompt,
            "negative_prompt": negative_prompt,
            "camera_control": camera_control,
            "duration_s": duration_s,
            "start_s": start_s,
            "lyric_line": lyric_line,
            "order_index": order_index,
            "character_ids": character_ids or [],
            "style_ref_asset_id": style_ref_asset_id,
            "keyframe_asset_id": keyframe_asset_id,
            "mid_frame_asset_id": mid_frame_asset_id,
            "last_frame_asset_id": last_frame_asset_id,
            "lora_path": lora_path,
            "lora_scale": lora_scale,
        },
    )


@mcp.tool()
def vidstudio_update_shot(
    shot_id: str,
    title: str | None = None,
    prompt: str | None = None,
    motion_prompt: str | None = None,
    negative_prompt: str | None = None,
    camera_control: str | None = None,
    duration_s: float | None = None,
    start_s: float | None = None,
    lyric_line: str | None = None,
    order_index: int | None = None,
    character_ids: list[str] | None = None,
    style_ref_asset_id: str | None = None,
    keyframe_asset_id: str | None = None,
    mid_frame_asset_id: str | None = None,
    last_frame_asset_id: str | None = None,
    video_asset_id: str | None = None,
    lora_path: str | None = None,
    lora_scale: float | None = None,
    status: str | None = None,
) -> dict[str, Any]:
    """Update any field of an individual shot independently."""
    body = {
        k: v
        for k, v in {
            "title": title,
            "prompt": prompt,
            "motion_prompt": motion_prompt,
            "negative_prompt": negative_prompt,
            "camera_control": camera_control,
            "duration_s": duration_s,
            "start_s": start_s,
            "lyric_line": lyric_line,
            "order_index": order_index,
            "character_ids": character_ids,
            "style_ref_asset_id": style_ref_asset_id,
            "keyframe_asset_id": keyframe_asset_id,
            "mid_frame_asset_id": mid_frame_asset_id,
            "last_frame_asset_id": last_frame_asset_id,
            "video_asset_id": video_asset_id,
            "lora_path": lora_path,
            "lora_scale": lora_scale,
            "status": status,
        }.items()
        if v is not None
    }
    return _c().patch(f"/api/shots/{shot_id}", body)


@mcp.tool()
def vidstudio_reorder_shots(project_id: str, shot_ids: list[str]) -> dict[str, Any]:
    """Reorder shots in a project according to the exact sequence of shot_ids."""
    return _c().post(f"/api/projects/{project_id}/shots/reorder", {"shot_ids": shot_ids})


@mcp.tool()
def vidstudio_delete_shot(shot_id: str) -> dict[str, Any]:
    """Delete a shot from its scene."""
    return _c().delete(f"/api/shots/{shot_id}")


# =============================================================================
# Generation (Image, Video, Chained Animation)
# =============================================================================


@mcp.tool()
async def vidstudio_generate_image(
    prompt: str,
    model_id: str = "flux2-klein-4b",
    preset: Literal["fast", "balanced", "quality"] = "balanced",
    project_id: str = "proj_default",
    negative_prompt: str = "",
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    guidance_scale: float | None = None,
    seed: int = -1,
    reference_asset_ids: list[str] | None = None,
    character_ids: list[str] | None = None,
    strength: float = 0.75,
    shot_id: str | None = None,
    target: Literal["keyframe", "mid_frame", "last_frame"] = "keyframe",
    character_id: str | None = None,
    ref_label: str = "reference",
    lora_path: str = "",
    lora_scale: float = 0.8,
    tags: list[str] | None = None,
    priority: int = 5,
    wait: bool = False,
    timeout_s: float = 300.0,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Enqueue (and optionally wait for) image generation or multi-reference editing.

    Supports FLUX.2 [klein] 4B (T2I + multi-ref I2I/character lock) and Z-Image Turbo 6B (T2I quality).
    """
    job = _c().post(
        "/api/generate/image",
        {
            "project_id": project_id,
            "model_id": model_id,
            "preset": preset,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "reference_asset_ids": reference_asset_ids or [],
            "character_ids": character_ids or [],
            "strength": strength,
            "shot_id": shot_id,
            "target": target,
            "character_id": character_id,
            "ref_label": ref_label,
            "lora_path": lora_path,
            "lora_scale": lora_scale,
            "tags": tags or [],
            "priority": priority,
        },
    )
    if wait:
        return await _wait_for_job_async(job["id"], timeout_s=timeout_s, ctx=ctx)
    return job


@mcp.tool()
async def vidstudio_generate_video(
    prompt: str,
    model_id: str = "ltx-video-2b",
    preset: Literal["fast", "balanced", "quality"] = "fast",
    project_id: str = "proj_default",
    negative_prompt: str = "",
    width: int | None = None,
    height: int | None = None,
    num_frames: int | None = None,
    fps: int | None = None,
    steps: int | None = None,
    guidance_scale: float | None = None,
    seed: int = -1,
    first_frame_asset_id: str | None = None,
    last_frame_asset_id: str | None = None,
    shot_id: str | None = None,
    lora_path: str = "",
    lora_scale: float = 0.8,
    tags: list[str] | None = None,
    priority: int = 5,
    wait: bool = False,
    timeout_s: float = 600.0,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Enqueue (and optionally wait for) T2V, I2V, or First+Last Frame video generation.

    Supports ltx-video-2b (fast previz, FLF2V via LTXConditionPipeline) and
    wan22-ti2v-5b (hero quality / anime motion, FLF2V via last_image).
    """
    job = _c().post(
        "/api/generate/video",
        {
            "project_id": project_id,
            "model_id": model_id,
            "preset": preset,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "fps": fps,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "seed": seed,
            "first_frame_asset_id": first_frame_asset_id,
            "last_frame_asset_id": last_frame_asset_id,
            "shot_id": shot_id,
            "lora_path": lora_path,
            "lora_scale": lora_scale,
            "tags": tags or [],
            "priority": priority,
        },
    )
    if wait:
        return await _wait_for_job_async(job["id"], timeout_s=timeout_s, ctx=ctx)
    return job


@mcp.tool()
async def vidstudio_chain_animate_shot(
    shot_id: str,
    model_id: str = "ltx-video-2b",
    preset: Literal["fast", "balanced", "quality"] = "fast",
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    fps: int = 24,
    seed: int = -1,
    lora_path: str = "",
    lora_scale: float = 0.8,
    wait: bool = False,
    timeout_s: float = 900.0,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Animate a storyboard shot across Start->Mid->End (or Start->End / Start-only) and stitch into one clip."""
    job = _c().post(
        f"/api/shots/{shot_id}/chain-animate",
        {
            "model_id": model_id,
            "preset": preset,
            "width": width,
            "height": height,
            "steps": steps,
            "fps": fps,
            "seed": seed,
            "lora_path": lora_path,
            "lora_scale": lora_scale,
        },
    )
    if wait:
        return await _wait_for_job_async(job["id"], timeout_s=timeout_s, ctx=ctx)
    return job


# =============================================================================
# Jobs
# =============================================================================


@mcp.tool()
def vidstudio_list_jobs(
    status: Literal["queued", "running", "completed", "failed", "cancelled", "interrupted"] | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """List generation and export jobs from the persistent SQLite queue."""
    return _c().get("/api/jobs", params={"status": status, "limit": limit})


@mcp.tool()
def vidstudio_get_job(job_id: str) -> dict[str, Any]:
    """Inspect a job's status, step progress, stage, result asset, and error message."""
    return _c().get(f"/api/jobs/{job_id}")


@mcp.tool()
async def vidstudio_wait_job(
    job_id: str,
    timeout_s: float = 600.0,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Block until a job finishes (completed, failed, cancelled, or interrupted) with live progress."""
    return await _wait_for_job_async(job_id, timeout_s=timeout_s, ctx=ctx)


@mcp.tool()
def vidstudio_manage_job(
    job_id: str,
    action: Literal["cancel", "retry", "set_priority"],
    priority: int | None = None,
) -> dict[str, Any]:
    """Cancel, retry, or change the priority of a generation/export job."""
    if action == "cancel":
        return _c().post(f"/api/jobs/{job_id}/cancel")
    if action == "retry":
        return _c().post(f"/api/jobs/{job_id}/retry")
    if priority is None:
        raise VidStudioAPIError("priority is required for action='set_priority'")
    return _c().patch(f"/api/jobs/{job_id}/priority", {"priority": priority})


# =============================================================================
# Assets & LoRAs
# =============================================================================


@mcp.tool()
def vidstudio_list_assets(
    kind: Literal["image", "video", "export", "other"] | None = None,
    q: str = "",
    model_id: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """Browse/search generated and uploaded media assets with disk paths and metadata."""
    return _c().get(
        "/api/assets",
        params={"kind": kind, "q": q or None, "model_id": model_id, "limit": limit},
    )


@mcp.tool()
def vidstudio_get_asset(asset_id: str) -> dict[str, Any]:
    """Get full reproducible parameters, seed, metrics, and local abs_path for one asset."""
    return _c().get(f"/api/assets/{asset_id}")


@mcp.tool()
def vidstudio_upload_asset(
    file_path: str,
    project_id: str = "proj_default",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Upload a local image or video file into the VidStudio Asset Library."""
    return _c().upload_file(
        "/api/assets/upload",
        file_path,
        field_name="file",
        form_data={"project_id": project_id, "tags": json.dumps(tags or [])},
    )


@mcp.tool()
def vidstudio_extract_video_frames(
    asset_id: str,
    count: int = 6,
    character_id: str | None = None,
    label_prefix: str = "video_frame",
) -> dict[str, Any]:
    """Extract evenly spaced crisp PNG frames from a video asset (optionally linking to a character)."""
    return _c().post(
        f"/api/assets/{asset_id}/extract-frames",
        {"count": count, "character_id": character_id, "label_prefix": label_prefix},
    )


@mcp.tool()
def vidstudio_delete_asset(asset_id: str) -> dict[str, Any]:
    """Delete an asset from the database and disk."""
    return _c().delete(f"/api/assets/{asset_id}")


@mcp.tool()
def vidstudio_manage_loras(
    action: Literal["list", "upload"],
    file_path: str | None = None,
) -> dict[str, Any]:
    """List installed `.safetensors` LoRAs in data/loras/ or upload a local LoRA file."""
    if action == "list":
        return _c().get("/api/loras")
    if not file_path:
        raise VidStudioAPIError("file_path is required for action='upload'")
    return _c().upload_file("/api/loras/upload", file_path, field_name="file")


# =============================================================================
# Audio, Lyrics & Timeline
# =============================================================================


@mcp.tool()
def vidstudio_list_audio(project_id: str | None = None) -> dict[str, Any]:
    """List imported audio tracks with detected BPM, beat timestamps, transitions, and waveform peaks."""
    return _c().get("/api/audio", params={"project_id": project_id})


@mcp.tool()
def vidstudio_upload_audio(
    file_path: str,
    project_id: str = "proj_default",
    name: str = "",
) -> dict[str, Any]:
    """Upload a local song (MP3/WAV/FLAC/etc.) and run local librosa BPM, beat, and transition detection."""
    return _c().upload_file(
        "/api/audio/upload",
        file_path,
        field_name="file",
        form_data={"project_id": project_id, "name": name},
    )


@mcp.tool()
def vidstudio_create_demo_beat(
    project_id: str = "proj_default",
    bpm: float = 120.0,
    duration_s: float = 8.0,
) -> dict[str, Any]:
    """Synthesize and analyze a local test beat WAV track."""
    return _c().post(
        "/api/audio/demo-beat",
        params={"project_id": project_id, "bpm": bpm, "duration_s": duration_s},
    )


@mcp.tool()
def vidstudio_delete_audio(track_id: str) -> dict[str, Any]:
    """Delete an audio track."""
    return _c().delete(f"/api/audio/{track_id}")


@mcp.tool()
def vidstudio_manage_lyrics(
    action: Literal["list", "create", "update", "delete", "to_scene"],
    project_id: str = "proj_default",
    section_id: str | None = None,
    audio_track_id: str | None = None,
    title: str | None = None,
    lyrics_text: str | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
    order_index: int | None = None,
    shot_duration_s: float = 3.5,
) -> dict[str, Any]:
    """Manage timed lyric sections (Verse/Chorus/Bridge) and auto-chunk them into storyboard scenes/shots."""
    if action == "list":
        return _c().get(f"/api/projects/{project_id}/lyrics")
    if action == "create":
        return _c().post(
            "/api/lyrics",
            {
                "project_id": project_id,
                "audio_track_id": audio_track_id,
                "title": title or "Section",
                "lyrics_text": lyrics_text or "",
                "start_s": float(start_s or 0.0),
                "end_s": float(end_s if end_s is not None else 4.0),
                "order_index": int(order_index or 0),
            },
        )
    if not section_id:
        raise VidStudioAPIError(f"section_id is required for action='{action}'")
    if action == "update":
        body = {
            k: v
            for k, v in {
                "title": title,
                "lyrics_text": lyrics_text,
                "start_s": start_s,
                "end_s": end_s,
                "order_index": order_index,
                "audio_track_id": audio_track_id,
            }.items()
            if v is not None
        }
        return _c().patch(f"/api/lyrics/{section_id}", body)
    if action == "delete":
        return _c().delete(f"/api/lyrics/{section_id}")
    return _c().post(f"/api/lyrics/{section_id}/to-scene", {"shot_duration_s": shot_duration_s})


@mcp.tool()
def vidstudio_get_timeline(project_id: str = "proj_default") -> dict[str, Any]:
    """Get all timeline clips for a project ordered by track and start_s."""
    return _c().get(f"/api/projects/{project_id}/timeline")


@mcp.tool()
def vidstudio_manage_timeline_clip(
    action: Literal["add", "update", "delete"],
    project_id: str = "proj_default",
    clip_id: str | None = None,
    shot_id: str | None = None,
    asset_id: str | None = None,
    track_index: int | None = None,
    start_s: float | None = None,
    duration_s: float | None = None,
    trim_start_s: float | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Add, edit timing/trim/label, or delete a clip on the project timeline."""
    if action == "add":
        if not asset_id:
            raise VidStudioAPIError("asset_id is required for action='add'")
        return _c().post(
            "/api/timeline/clips",
            {
                "project_id": project_id,
                "shot_id": shot_id,
                "asset_id": asset_id,
                "track_index": int(track_index or 0),
                "start_s": float(start_s or 0.0),
                "duration_s": float(duration_s if duration_s is not None else 2.0),
                "trim_start_s": float(trim_start_s or 0.0),
                "label": label or "",
            },
        )
    if not clip_id:
        raise VidStudioAPIError(f"clip_id is required for action='{action}'")
    if action == "delete":
        return _c().delete(f"/api/timeline/clips/{clip_id}")
    body = {
        k: v
        for k, v in {
            "track_index": track_index,
            "start_s": start_s,
            "duration_s": duration_s,
            "trim_start_s": trim_start_s,
            "label": label,
        }.items()
        if v is not None
    }
    return _c().patch(f"/api/timeline/clips/{clip_id}", body)


@mcp.tool()
def vidstudio_sync_storyboard_to_timeline(project_id: str = "proj_default") -> dict[str, Any]:
    """Replace the project timeline with all storyboard shots in scene/shot order."""
    return _c().post(f"/api/projects/{project_id}/storyboard-to-timeline")


# =============================================================================
# Export
# =============================================================================


@mcp.tool()
def vidstudio_list_exports(project_id: str | None = None) -> dict[str, Any]:
    """List completed and queued video exports."""
    return _c().get("/api/exports", params={"project_id": project_id})


@mcp.tool()
async def vidstudio_export_video(
    project_id: str = "proj_default",
    source: Literal["timeline", "storyboard", "clips"] = "timeline",
    clips: list[dict[str, Any]] | None = None,
    audio_track_id: str | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 24,
    upscale: Literal[1, 2] = 1,
    upscaler: Literal["lanczos", "realesrgan-anime", "realesrgan-photo"] = "lanczos",
    interpolate_fps: int = 0,
    transition: Literal["cut", "crossfade"] = "cut",
    crossfade_s: float = 0.35,
    codec: Literal["libx264", "libx265"] = "libx264",
    crf: int = 20,
    audio_fade_out_s: float = 1.0,
    wait: bool = False,
    timeout_s: float = 900.0,
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Assemble and render a final MP4 from timeline, storyboard shots, or explicit clip specs.

    Each clip spec dict accepts `{asset_id, duration_s, trim_start_s?}`.
    """
    resolved_clips: list[dict[str, Any]] = []
    if source == "clips":
        resolved_clips = list(clips or [])
    elif source == "storyboard":
        sb = _c().get(f"/api/projects/{project_id}/storyboard")
        for sc in sb.get("scenes") or []:
            for sh in sc.get("shots") or []:
                aid = sh.get("video_asset_id") or sh.get("keyframe_asset_id")
                if aid:
                    resolved_clips.append(
                        {"asset_id": aid, "duration_s": float(sh.get("duration_s") or 2.0), "trim_start_s": 0.0}
                    )
    else:
        tl = _c().get(f"/api/projects/{project_id}/timeline")
        for c in tl.get("clips") or []:
            resolved_clips.append(
                {
                    "asset_id": c["asset_id"],
                    "duration_s": float(c.get("duration_s") or 2.0),
                    "trim_start_s": float(c.get("trim_start_s") or 0.0),
                }
            )

    if not resolved_clips:
        raise VidStudioAPIError(f"No clips available from source='{source}' for project '{project_id}'.")

    resp = _c().post(
        "/api/export",
        {
            "project_id": project_id,
            "audio_track_id": audio_track_id,
            "clips": resolved_clips,
            "width": width,
            "height": height,
            "fps": fps,
            "upscale": upscale,
            "upscaler": upscaler,
            "interpolate_fps": interpolate_fps,
            "transition": transition,
            "crossfade_s": crossfade_s,
            "codec": codec,
            "crf": crf,
            "audio_fade_out_s": audio_fade_out_s,
        },
    )
    if wait:
        job = await _wait_for_job_async(resp["job"]["id"], timeout_s=timeout_s, ctx=ctx)
        return {"export_id": resp["export_id"], "job": job}
    return resp


# =============================================================================
# Resources
# =============================================================================


@mcp.resource("vidstudio://hardware", mime_type="application/json")
def resource_hardware() -> str:
    """Current hardware profile, live GPU/RAM/CPU telemetry, and loaded pipelines."""
    return json.dumps(vidstudio_system_status(), indent=2)


@mcp.resource("vidstudio://models", mime_type="application/json")
def resource_models() -> str:
    """Registered image/video models, presets, style presets, and task recommendations."""
    return json.dumps(vidstudio_list_models(), indent=2)


@mcp.resource("vidstudio://benchmarks", mime_type="application/json")
def resource_benchmarks() -> str:
    """Measured hardware benchmarks and license audit."""
    return json.dumps(vidstudio_get_benchmarks(), indent=2)


@mcp.resource("vidstudio://projects", mime_type="application/json")
def resource_projects() -> str:
    """All VidStudio projects."""
    return json.dumps(vidstudio_list_projects(), indent=2)


@mcp.resource("vidstudio://projects/{project_id}/storyboard", mime_type="application/json")
def resource_storyboard(project_id: str) -> str:
    """Complete storyboard (scenes and shots) for a project."""
    return json.dumps(vidstudio_get_storyboard(project_id), indent=2)


# =============================================================================
# Prompts
# =============================================================================


@mcp.prompt()
def plan_music_video(
    song_title: str,
    style: str = "anime_film",
    duration_s: int = 210,
) -> str:
    """Guide an AI agent through planning and producing a full music video in VidStudio."""
    return (
        f"Plan and produce a {duration_s}s music video for '{song_title}' using style preset '{style}'.\n"
        "Steps:\n"
        "1. Call `vidstudio_system_status` and `vidstudio_list_models` to confirm GPU headroom.\n"
        "2. Create a project with `vidstudio_create_project` using the requested style_preset.\n"
        "3. Upload the song with `vidstudio_upload_audio` to extract BPM, beats, and transitions.\n"
        "4. Create timed lyric sections (`vidstudio_manage_lyrics(action='create')`) and chunk them into "
        "3–4s storyboard shots (`action='to_scene'`).\n"
        "5. Create characters and upload real reference photos (`vidstudio_upload_character_photos`) or "
        "extract frames from reference video (`vidstudio_extract_video_frames`).\n"
        "6. Generate Start/Mid/End keyframes (`vidstudio_generate_image` with `character_ids`) and animate "
        "chained clips (`vidstudio_chain_animate_shot`).\n"
        "7. Call `vidstudio_sync_storyboard_to_timeline` and export with `vidstudio_export_video` "
        "(use `upscale=2, upscaler='realesrgan-anime'` for anime projects)."
    )


@mcp.prompt()
def create_consistent_character(
    name: str,
    style: str = "anime_film",
    reference_description: str = "",
) -> str:
    """Guide an AI agent through building a consistent multi-reference character in VidStudio."""
    return (
        f"Create a consistent character named '{name}' in style '{style}'. {reference_description}\n"
        "1. Create the profile via `vidstudio_create_character`.\n"
        "2. Attach 2–4 real photos via `vidstudio_upload_character_photos` (or extract frames from a "
        "reference clip via `vidstudio_extract_video_frames`).\n"
        "3. Generate a styled portrait, turnaround sheet, and expression sheet with `vidstudio_generate_image` "
        "using `model_id='flux2-klein-4b'`, `character_ids=[character_id]`, and `character_id=character_id`.\n"
        "4. Pick the strongest styled image as primary via `vidstudio_manage_character_ref(action='set_primary')`."
    )
