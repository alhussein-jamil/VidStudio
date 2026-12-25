"""Persistent priority job queue with crash recovery, step-level cancellation, and telemetry."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from backend.app.config import ASSETS_DIR, EXPORTS_DIR, ROOT_DIR
from backend.app.db import Database, new_id
from backend.engines.adapters import (
    GenerationCancelled,
    ImageRequest,
    VideoRequest,
    generate_image,
    generate_video,
)
from backend.services.events import EVENT_BUS
from backend.services.exporter import ClipSpec, ExportSettings, export_timeline
from backend.services.media import stitch_videos

logger = logging.getLogger("vidstudio.queue")


class JobQueue:
    def __init__(self, db: Database) -> None:
        self.db = db
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._active_job_id: str | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        recovered = self.db.recover_interrupted_jobs()
        if recovered:
            logger.info("Recovered %d interrupted job(s) from previous session", recovered)
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="vidstudio-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._active_job_id:
            self.cancel(self._active_job_id)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def enqueue(
        self,
        job_type: str,
        payload: dict[str, Any],
        model_id: str = "",
        project_id: str | None = None,
        priority: int = 5,
    ) -> dict[str, Any]:
        jid = new_id("job")
        now = time.time()
        self.db.execute(
            "INSERT INTO jobs (id, project_id, job_type, model_id, priority, status, stage, payload_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, 'queued', 'queued', ?, ?)",
            (jid, project_id, job_type, model_id, int(priority), json.dumps(payload), now),
        )
        job = self.db.fetch_one("SELECT * FROM jobs WHERE id=?", (jid,))
        EVENT_BUS.publish_threadsafe("job_updated", job or {"id": jid, "status": "queued"})
        self._wake.set()
        return job or {"id": jid}

    def cancel(self, job_id: str) -> bool:
        job = self.db.fetch_one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not job:
            return False
        if job["status"] == "queued":
            self.db.execute(
                "UPDATE jobs SET status='cancelled', stage='cancelled', finished_at=? WHERE id=?",
                (time.time(), job_id),
            )
            updated = self.db.fetch_one("SELECT * FROM jobs WHERE id=?", (job_id,))
            EVENT_BUS.publish_threadsafe("job_updated", updated or {"id": job_id, "status": "cancelled"})
            return True
        if job["status"] == "running":
            with self._lock:
                ev = self._cancel_events.get(job_id)
                if ev:
                    ev.set()
            self.db.execute("UPDATE jobs SET stage='cancelling' WHERE id=?", (job_id,))
            EVENT_BUS.publish_threadsafe("job_updated", {"id": job_id, "status": "running", "stage": "cancelling"})
            return True
        return False

    def retry(self, job_id: str) -> dict[str, Any] | None:
        job = self.db.fetch_one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not job:
            return None
        if job["status"] not in ("failed", "cancelled", "interrupted"):
            return job
        self.db.execute(
            "UPDATE jobs SET status='queued', stage='queued', progress=0.0, current_step=0, "
            "error='', retry_count=retry_count+1, started_at=NULL, finished_at=NULL WHERE id=?",
            (job_id,),
        )
        updated = self.db.fetch_one("SELECT * FROM jobs WHERE id=?", (job_id,))
        EVENT_BUS.publish_threadsafe("job_updated", updated or {"id": job_id, "status": "queued"})
        self._wake.set()
        return updated

    def set_priority(self, job_id: str, priority: int) -> dict[str, Any] | None:
        self.db.execute("UPDATE jobs SET priority=? WHERE id=?", (int(priority), job_id))
        updated = self.db.fetch_one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if updated:
            EVENT_BUS.publish_threadsafe("job_updated", updated)
        return updated

    def _next_job(self) -> dict[str, Any] | None:
        return self.db.fetch_one(
            "SELECT * FROM jobs WHERE status='queued' ORDER BY priority DESC, created_at ASC LIMIT 1"
        )

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            job = self._next_job()
            if job is None:
                self._wake.wait(timeout=1.0)
                self._wake.clear()
                continue
            self._run_job(job)

    def _update_progress(self, job_id: str, step: int, total: int, stage: str) -> None:
        pct = round(step / max(total, 1), 3) if total > 0 else 0.0
        self.db.execute(
            "UPDATE jobs SET progress=?, current_step=?, total_steps=?, stage=? WHERE id=?",
            (pct, step, total, stage, job_id),
        )
        EVENT_BUS.publish_threadsafe(
            "job_progress",
            {"id": job_id, "progress": pct, "current_step": step, "total_steps": total, "stage": stage},
        )

    def _resolve_asset_path(self, asset_id: str | None) -> Path | None:
        if not asset_id:
            return None
        row = self.db.fetch_one("SELECT rel_path FROM assets WHERE id=?", (asset_id,))
        if not row:
            return None
        p = ROOT_DIR / row["rel_path"]
        return p if p.exists() else None

    def _record_asset(
        self,
        *,
        project_id: str | None,
        kind: str,
        file_path: Path,
        mime_type: str,
        width: int,
        height: int,
        duration_s: float = 0.0,
        fps: float = 0.0,
        num_frames: int = 1,
        model_id: str = "",
        prompt: str = "",
        negative_prompt: str = "",
        seed: int | None = None,
        preset: str = "",
        tags: list[str] | None = None,
        params: dict[str, Any] | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        aid = new_id("ast")
        rel_path = str(file_path.relative_to(ROOT_DIR))
        size_bytes = file_path.stat().st_size if file_path.exists() else 0
        now = time.time()
        self.db.execute(
            "INSERT INTO assets (id, project_id, kind, filename, rel_path, mime_type, width, height, "
            "duration_s, fps, num_frames, size_bytes, model_id, prompt, negative_prompt, seed, preset, "
            "tags_json, params_json, metrics_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                aid,
                project_id,
                kind,
                file_path.name,
                rel_path,
                mime_type,
                width,
                height,
                duration_s,
                fps,
                num_frames,
                size_bytes,
                model_id,
                prompt,
                negative_prompt,
                seed,
                preset,
                json.dumps(tags or []),
                json.dumps(params or {}),
                json.dumps(metrics or {}),
                now,
            ),
        )
        return self.db.fetch_one("SELECT * FROM assets WHERE id=?", (aid,)) or {"id": aid}

    def _run_job(self, job: dict[str, Any]) -> None:
        jid = job["id"]
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_events[jid] = cancel_ev
            self._active_job_id = jid

        now = time.time()
        self.db.execute(
            "UPDATE jobs SET status='running', stage='starting', started_at=? WHERE id=?",
            (now, jid),
        )
        running_job = self.db.fetch_one("SELECT * FROM jobs WHERE id=?", (jid,))
        EVENT_BUS.publish_threadsafe("job_updated", running_job or {"id": jid, "status": "running"})

        payload = job.get("payload") or {}
        try:
            jtype = job["job_type"]
            if jtype == "image":
                result = self._exec_image(job, payload, cancel_ev)
            elif jtype == "video":
                result = self._exec_video(job, payload, cancel_ev)
            elif jtype == "video_chain":
                result = self._exec_video_chain(job, payload, cancel_ev)
            elif jtype == "export":
                result = self._exec_export(job, payload)
            else:
                raise ValueError(f"Unsupported job_type: {jtype}")

            self.db.execute(
                "UPDATE jobs SET status='completed', progress=1.0, stage='completed', result_json=?, finished_at=? WHERE id=?",
                (json.dumps(result), time.time(), jid),
            )
            done = self.db.fetch_one("SELECT * FROM jobs WHERE id=?", (jid,))
            EVENT_BUS.publish_threadsafe("job_completed", done or {"id": jid, "status": "completed"})
        except GenerationCancelled:
            self.db.execute(
                "UPDATE jobs SET status='cancelled', stage='cancelled', error='Cancelled by user', finished_at=? WHERE id=?",
                (time.time(), jid),
            )
            c = self.db.fetch_one("SELECT * FROM jobs WHERE id=?", (jid,))
            EVENT_BUS.publish_threadsafe("job_updated", c or {"id": jid, "status": "cancelled"})
        except Exception as exc:
            logger.exception("Job %s failed: %s", jid, exc)
            self.db.execute(
                "UPDATE jobs SET status='failed', stage='failed', error=?, finished_at=? WHERE id=?",
                (str(exc)[:1000], time.time(), jid),
            )
            if payload.get("shot_id"):
                self.db.execute("UPDATE shots SET status='failed', updated_at=? WHERE id=?", (time.time(), payload["shot_id"]))
            f = self.db.fetch_one("SELECT * FROM jobs WHERE id=?", (jid,))
            EVENT_BUS.publish_threadsafe("job_failed", f or {"id": jid, "status": "failed", "error": str(exc)})
        finally:
            with self._lock:
                self._cancel_events.pop(jid, None)
                self._active_job_id = None

    def _exec_image(self, job: dict[str, Any], payload: dict[str, Any], cancel_ev: threading.Event) -> dict[str, Any]:
        jid = job["id"]
        ref_paths: list[Path] = []
        for aid in payload.get("reference_asset_ids") or []:
            p = self._resolve_asset_path(aid)
            if p:
                ref_paths.append(p)
        # Attach character primary refs PLUS all character_refs rows (deduped, capped at 4)
        for cid in payload.get("character_ids") or []:
            ch = self.db.fetch_one("SELECT primary_asset_id FROM characters WHERE id=?", (cid,))
            if ch and ch.get("primary_asset_id"):
                p = self._resolve_asset_path(ch["primary_asset_id"])
                if p and p not in ref_paths:
                    ref_paths.append(p)
            refs = self.db.fetch_all(
                "SELECT asset_id FROM character_refs WHERE character_id=? ORDER BY created_at DESC",
                (cid,),
            )
            for ref in refs:
                p = self._resolve_asset_path(ref.get("asset_id"))
                if p and p not in ref_paths:
                    ref_paths.append(p)
        ref_paths = ref_paths[:4]

        out_path = ASSETS_DIR / f"img_{jid}.png"
        req = ImageRequest(
            model_id=payload["model_id"],
            prompt=payload["prompt"],
            negative_prompt=payload.get("negative_prompt", ""),
            width=int(payload.get("width", 1024)),
            height=int(payload.get("height", 576)),
            steps=int(payload.get("steps", 4)),
            guidance_scale=float(payload.get("guidance_scale", 1.0)),
            seed=int(payload.get("seed", -1)),
            preset=payload.get("preset", "balanced"),
            reference_images=ref_paths,
            strength=float(payload.get("strength", 0.75)),
            offload_profile=payload.get("offload_profile", "HighRAM_LowVRAM"),
            quantize=payload.get("quantize"),
            lora_path=payload.get("lora_path", ""),
            lora_scale=float(payload.get("lora_scale", 0.8)),
        )
        res = generate_image(
            req,
            out_path,
            cancel_event=cancel_ev,
            progress_cb=lambda s, t, st: self._update_progress(jid, s, t, st),
        )
        asset = self._record_asset(
            project_id=job.get("project_id"),
            kind="image",
            file_path=out_path,
            mime_type="image/png",
            width=res.width,
            height=res.height,
            model_id=res.model_id,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            seed=res.seed,
            preset=req.preset,
            tags=payload.get("tags") or [],
            params={
                "width": res.width,
                "height": res.height,
                "steps": req.steps,
                "guidance_scale": req.guidance_scale,
                "reference_asset_ids": payload.get("reference_asset_ids") or [],
                "offload_info": res.offload_info,
            },
            metrics={
                "load_time_s": res.load_time_s,
                "gen_time_s": res.gen_time_s,
                "sec_per_step": res.sec_per_step,
                "peak_vram_mib": res.peak_vram_mib,
                "peak_ram_mib": res.peak_ram_mib,
                "used_fallback": res.used_fallback,
            },
        )
        # Auto-attach to shot or character when requested
        if payload.get("shot_id"):
            target_map = {
                "keyframe": "keyframe_asset_id",
                "mid_frame": "mid_frame_asset_id",
                "last_frame": "last_frame_asset_id",
            }
            field = target_map.get(payload.get("target", "keyframe"), "keyframe_asset_id")
            self.db.execute(
                f"UPDATE shots SET {field}=?, status='keyframe_ready', updated_at=? WHERE id=?",
                (asset["id"], time.time(), payload["shot_id"]),
            )
        if payload.get("character_id"):
            self.db.execute(
                "INSERT INTO character_refs (id, character_id, asset_id, label, created_at) VALUES (?, ?, ?, ?, ?)",
                (new_id("cref"), payload["character_id"], asset["id"], payload.get("ref_label", "reference"), time.time()),
            )
            ch = self.db.fetch_one("SELECT primary_asset_id FROM characters WHERE id=?", (payload["character_id"],))
            if ch and not ch.get("primary_asset_id"):
                self.db.execute(
                    "UPDATE characters SET primary_asset_id=?, updated_at=? WHERE id=?",
                    (asset["id"], time.time(), payload["character_id"]),
                )
        return {"asset_id": asset["id"], "asset": asset}

    def _exec_video(self, job: dict[str, Any], payload: dict[str, Any], cancel_ev: threading.Event) -> dict[str, Any]:
        jid = job["id"]
        first_p = self._resolve_asset_path(payload.get("first_frame_asset_id"))
        last_p = self._resolve_asset_path(payload.get("last_frame_asset_id"))

        out_path = ASSETS_DIR / f"vid_{jid}.mp4"
        req = VideoRequest(
            model_id=payload["model_id"],
            prompt=payload["prompt"],
            negative_prompt=payload.get("negative_prompt", ""),
            width=int(payload.get("width", 704)),
            height=int(payload.get("height", 416)),
            num_frames=int(payload.get("num_frames", 49)),
            fps=int(payload.get("fps", 24)),
            steps=int(payload.get("steps", 25)),
            guidance_scale=float(payload.get("guidance_scale", 3.5)),
            seed=int(payload.get("seed", -1)),
            preset=payload.get("preset", "balanced"),
            first_frame=first_p,
            last_frame=last_p,
            offload_profile=payload.get("offload_profile", "HighRAM_LowVRAM"),
            quantize=payload.get("quantize"),
            lora_path=payload.get("lora_path", ""),
            lora_scale=float(payload.get("lora_scale", 0.8)),
        )
        res = generate_video(
            req,
            out_path,
            cancel_event=cancel_ev,
            progress_cb=lambda s, t, st: self._update_progress(jid, s, t, st),
        )
        asset = self._record_asset(
            project_id=job.get("project_id"),
            kind="video",
            file_path=out_path,
            mime_type="video/mp4",
            width=res.width,
            height=res.height,
            duration_s=res.duration_s,
            fps=res.fps,
            num_frames=res.num_frames,
            model_id=res.model_id,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            seed=res.seed,
            preset=req.preset,
            tags=payload.get("tags") or [],
            params={
                "width": res.width,
                "height": res.height,
                "num_frames": res.num_frames,
                "fps": res.fps,
                "steps": req.steps,
                "guidance_scale": req.guidance_scale,
                "first_frame_asset_id": payload.get("first_frame_asset_id"),
                "last_frame_asset_id": payload.get("last_frame_asset_id"),
                "offload_info": res.offload_info,
            },
            metrics={
                "load_time_s": res.load_time_s,
                "gen_time_s": res.gen_time_s,
                "sec_per_step": res.sec_per_step,
                "peak_vram_mib": res.peak_vram_mib,
                "peak_ram_mib": res.peak_ram_mib,
                "used_fallback": res.used_fallback,
            },
        )
        if payload.get("shot_id"):
            self.db.execute(
                "UPDATE shots SET video_asset_id=?, status='video_ready', duration_s=?, updated_at=? WHERE id=?",
                (asset["id"], res.duration_s, time.time(), payload["shot_id"]),
            )
        return {"asset_id": asset["id"], "asset": asset}

    def _exec_video_chain(self, job: dict[str, Any], payload: dict[str, Any], cancel_ev: threading.Event) -> dict[str, Any]:
        jid = job["id"]
        shot_id = payload.get("shot_id")
        if not shot_id:
            raise ValueError("shot_id is required for video_chain job")
        shot = self.db.fetch_one("SELECT * FROM shots WHERE id=?", (shot_id,))
        if not shot:
            raise ValueError(f"Shot not found: {shot_id}")

        key_id = shot.get("keyframe_asset_id")
        mid_id = shot.get("mid_frame_asset_id")
        last_id = shot.get("last_frame_asset_id")

        if mid_id and last_id:
            segments = [(key_id, mid_id), (mid_id, last_id)]
        elif last_id:
            segments = [(key_id, last_id)]
        else:
            segments = [(key_id, None)]

        fps = int(payload.get("fps") or 24)
        total_dur = max(1.0, float(shot.get("duration_s") or 2.0))
        seg_dur = total_dur / len(segments)
        raw_frames = int(round(seg_dur * fps))
        raw_frames = max(25, min(81, raw_frames))
        # Align to 8k+1 (which is also 4k+1) for broad LTX/Wan compatibility
        num_frames = 1 + 8 * round((raw_frames - 1) / 8)
        num_frames = max(25, min(81, num_frames))

        model_id = payload.get("model_id", "ltx-video-2b")
        prompt = shot.get("motion_prompt") or shot.get("prompt") or shot.get("title") or "cinematic motion"
        negative_prompt = shot.get("negative_prompt") or ""
        width = int(payload.get("width") or 704)
        height = int(payload.get("height") or 416)
        steps = int(payload.get("steps") or 25)
        guidance_scale = float(payload.get("guidance_scale", 3.5))
        base_seed = int(payload.get("seed", -1))
        preset = payload.get("preset", "fast")
        lora_path = payload.get("lora_path") or shot.get("lora_path") or ""
        lora_scale = float(payload.get("lora_scale", shot.get("lora_scale", 0.8)))

        seg_paths: list[Path] = []
        last_res = None
        tmp_paths: list[Path] = []
        out_path = ASSETS_DIR / f"vid_{jid}.mp4"
        try:
            for idx, (f_id, l_id) in enumerate(segments):
                seg_out = ASSETS_DIR / f"vid_{jid}_seg{idx}.mp4"
                tmp_paths.append(seg_out)
                seg_seed = base_seed if base_seed < 0 else base_seed + idx
                req = VideoRequest(
                    model_id=model_id,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    width=width,
                    height=height,
                    num_frames=num_frames,
                    fps=fps,
                    steps=steps,
                    guidance_scale=guidance_scale,
                    seed=seg_seed,
                    preset=preset,
                    first_frame=self._resolve_asset_path(f_id),
                    last_frame=self._resolve_asset_path(l_id),
                    offload_profile=payload.get("offload_profile", "HighRAM_LowVRAM"),
                    quantize=payload.get("quantize"),
                    lora_path=lora_path,
                    lora_scale=lora_scale,
                )

                def _cb(s: int, t: int, st: str, seg_idx: int = idx, n_seg: int = len(segments)) -> None:
                    overall_total = max(1, t * n_seg)
                    overall_step = seg_idx * t + s
                    self._update_progress(jid, overall_step, overall_total, f"seg{seg_idx + 1}_{st}")

                res = generate_video(req, seg_out, cancel_event=cancel_ev, progress_cb=_cb)
                seg_paths.append(seg_out)
                last_res = res

            if len(seg_paths) == 2:
                stitched = stitch_videos(seg_paths, out_path, fps=fps)
                final_w = int(stitched["width"])
                final_h = int(stitched["height"])
                final_dur = float(stitched["duration_s"])
                final_fps = int(stitched["fps"])
                final_frames = num_frames * 2
            else:
                seg_paths[0].replace(out_path)
                tmp_paths = [p for p in tmp_paths if p != seg_paths[0]]
                final_w = int(last_res.width) if last_res else width
                final_h = int(last_res.height) if last_res else height
                final_dur = float(last_res.duration_s) if last_res else total_dur
                final_fps = int(last_res.fps) if last_res else fps
                final_frames = int(last_res.num_frames) if last_res else num_frames

            asset = self._record_asset(
                project_id=job.get("project_id") or shot.get("project_id"),
                kind="video",
                file_path=out_path,
                mime_type="video/mp4",
                width=final_w,
                height=final_h,
                duration_s=final_dur,
                fps=final_fps,
                num_frames=final_frames,
                model_id=model_id,
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=last_res.seed if last_res else base_seed,
                preset=preset,
                tags=["video_chain"],
                params={
                    "shot_id": shot_id,
                    "segments": len(seg_paths),
                    "width": final_w,
                    "height": final_h,
                    "num_frames_per_segment": num_frames,
                    "fps": final_fps,
                    "steps": steps,
                    "lora_path": lora_path,
                    "lora_scale": lora_scale,
                },
                metrics={
                    "gen_time_s": last_res.gen_time_s if last_res else 0.0,
                    "peak_vram_mib": last_res.peak_vram_mib if last_res else 0.0,
                    "used_fallback": last_res.used_fallback if last_res else False,
                },
            )
            self.db.execute(
                "UPDATE shots SET video_asset_id=?, status='video_ready', duration_s=?, updated_at=? WHERE id=?",
                (asset["id"], final_dur, time.time(), shot_id),
            )
            return {"asset_id": asset["id"], "asset": asset, "segments": len(seg_paths)}
        finally:
            for p in tmp_paths:
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass

    def _exec_export(self, job: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        jid = job["id"]
        export_id = payload["export_id"]
        self.db.execute("UPDATE exports SET status='running' WHERE id=?", (export_id,))

        clips: list[ClipSpec] = []
        for item in payload.get("clips") or []:
            row = self.db.fetch_one("SELECT * FROM assets WHERE id=?", (item["asset_id"],))
            if not row:
                continue
            p = ROOT_DIR / row["rel_path"]
            clips.append(
                ClipSpec(
                    path=p,
                    duration_s=float(item.get("duration_s") or row.get("duration_s") or 2.0),
                    trim_start_s=float(item.get("trim_start_s") or 0.0),
                    is_image=(row["kind"] == "image"),
                )
            )
        if not clips:
            raise ValueError("No valid clips found to export")

        audio_path: Path | None = None
        if payload.get("audio_track_id"):
            arow = self.db.fetch_one("SELECT rel_path FROM audio_tracks WHERE id=?", (payload["audio_track_id"],))
            if arow:
                ap = ROOT_DIR / arow["rel_path"]
                if ap.exists():
                    audio_path = ap

        out_path = EXPORTS_DIR / f"export_{export_id}.mp4"
        s = payload.get("settings") or {}
        settings = ExportSettings(
            width=int(s.get("width", 1280)),
            height=int(s.get("height", 720)),
            fps=int(s.get("fps", 24)),
            upscale=int(s.get("upscale", 1)),
            upscaler=s.get("upscaler", "lanczos"),
            interpolate_fps=int(s.get("interpolate_fps", 0)),
            transition=s.get("transition", "cut"),
            crossfade_s=float(s.get("crossfade_s", 0.35)),
            codec=s.get("codec", "libx264"),
            crf=int(s.get("crf", 20)),
            audio_path=audio_path,
            audio_fade_out_s=float(s.get("audio_fade_out_s", 1.0)),
        )
        res = export_timeline(
            clips,
            out_path,
            settings,
            on_progress=lambda pct, st: self._update_progress(jid, int(pct * 100), 100, st),
        )
        rel = str(out_path.relative_to(ROOT_DIR))
        self.db.execute(
            "UPDATE exports SET status='completed', rel_path=?, size_bytes=?, duration_s=?, finished_at=? WHERE id=?",
            (rel, res["size_bytes"], res["duration_s"], time.time(), export_id),
        )
        asset = self._record_asset(
            project_id=job.get("project_id"),
            kind="export",
            file_path=out_path,
            mime_type="video/mp4",
            width=res["width"],
            height=res["height"],
            duration_s=res["duration_s"],
            fps=res["fps"],
            model_id="ffmpeg-export",
            prompt=f"Export ({len(clips)} clips, {settings.transition}, {settings.upscale}x)",
            tags=["export"],
            params=s,
            metrics={"size_bytes": res["size_bytes"]},
        )
        return {"export_id": export_id, "asset_id": asset["id"], "rel_path": rel, **res}
