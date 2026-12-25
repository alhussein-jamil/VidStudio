#!/usr/bin/env python3
"""End-to-end VidStudio production test:
1. Create a character ('Mira') and generate a reference portrait
2. Create 2 storyboard shots referencing Mira and generate keyframes
3. Animate both shots into video clips (LTX-Video 2B I2V)
4. Synthesize an 8s 120 BPM demo beat, analyze beats/transitions
5. Assemble shots on the timeline and export a beat-synced MP4 to samples/demo_music_video.mp4
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend.app.config import SAMPLES_DIR  # noqa: E402
from backend.app.main import app  # noqa: E402


def wait_for_job(client: TestClient, job_id: str, timeout_s: float = 900.0) -> dict:
    t0 = time.time()
    last_stage = None
    while time.time() - t0 < timeout_s:
        j = client.get(f"/api/jobs/{job_id}").json()
        key = (j["status"], j["stage"], j["current_step"], j["total_steps"])
        if key != last_stage:
            print(f"  [{job_id}] {j['status']} | {j['stage']} | {j['current_step']}/{j['total_steps']} ({j['progress']*100:.0f}%)", flush=True)
            last_stage = key
        if j["status"] == "completed":
            return j
        if j["status"] in ("failed", "cancelled", "interrupted"):
            raise RuntimeError(f"Job {job_id} ended with status={j['status']} error={j.get('error')}")
        time.sleep(2.0)
    raise TimeoutError(f"Job {job_id} timed out after {timeout_s}s")


def main() -> None:
    with TestClient(app) as client:
        # 1. Create dedicated E2E project
        proj = client.post(
            "/api/projects",
            json={
                "name": "Neon Violinist — Demo Film",
                "description": "End-to-end local AI music video demo generated on RTX 3070 Ti (8GB VRAM)",
                "aspect_ratio": "16:9",
                "target_fps": 24,
                "style_prompt": "cinematic 35mm anamorphic, cyan and amber neon, rain-slicked dusk",
            },
        ).json()
        pid = proj["id"]
        sb = client.get(f"/api/projects/{pid}/storyboard").json()
        scene_id = sb["scenes"][0]["id"]
        print(f"Project: {pid}, Scene: {scene_id}")

        # 2. Create character 'Mira' and generate primary portrait
        ch = client.post(
            "/api/characters",
            json={
                "project_id": pid,
                "name": "Mira",
                "appearance_prompt": "young East Asian woman violinist with short dark bob hair, determined eyes",
                "outfit_prompt": "wet black futuristic trench coat with glowing amber seam, holding sleek carbon fiber violin",
                "style_prompt": "cinematic 35mm film still, dramatic cyan and amber rim light",
            },
        ).json()
        print(f"Character: {ch['id']} ({ch['name']})")

        j_char = client.post(
            "/api/generate/image",
            json={
                "project_id": pid,
                "character_id": ch["id"],
                "ref_label": "portrait",
                "model_id": "flux2-klein-4b",
                "preset": "fast",
                "prompt": "Close-up cinematic portrait of Mira, young East Asian woman violinist with short dark bob hair in wet black trench coat with amber glowing seam, holding carbon fiber violin, rainy Neo-Tokyo dusk rooftop, cyan and amber neon bokeh",
                "seed": 101,
            },
        ).json()
        char_done = wait_for_job(client, j_char["id"])
        char_asset_id = char_done["result"]["asset_id"]
        print(f"Character ref asset: {char_asset_id}")

        # 3. Create 2 storyboard shots referencing Mira
        shot1 = client.post(
            "/api/shots",
            json={
                "project_id": pid,
                "scene_id": scene_id,
                "title": "Shot 1 — Rooftop Establishing",
                "prompt": "Wide cinematic shot of Mira standing on a rain-slicked Neo-Tokyo rooftop overlooking glowing skyscrapers at dusk, holding violin, dramatic cyan and amber neon reflections in puddles",
                "motion_prompt": "slow dolly-in, falling raindrops, wind gently moving coat and hair",
                "camera_control": "slow dolly-in",
                "character_ids": [ch["id"]],
                "order_index": 0,
            },
        ).json()
        shot2 = client.post(
            "/api/shots",
            json={
                "project_id": pid,
                "scene_id": scene_id,
                "title": "Shot 2 — Performance Close-Up",
                "prompt": "Medium close-up of Mira passionately playing her carbon fiber violin in the rain, neon cyan backlight catching water droplets flying from the bow, intense expression",
                "motion_prompt": "subtle handheld camera drift, violin bow sweeping across strings, rain mist glowing in neon light",
                "camera_control": "subtle handheld push",
                "character_ids": [ch["id"]],
                "order_index": 1,
            },
        ).json()

        # Generate keyframes
        j_kf1 = client.post(
            "/api/generate/image",
            json={
                "project_id": pid,
                "shot_id": shot1["id"],
                "target": "keyframe",
                "model_id": "flux2-klein-4b",
                "preset": "balanced",
                "prompt": shot1["prompt"],
                "character_ids": [ch["id"]],
                "seed": 202,
            },
        ).json()
        kf1_asset = wait_for_job(client, j_kf1["id"])["result"]["asset_id"]

        j_kf2 = client.post(
            "/api/generate/image",
            json={
                "project_id": pid,
                "shot_id": shot2["id"],
                "target": "keyframe",
                "model_id": "flux2-klein-4b",
                "preset": "balanced",
                "prompt": shot2["prompt"],
                "character_ids": [ch["id"]],
                "seed": 303,
            },
        ).json()
        kf2_asset = wait_for_job(client, j_kf2["id"])["result"]["asset_id"]

        # 4. Animate both shots with LTX-Video 2B I2V
        j_v1 = client.post(
            "/api/generate/video",
            json={
                "project_id": pid,
                "shot_id": shot1["id"],
                "model_id": "ltx-video-2b",
                "preset": "fast",
                "prompt": f"{shot1['prompt']}, {shot1['motion_prompt']}",
                "first_frame_asset_id": kf1_asset,
                "width": 512,
                "height": 320,
                "num_frames": 41,
                "fps": 24,
                "steps": 20,
                "seed": 202,
            },
        ).json()
        v1_res = wait_for_job(client, j_v1["id"])["result"]
        v1_asset = v1_res["asset_id"]

        j_v2 = client.post(
            "/api/generate/video",
            json={
                "project_id": pid,
                "shot_id": shot2["id"],
                "model_id": "ltx-video-2b",
                "preset": "fast",
                "prompt": f"{shot2['prompt']}, {shot2['motion_prompt']}",
                "first_frame_asset_id": kf2_asset,
                "width": 512,
                "height": 320,
                "num_frames": 41,
                "fps": 24,
                "steps": 20,
                "seed": 303,
            },
        ).json()
        v2_res = wait_for_job(client, j_v2["id"])["result"]
        v2_asset = v2_res["asset_id"]

        # 5. Synthesize demo beat & place shots on beat-aligned timeline
        track = client.post(f"/api/audio/demo-beat?project_id={pid}&bpm=120&duration_s=6").json()
        print(f"Audio track: {track['id']} bpm={track['bpm']} beats={len(track['beats'])} transitions={len(track['transitions'])}")

        client.post(
            "/api/timeline/clips",
            json={"project_id": pid, "shot_id": shot1["id"], "asset_id": v1_asset, "start_s": 0.0, "duration_s": 2.0, "label": shot1["title"]},
        )
        client.post(
            "/api/timeline/clips",
            json={"project_id": pid, "shot_id": shot2["id"], "asset_id": v2_asset, "start_s": 2.0, "duration_s": 2.0, "label": shot2["title"]},
        )

        # 6. Export final beat-synced MP4 (crossfade + 2x upscale)
        exp = client.post(
            "/api/export",
            json={
                "project_id": pid,
                "audio_track_id": track["id"],
                "clips": [
                    {"asset_id": v1_asset, "duration_s": 2.0},
                    {"asset_id": v2_asset, "duration_s": 2.0},
                ],
                "width": 512,
                "height": 320,
                "fps": 24,
                "upscale": 2,
                "transition": "crossfade",
                "crossfade_s": 0.35,
            },
        ).json()
        exp_done = wait_for_job(client, exp["job"]["id"])
        src = ROOT / exp_done["result"]["rel_path"]
        dst = SAMPLES_DIR / "demo_music_video.mp4"
        shutil.copy2(src, dst)
        print(f"\n[E2E COMPLETE] Exported {dst} ({dst.stat().st_size / 1024:.1f} KB, duration={exp_done['result']['duration_s']}s)")


if __name__ == "__main__":
    main()
