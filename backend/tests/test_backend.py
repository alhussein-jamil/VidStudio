"""Automated tests for VidStudio backend persistence, queue, audio, export, and API."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.db import Database
from backend.app.main import app
from backend.services.audio import analyze_audio, synthesize_demo_beat
from backend.services.exporter import ClipSpec, ExportSettings, export_timeline
from backend.services.queue import JobQueue


def test_db_persistence_and_crash_recovery(tmp_path: Path):
    db_file = tmp_path / "test.db"
    db = Database(db_file)
    try:
        # Default project + scene created
        projs = db.fetch_all("SELECT * FROM projects")
        assert len(projs) == 1
        assert projs[0]["id"] == "proj_default"

        # Simulate crashed running job
        db.execute(
            "INSERT INTO jobs (id, job_type, status, payload_json, created_at) VALUES (?, 'image', 'running', '{}', ?)",
            ("job_crash", time.time()),
        )
        recovered = db.recover_interrupted_jobs()
        assert recovered == 1
        row = db.fetch_one("SELECT * FROM jobs WHERE id='job_crash'")
        assert row is not None and row["status"] == "interrupted"
    finally:
        db.close()


def test_queue_priority_cancel_and_retry(tmp_path: Path):
    db = Database(tmp_path / "q.db")
    q = JobQueue(db)
    try:
        # Don't start worker thread so we can inspect priority order deterministically
        low = q.enqueue("image", {"model_id": "flux2-klein-4b", "prompt": "low"}, priority=1)
        high = q.enqueue("image", {"model_id": "flux2-klein-4b", "prompt": "high"}, priority=10)
        nxt = q._next_job()
        assert nxt is not None and nxt["id"] == high["id"]

        assert q.cancel(low["id"]) is True
        c_row = db.fetch_one("SELECT * FROM jobs WHERE id=?", (low["id"],))
        assert c_row["status"] == "cancelled"

        retried = q.retry(low["id"])
        assert retried["status"] == "queued"
        assert retried["retry_count"] == 1
    finally:
        db.close()


def test_audio_beat_detection(tmp_path: Path):
    wav = tmp_path / "beat.wav"
    synthesize_demo_beat(wav, duration_s=6.0, bpm=120.0)
    assert wav.exists() and wav.stat().st_size > 1000
    info = analyze_audio(wav)
    assert 5.8 <= info["duration_s"] <= 6.2
    assert 100.0 <= info["bpm"] <= 140.0
    assert len(info["beats"]) >= 6
    assert len(info["waveform"]) >= 32


def test_ffmpeg_export_assembly(tmp_path: Path):
    img1 = tmp_path / "f1.png"
    img2 = tmp_path / "f2.png"
    Image.fromarray(np.full((240, 320, 3), [30, 80, 180], dtype=np.uint8)).save(img1)
    Image.fromarray(np.full((240, 320, 3), [200, 90, 40], dtype=np.uint8)).save(img2)
    wav = tmp_path / "music.wav"
    synthesize_demo_beat(wav, duration_s=3.0, bpm=120.0)

    out_mp4 = tmp_path / "final.mp4"
    res = export_timeline(
        clips=[
            ClipSpec(path=img1, duration_s=1.2, is_image=True),
            ClipSpec(path=img2, duration_s=1.2, is_image=True),
        ],
        output_path=out_mp4,
        settings=ExportSettings(
            width=320,
            height=240,
            fps=24,
            upscale=2,
            transition="crossfade",
            crossfade_s=0.3,
            audio_path=wav,
        ),
    )
    assert out_mp4.exists() and res["size_bytes"] > 5000
    assert res["width"] == 640 and res["height"] == 480
    assert res["has_audio"] is True
    assert res["duration_s"] > 1.5


def test_api_smoke_endpoints():
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"

        hw = client.get("/api/system/hardware")
        assert hw.status_code == 200
        assert "gpu_name" in hw.json()["hardware"]

        models = client.get("/api/models")
        assert models.status_code == 200
        ids = {m["id"] for m in models.json()["models"]}
        assert {"flux2-klein-4b", "z-image-turbo", "ltx-video-2b", "wan22-ti2v-5b"}.issubset(ids)

        rec = client.get("/api/models/recommend?task=character_consistency")
        assert rec.status_code == 200
        assert rec.json()["model_id"] == "flux2-klein-4b"

        sb = client.get("/api/projects/proj_default/storyboard")
        assert sb.status_code == 200
        assert len(sb.json()["scenes"]) >= 1
        assert "style_presets" in models.json()
        assert "anime_film" in models.json()["style_presets"]

        # Exercise new music-video production APIs inside the same app lifespan
        _exercise_music_video_production_apis(client, Path(tempfile.mkdtemp()))


def _exercise_music_video_production_apis(client: TestClient, tmp_path: Path):
    import io
    import shutil

    try:
        # 1. Create & patch project with anime style preset
        proj = client.post(
            "/api/projects",
            json={"name": "Test Anime MV", "aspect_ratio": "16:9", "target_fps": 24},
        ).json()
        pid = proj["id"]
        try:
            patched = client.patch(
                f"/api/projects/{pid}",
                json={
                    "style_preset": "anime_film",
                    "style_prompt": "high-budget theatrical anime film still",
                    "target_fps": 24,
                },
            )
            assert patched.status_code == 200
            assert patched.json()["style_preset"] == "anime_film"

            # 2. Character multi-photo upload, primary switch, and ref deletion
            ch = client.post(
                "/api/characters",
                json={"project_id": pid, "name": "TeacherTest", "appearance_prompt": "warm smile"},
            ).json()
            cid = ch["id"]

            buf1 = io.BytesIO()
            Image.fromarray(np.full((64, 64, 3), [120, 140, 200], dtype=np.uint8)).save(buf1, format="PNG")
            buf2 = io.BytesIO()
            Image.fromarray(np.full((64, 64, 3), [200, 120, 90], dtype=np.uint8)).save(buf2, format="PNG")

            up = client.post(
                f"/api/characters/{cid}/upload-photos",
                files=[
                    ("files", ("p1.png", buf1.getvalue(), "image/png")),
                    ("files", ("p2.png", buf2.getvalue(), "image/png")),
                ],
            )
            assert up.status_code == 200
            refs = up.json()["uploaded"]
            assert len(refs) == 2

            sw = client.post(f"/api/characters/{cid}/primary/{refs[1]['asset_id']}")
            assert sw.status_code == 200
            assert sw.json()["primary_asset_id"] == refs[1]["asset_id"]
            dr = client.delete(f"/api/characters/{cid}/refs/{refs[0]['ref_id']}")
            assert dr.status_code == 200

            # 3. Lyrics CRUD + to-scene chunking
            ly = client.post(
                "/api/lyrics",
                json={
                    "project_id": pid,
                    "title": "Chorus 1",
                    "lyrics_text": "Line one\nLine two\nLine three",
                    "start_s": 0.0,
                    "end_s": 7.0,
                },
            )
            assert ly.status_code == 200
            lid = ly.json()["id"]
            ls = client.get(f"/api/projects/{pid}/lyrics")
            assert ls.status_code == 200 and len(ls.json()["sections"]) == 1

            sc_res = client.post(f"/api/lyrics/{lid}/to-scene", json={"shot_duration_s": 3.5})
            assert sc_res.status_code == 200
            shots = sc_res.json()["shots"]
            assert len(shots) == 2

            # 4. Shot reorder + patch mid_frame/lyric_line
            ro = client.post(
                f"/api/projects/{pid}/shots/reorder",
                json={"shot_ids": [shots[1]["id"], shots[0]["id"]]},
            )
            assert ro.status_code == 200
            upd = client.patch(
                f"/api/shots/{shots[0]['id']}",
                json={"keyframe_asset_id": refs[1]["asset_id"], "duration_s": 2.5},
            )
            assert upd.status_code == 200

            # 5. Storyboard -> Timeline + clip PATCH
            tl = client.post(f"/api/projects/{pid}/storyboard-to-timeline")
            assert tl.status_code == 200
            clips = tl.json()["clips"]
            assert len(clips) == 1
            c_patch = client.patch(
                f"/api/timeline/clips/{clips[0]['id']}",
                json={"start_s": 1.0, "duration_s": 3.0, "trim_start_s": 0.25},
            )
            assert c_patch.status_code == 200
            assert c_patch.json()["start_s"] == 1.0
            assert c_patch.json()["duration_s"] == 3.0

            # 6. Video upload -> extract-frames
            vid_file = tmp_path / "mini.mp4"
            img_tmp = tmp_path / "f.png"
            Image.fromarray(np.full((128, 128, 3), [50, 150, 220], dtype=np.uint8)).save(img_tmp)
            export_timeline(
                clips=[ClipSpec(path=img_tmp, duration_s=1.0, is_image=True)],
                output_path=vid_file,
                settings=ExportSettings(width=128, height=128, fps=12),
            )
            va = client.post(
                "/api/assets/upload",
                data={"project_id": pid},
                files={"file": ("mini.mp4", vid_file.read_bytes(), "video/mp4")},
            ).json()
            ef = client.post(f"/api/assets/{va['id']}/extract-frames", json={"count": 3, "character_id": cid})
            assert ef.status_code == 200
            assert len(ef.json()["assets"]) == 3

            for a in ef.json()["assets"]:
                client.delete(f"/api/assets/{a['id']}")
            client.delete(f"/api/assets/{va['id']}")
            for r in refs:
                client.delete(f"/api/assets/{r['asset_id']}")

            # 7. LoRAs list
            lr = client.get("/api/loras")
            assert lr.status_code == 200 and isinstance(lr.json()["loras"], list)
        finally:
            client.delete(f"/api/projects/{pid}")
    finally:
        shutil.rmtree(tmp_path, ignore_errors=True)

