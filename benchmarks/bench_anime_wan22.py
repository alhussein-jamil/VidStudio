#!/usr/bin/env python3
"""Real anime-style music video benchmark on RTX 3070 Ti (8 GB VRAM):
1. Generate Anime Start Keyframe (FLUX.2 [klein] 4B)
2. Generate Anime End Keyframe using Start as reference (character lock!)
3. Animate with Wan 2.2 TI2V-5B (I2V + First/Last Frame test)
4. Upscale 2x with tiled FP16 Real-ESRGAN Anime (spandrel)
5. Save exact metrics into benchmarks/results.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.config import BENCHMARK_RESULTS_PATH, SAMPLES_DIR  # noqa: E402
from backend.engines.adapters import ImageRequest, VideoRequest, generate_image, generate_video  # noqa: E402
from backend.engines.memory import PIPELINE_CACHE, flush_cuda  # noqa: E402
from backend.engines.registry import STYLE_PRESETS  # noqa: E402
from backend.services.exporter import ClipSpec, ExportSettings, export_timeline  # noqa: E402
from benchmarks.run_benchmarks import GPUSampler, _check_video_validity  # noqa: E402

ANIME_STYLE = STYLE_PRESETS["anime_film"]["prompt"]
START_PROMPT = (
    f"A young female piano teacher with warm dark brown hair playing an upright piano inside a sunlit "
    f"golden-hour music classroom, dust motes floating in sunbeams, sheet music on the stand, {ANIME_STYLE}"
)
END_PROMPT = (
    f"Keep the exact same anime woman character, face, hair, and outfit. Wide shot as golden cherry blossom "
    f"petals swirl in through the open classroom window around her smiling at the piano keys, {ANIME_STYLE}"
)
VIDEO_PROMPT = (
    f"Gentle slow cinematic camera drift around the anime woman playing the piano in golden sunlight, "
    f"her hands moving gracefully across the keys, warm breeze swaying her hair and curtains, "
    f"glowing dust motes and drifting cherry blossom petals, smooth high-budget anime film animation, {ANIME_STYLE}"
)


def main() -> None:
    start_png = SAMPLES_DIR / "anime_start_flux2.png"
    end_png = SAMPLES_DIR / "anime_end_flux2.png"
    wan_mp4 = SAMPLES_DIR / "bench_wan22_5b_anime.mp4"
    upscaled_mp4 = SAMPLES_DIR / "bench_wan22_5b_anime_realesrgan_2x.mp4"

    print("=== 1. ANIME START KEYFRAME (FLUX.2 [klein] 4B) ===", flush=True)
    r1 = generate_image(
        ImageRequest(
            model_id="flux2-klein-4b",
            prompt=START_PROMPT,
            width=1024,
            height=576,
            steps=4,
            guidance_scale=1.0,
            seed=777,
            preset="balanced",
        ),
        start_png,
    )
    print(f"  [OK] start={r1.gen_time_s}s vram={r1.peak_vram_mib}MiB ram={r1.peak_ram_mib}MiB", flush=True)

    print("=== 2. ANIME END KEYFRAME (FLUX.2 [klein] 4B Multi-Ref Lock) ===", flush=True)
    r2 = generate_image(
        ImageRequest(
            model_id="flux2-klein-4b",
            prompt=END_PROMPT,
            width=1024,
            height=576,
            steps=4,
            guidance_scale=1.0,
            seed=778,
            preset="balanced",
            reference_images=[start_png],
        ),
        end_png,
    )
    print(f"  [OK] end={r2.gen_time_s}s vram={r2.peak_vram_mib}MiB ram={r2.peak_ram_mib}MiB", flush=True)

    PIPELINE_CACHE.clear()
    flush_cuda()

    print("=== 3. WAN 2.2 TI2V-5B ANIME FLF2V/I2V ===", flush=True)
    with GPUSampler(interval_s=0.25) as gpu_mon:
        rv = generate_video(
            VideoRequest(
                model_id="wan22-ti2v-5b",
                prompt=VIDEO_PROMPT,
                width=640,
                height=384,
                num_frames=25,
                fps=16,
                steps=16,
                guidance_scale=5.0,
                seed=777,
                preset="fast",
                first_frame=start_png,
                last_frame=end_png,
            ),
            wan_mp4,
            progress_cb=lambda s, t, st: print(f"  [{st}] {s}/{t}", flush=True),
        )
    gpu_tel = gpu_mon.summary()
    qc = _check_video_validity(wan_mp4)
    print(
        f"  [OK] wan22 gen={rv.gen_time_s}s load={rv.load_time_s}s "
        f"vram={rv.peak_vram_mib}MiB ram={rv.peak_ram_mib}MiB "
        f"gpu_avg={gpu_tel.get('gpu_util_avg_percent')}% gpu_max={gpu_tel.get('gpu_util_max_percent')}% "
        f"pwr_max={gpu_tel.get('gpu_power_max_w')}W qc={qc}",
        flush=True,
    )

    PIPELINE_CACHE.clear()
    flush_cuda()

    print("=== 4. REAL-ESRGAN ANIME 2X UPSCALE (1280x768) ===", flush=True)
    t_up = time.perf_counter()
    exp_res = export_timeline(
        clips=[ClipSpec(path=wan_mp4, duration_s=rv.duration_s, is_image=False)],
        output_path=upscaled_mp4,
        settings=ExportSettings(
            width=640,
            height=384,
            fps=16,
            upscale=2,
            upscaler="realesrgan-anime",
            codec="libx264",
            crf=18,
        ),
    )
    up_s = round(time.perf_counter() - t_up, 2)
    print(f"  [OK] realesrgan-anime 2x: {up_s}s -> {exp_res['width']}x{exp_res['height']} ({exp_res['size_bytes']/1024:.1f} KB)", flush=True)

    # Record into benchmarks/results.json
    if BENCHMARK_RESULTS_PATH.exists():
        data = json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
    else:
        data = {"runs": []}
    runs = [r for r in data.get("runs", []) if r["id"] != "wan22-ti2v-5b-anime-flf2v"]
    runs.append(
        {
            "id": "wan22-ti2v-5b-anime-flf2v",
            "model_id": "wan22-ti2v-5b",
            "task": "i2v_flf2v_anime",
            "preset": "fast",
            "kind": "video",
            "status": "ok",
            "sample_rel": str(wan_mp4.relative_to(ROOT)),
            "width": rv.width,
            "height": rv.height,
            "num_frames": rv.num_frames,
            "fps": rv.fps,
            "duration_s": rv.duration_s,
            "steps": 16,
            "seed": rv.seed,
            "load_time_s": rv.load_time_s,
            "gen_time_s": rv.gen_time_s,
            "sec_per_step": rv.sec_per_step,
            "peak_vram_mib": rv.peak_vram_mib,
            "peak_ram_mib": rv.peak_ram_mib,
            "gpu_telemetry": gpu_tel,
            "offload_info": rv.offload_info,
            "used_fallback": rv.used_fallback,
            "quality_check": qc,
            "upscale_realesrgan_anime_2x_s": up_s,
        }
    )
    data["runs"] = runs
    data["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    BENCHMARK_RESULTS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("\nSaved Wan 2.2 anime benchmark to benchmarks/results.json", flush=True)


if __name__ == "__main__":
    main()
