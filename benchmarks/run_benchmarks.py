#!/usr/bin/env python3
"""Real hardware benchmark harness for VidStudio image & video models.

Runs comparative benchmarks on the actual RTX 3070 Ti (8 GB VRAM, 61 GiB RAM)
and records exact metrics into benchmarks/results.json + sample outputs in samples/.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any


class GPUSampler:
    """Samples real GPU compute utilization, power draw, and VRAM via NVML every 0.25s."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.util_samples: list[float] = []
        self.power_samples: list[float] = []
        self.vram_used_samples: list[int] = []

    def __enter__(self) -> "GPUSampler":
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            return
        while not self._stop.is_set():
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                pwr = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                self.util_samples.append(float(util.gpu))
                self.power_samples.append(round(float(pwr), 1))
                self.vram_used_samples.append(int(mem.used // (1024 * 1024)))
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def summary(self) -> dict[str, Any]:
        if not self.util_samples:
            return {}
        return {
            "gpu_util_avg_percent": round(sum(self.util_samples) / len(self.util_samples), 1),
            "gpu_util_max_percent": round(max(self.util_samples), 1),
            "gpu_power_avg_w": round(sum(self.power_samples) / len(self.power_samples), 1),
            "gpu_power_max_w": round(max(self.power_samples), 1),
            "nvml_vram_max_mib": max(self.vram_used_samples),
            "samples": len(self.util_samples),
        }

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.app.config import BENCHMARK_RESULTS_PATH, SAMPLES_DIR  # noqa: E402
from backend.engines.adapters import ImageRequest, VideoRequest, generate_image, generate_video  # noqa: E402
from backend.engines.hardware import inspect_hardware  # noqa: E402
from backend.engines.memory import PIPELINE_CACHE, flush_cuda  # noqa: E402

IMAGE_PROMPT = (
    "A lone cyberpunk violinist standing on a rain-slicked Neo-Tokyo rooftop at dusk, "
    "dramatic cyan and amber neon reflections, 35mm anamorphic lens, shallow depth of field, "
    "cinematic film still, ultra detailed skin texture and wet leather coat"
)
EDIT_PROMPT = (
    "Keep the same violinist character and face, place her inside a dimly lit vintage jazz club "
    "with warm golden spotlight, drifting smoke, crimson velvet curtains, 35mm film grain"
)
VIDEO_PROMPT = (
    "Slow cinematic dolly-in toward a lone cyberpunk violinist playing on a rain-slicked rooftop at dusk, "
    "neon reflections rippling in puddles, wind gently moving her coat and hair, falling raindrops, "
    "dramatic cyan and amber rim lighting, smooth film camera motion, 35mm cinema"
)


def _check_image_validity(path: Path) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    return {
        "valid": True,
        "width": im.width,
        "height": im.height,
        "mean_luma": round(float(arr.mean()), 2),
        "std_luma": round(float(arr.std()), 2),
        "size_kb": round(path.stat().st_size / 1024, 1),
    }


def _check_video_validity(path: Path) -> dict[str, Any]:
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        return {"valid": False, "error": "No readable frames"}
    arr = np.stack(frames, axis=0).astype(np.float32)
    diffs = [float(np.abs(arr[i] - arr[i - 1]).mean()) for i in range(1, len(arr))]
    return {
        "valid": True,
        "frame_count": len(frames),
        "mean_luma": round(float(arr.mean()), 2),
        "std_luma": round(float(arr.std()), 2),
        "temporal_delta_mean": round(float(np.mean(diffs)) if diffs else 0.0, 2),
        "temporal_delta_std": round(float(np.std(diffs)) if diffs else 0.0, 2),
        "size_kb": round(path.stat().st_size / 1024, 1),
    }


def save_results(hw: dict[str, Any], runs: list[dict[str, Any]]) -> None:
    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw,
        "runs": runs,
    }
    BENCHMARK_RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    hw = inspect_hardware().to_dict()
    print("=== HARDWARE ===")
    print(json.dumps(hw, indent=2))

    # Load previous results if resuming a partial benchmark run
    runs: list[dict[str, Any]] = []
    if BENCHMARK_RESULTS_PATH.exists():
        try:
            old = json.loads(BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
            runs = old.get("runs", [])
        except Exception:
            runs = []

    done_ids = {r["id"] for r in runs if r.get("status") == "ok"}

    selected = set(sys.argv[1:]) if len(sys.argv) > 1 else None

    def should_run(bench_id: str) -> bool:
        if selected is not None:
            return bench_id in selected
        return bench_id not in done_ids

    keyframe_path = SAMPLES_DIR / "bench_flux2_klein_t2i_1024x576.png"

    benchmarks = [
        {
            "id": "flux2-klein-t2i-fast",
            "model_id": "flux2-klein-4b",
            "task": "t2i",
            "preset": "fast",
            "kind": "image",
            "req": ImageRequest(
                model_id="flux2-klein-4b",
                prompt=IMAGE_PROMPT,
                width=768,
                height=432,
                steps=4,
                guidance_scale=1.0,
                seed=42,
                preset="fast",
            ),
            "out": SAMPLES_DIR / "bench_flux2_klein_t2i_768x432.png",
        },
        {
            "id": "flux2-klein-t2i-balanced",
            "model_id": "flux2-klein-4b",
            "task": "t2i",
            "preset": "balanced",
            "kind": "image",
            "req": ImageRequest(
                model_id="flux2-klein-4b",
                prompt=IMAGE_PROMPT,
                width=1024,
                height=576,
                steps=4,
                guidance_scale=1.0,
                seed=42,
                preset="balanced",
            ),
            "out": keyframe_path,
        },
        {
            "id": "flux2-klein-i2i-edit",
            "model_id": "flux2-klein-4b",
            "task": "i2i_edit",
            "preset": "balanced",
            "kind": "image",
            "req": ImageRequest(
                model_id="flux2-klein-4b",
                prompt=EDIT_PROMPT,
                width=1024,
                height=576,
                steps=4,
                guidance_scale=1.0,
                seed=42,
                preset="balanced",
                reference_images=[keyframe_path],
            ),
            "out": SAMPLES_DIR / "bench_flux2_klein_i2i_edit.png",
        },
        {
            "id": "z-image-turbo-t2i-balanced",
            "model_id": "z-image-turbo",
            "task": "t2i",
            "preset": "balanced",
            "kind": "image",
            "req": ImageRequest(
                model_id="z-image-turbo",
                prompt=IMAGE_PROMPT,
                width=1024,
                height=576,
                steps=9,
                guidance_scale=0.0,
                seed=42,
                preset="balanced",
            ),
            "out": SAMPLES_DIR / "bench_z_image_turbo_1024x576.png",
        },
        {
            "id": "ltx-video-2b-t2v-fast",
            "model_id": "ltx-video-2b",
            "task": "t2v",
            "preset": "fast",
            "kind": "video",
            "req": VideoRequest(
                model_id="ltx-video-2b",
                prompt=VIDEO_PROMPT,
                width=512,
                height=320,
                num_frames=25,
                fps=24,
                steps=16,
                guidance_scale=3.0,
                seed=42,
                preset="fast",
            ),
            "out": SAMPLES_DIR / "bench_ltx2b_t2v_fast.mp4",
        },
        {
            "id": "ltx-video-2b-i2v-balanced",
            "model_id": "ltx-video-2b",
            "task": "i2v",
            "preset": "balanced",
            "kind": "video",
            "req": VideoRequest(
                model_id="ltx-video-2b",
                prompt=VIDEO_PROMPT,
                width=704,
                height=416,
                num_frames=49,
                fps=24,
                steps=25,
                guidance_scale=3.5,
                seed=42,
                preset="balanced",
                first_frame=keyframe_path,
            ),
            "out": SAMPLES_DIR / "bench_ltx2b_i2v_balanced.mp4",
        },
        {
            "id": "wan22-ti2v-5b-i2v-fast",
            "model_id": "wan22-ti2v-5b",
            "task": "i2v",
            "preset": "fast",
            "kind": "video",
            "req": VideoRequest(
                model_id="wan22-ti2v-5b",
                prompt=VIDEO_PROMPT,
                width=640,
                height=384,
                num_frames=25,
                fps=16,
                steps=16,
                guidance_scale=5.0,
                seed=42,
                preset="fast",
                first_frame=keyframe_path,
            ),
            "out": SAMPLES_DIR / "bench_wan22_5b_i2v_fast.mp4",
        },
    ]

    last_model = None
    for b in benchmarks:
        bid = b["id"]
        if not should_run(bid):
            print(f"[SKIP] {bid} (already done or not selected)")
            continue
        # Clear RAM cache when switching model families to avoid peak RAM spikes
        if last_model and last_model != b["model_id"]:
            PIPELINE_CACHE.clear()
            flush_cuda()
        last_model = b["model_id"]

        print(f"\n=== RUNNING {bid} ({b['model_id']} / {b['task']}) ===")
        try:
            with GPUSampler(interval_s=0.25) as gpu_mon:
                if b["kind"] == "image":
                    res = generate_image(
                        b["req"],
                        b["out"],
                        progress_cb=lambda s, t, st: print(f"  [{st}] {s}/{t}", flush=True),
                    )
                    quality = _check_image_validity(b["out"])
                else:
                    res = generate_video(
                        b["req"],
                        b["out"],
                        progress_cb=lambda s, t, st: print(f"  [{st}] {s}/{t}", flush=True),
                    )
                    quality = _check_video_validity(b["out"])
            gpu_tel = gpu_mon.summary()

            entry = {
                "id": bid,
                "model_id": b["model_id"],
                "task": b["task"],
                "preset": b["preset"],
                "kind": b["kind"],
                "status": "ok",
                "sample_rel": str(b["out"].relative_to(ROOT)),
                "width": res.width,
                "height": res.height,
                "num_frames": res.num_frames,
                "fps": res.fps,
                "duration_s": res.duration_s,
                "steps": b["req"].steps,
                "seed": res.seed,
                "load_time_s": res.load_time_s,
                "gen_time_s": res.gen_time_s,
                "sec_per_step": res.sec_per_step,
                "peak_vram_mib": res.peak_vram_mib,
                "peak_ram_mib": res.peak_ram_mib,
                "gpu_telemetry": gpu_tel,
                "offload_info": res.offload_info,
                "used_fallback": res.used_fallback,
                "quality_check": quality,
            }
            print(
                f"[OK] {bid}: gen={res.gen_time_s}s load={res.load_time_s}s "
                f"vram={res.peak_vram_mib}MiB ram={res.peak_ram_mib}MiB "
                f"gpu_avg={gpu_tel.get('gpu_util_avg_percent')}% gpu_max={gpu_tel.get('gpu_util_max_percent')}% "
                f"pwr_max={gpu_tel.get('gpu_power_max_w')}W"
            )
        except Exception as exc:
            print(f"[FAIL] {bid}: {exc}")
            traceback.print_exc()
            entry = {
                "id": bid,
                "model_id": b["model_id"],
                "task": b["task"],
                "preset": b["preset"],
                "kind": b["kind"],
                "status": "failed",
                "error": str(exc)[:600],
            }

        runs = [r for r in runs if r["id"] != bid]
        runs.append(entry)
        save_results(hw, runs)

    PIPELINE_CACHE.clear()
    flush_cuda()
    print(f"\nSaved benchmark results to {BENCHMARK_RESULTS_PATH}")


if __name__ == "__main__":
    main()
