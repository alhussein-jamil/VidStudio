"""Media utilities for video frame extraction and segment stitching."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import cv2


def _probe_video(path: Path) -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,duration",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(path),
            ],
            text=True,
            timeout=15,
        )
        data = json.loads(out)
        streams = data.get("streams") or []
        stream = streams[0] if streams else {}
        fmt = data.get("format") or {}
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        dur = float(stream.get("duration") or fmt.get("duration") or 0.0)
        fps = 24.0
        rate = str(stream.get("r_frame_rate") or "")
        if "/" in rate:
            num_s, den_s = rate.split("/", 1)
            den = float(den_s or 1)
            if den > 0:
                fps = float(num_s) / den
        elif rate:
            fps = float(rate)
        return {"width": width, "height": height, "fps": fps, "duration_s": dur}
    except Exception:
        return {"width": 0, "height": 0, "fps": 24.0, "duration_s": 0.0}


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    count: int = 6,
    timestamps: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Extract crisp RGB PNG frames from a video at evenly spaced or explicit timestamps."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0:
            fps = 24.0
        duration_s = total_frames / fps if total_frames > 0 else 0.0

        if timestamps:
            target_ts = [max(0.0, float(t)) for t in timestamps]
        else:
            n = max(1, int(count))
            if total_frames <= 1 or duration_s <= 0:
                target_ts = [0.0]
            elif n == 1:
                target_ts = [duration_s * 0.5]
            else:
                start_t = duration_s * 0.05
                end_t = duration_s * 0.95
                step = (end_t - start_t) / (n - 1)
                target_ts = [start_t + step * i for i in range(n)]

        results: list[dict[str, Any]] = []
        for idx, ts in enumerate(target_ts):
            frame_idx = int(round(ts * fps))
            if total_frames > 0:
                frame_idx = max(0, min(total_frames - 1, frame_idx))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            out_path = output_dir / f"{video_path.stem}_frame_{idx:02d}.png"
            # cv2.imwrite expects BGR; cap.read() returns BGR, preserving true RGB colors on disk
            if not cv2.imwrite(str(out_path), frame):
                continue
            results.append(
                {
                    "path": out_path,
                    "width": int(w),
                    "height": int(h),
                    "timestamp_s": round(frame_idx / fps, 3),
                }
            )
        return results
    finally:
        cap.release()


def stitch_videos(
    video_paths: list[Path],
    output_path: Path,
    fps: int = 24,
) -> dict[str, Any]:
    """Concatenate multiple video segments into a single continuous H.264 MP4."""
    valid_paths = [Path(p) for p in video_paths]
    if not valid_paths:
        raise ValueError("No video paths provided to stitch")
    for p in valid_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing video segment: {p}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta0 = _probe_video(valid_paths[0])
    target_w = int(meta0["width"] or 0)
    target_h = int(meta0["height"] or 0)
    target_w -= target_w % 2
    target_h -= target_h % 2

    inputs: list[str] = []
    filter_parts: list[str] = []
    concat_labels: list[str] = []
    for i, p in enumerate(valid_paths):
        inputs.extend(["-i", str(p)])
        chain = f"fps={fps},format=yuv420p,setsar=1"
        if target_w > 0 and target_h > 0:
            chain = f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h},{chain}"
        filter_parts.append(f"[{i}:v]{chain}[v{i}]")
        concat_labels.append(f"[v{i}]")

    filter_complex = ";".join(filter_parts) + f";{''.join(concat_labels)}concat=n={len(valid_paths)}:v=1:a=0[outv]"

    cmd = [
        "ffmpeg",
        "-y",
        *inputs,
        "-filter_complex",
        filter_complex,
        "-map",
        "[outv]",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    out_meta = _probe_video(output_path)
    size_bytes = output_path.stat().st_size if output_path.exists() else 0
    return {
        "output_path": str(output_path),
        "width": int(out_meta["width"] or target_w),
        "height": int(out_meta["height"] or target_h),
        "fps": int(fps),
        "duration_s": round(float(out_meta["duration_s"] or 0.0), 3),
        "size_bytes": int(size_bytes),
    }
