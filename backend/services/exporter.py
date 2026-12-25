"""FFmpeg-based video export pipeline: assembly, transitions, interpolation, upscaling, audio mux."""

from __future__ import annotations

import logging
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from backend.app.config import UPSCALERS_DIR

logger = logging.getLogger("vidstudio.exporter")

_UPSCALER_URLS = {
    "realesrgan-anime": (
        "RealESRGAN_x4plus_anime_6B.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    ),
    "realesrgan-photo": (
        "RealESRGAN_x2plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    ),
}


@dataclass
class ClipSpec:
    path: Path
    duration_s: float
    trim_start_s: float = 0.0
    is_image: bool = False


@dataclass
class ExportSettings:
    width: int = 1280
    height: int = 720
    fps: int = 24
    upscale: int = 1  # 1 or 2
    upscaler: str = "lanczos"  # "lanczos" | "realesrgan-anime" | "realesrgan-photo"
    interpolate_fps: int = 0  # 0 = off, else e.g. 48 or 60
    transition: str = "cut"  # "cut" | "crossfade"
    crossfade_s: float = 0.35
    codec: str = "libx264"  # "libx264" | "libx265"
    crf: int = 20
    preset: str = "medium"
    audio_path: Path | None = None
    audio_fade_out_s: float = 1.0


def _maybe_download_upscaler(kind: str) -> Path | None:
    entry = _UPSCALER_URLS.get(kind)
    if not entry:
        return None
    filename, url = entry
    UPSCALERS_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPSCALERS_DIR / filename
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    tmp = dest.with_suffix(".tmp")
    try:
        logger.info("Downloading upscaler %s from %s", filename, url)
        urllib.request.urlretrieve(url, str(tmp))
        tmp.replace(dest)
        return dest
    except Exception as exc:
        logger.warning("Failed to download upscaler %s: %s", kind, exc)
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        return None


def _upscale_tile_fp16(model: Any, img_t: Any, scale: int, tile: int = 512, pad: int = 16) -> Any:
    import torch

    _, c, h, w = img_t.shape
    out = torch.zeros((1, c, h * scale, w * scale), dtype=img_t.dtype, device=img_t.device)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0 = max(0, y - pad)
            x0 = max(0, x - pad)
            y1 = min(h, y + tile + pad)
            x1 = min(w, x + tile + pad)
            patch = img_t[:, :, y0:y1, x0:x1]
            pred = model(patch)
            oy0 = (y - y0) * scale
            ox0 = (x - x0) * scale
            oy1 = oy0 + min(tile, h - y) * scale
            ox1 = ox0 + min(tile, w - x) * scale
            out[:, :, y * scale : min(h, y + tile) * scale, x * scale : min(w, x + tile) * scale] = pred[
                :, :, oy0:oy1, ox0:ox1
            ]
    return out


def _upscale_video_realesrgan(
    src_path: Path,
    dst_path: Path,
    kind: str,
    target_w: int,
    target_h: int,
    fps: int,
) -> bool:
    """Upscale video frames with tiled FP16 Real-ESRGAN via spandrel; returns False on fallback."""
    model_path = _maybe_download_upscaler(kind)
    if model_path is None:
        return False

    model = None
    cap = None
    writer = None
    raw_out = dst_path.with_suffix(".esrgan_raw.mp4")
    try:
        import cv2
        import numpy as np
        import spandrel
        import torch

        if not torch.cuda.is_available():
            return False

        descriptor = spandrel.ModelLoader().load_from_file(str(model_path))
        model = descriptor.model.to(device="cuda", dtype=torch.float16).eval()
        scale = int(getattr(descriptor, "scale", 4 if "anime" in kind else 2))

        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {src_path}")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_out), fourcc, float(fps), (target_w, target_h))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {raw_out}")

        with torch.inference_mode():
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                t = torch.from_numpy(frame_rgb).to(device="cuda", dtype=torch.float16) / 255.0
                t = t.permute(2, 0, 1).unsqueeze(0).contiguous()
                up = _upscale_tile_fp16(model, t, scale=scale, tile=512, pad=16)
                up = up.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0)
                up_np = (up.float().cpu().numpy() * 255.0).round().astype(np.uint8)
                up_bgr = cv2.cvtColor(up_np, cv2.COLOR_RGB2BGR)
                if up_bgr.shape[1] != target_w or up_bgr.shape[0] != target_h:
                    up_bgr = cv2.resize(up_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
                writer.write(up_bgr)

        cap.release()
        cap = None
        writer.release()
        writer = None

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_out),
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(dst_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return True
    except Exception as exc:
        logger.warning("Real-ESRGAN upscaling (%s) failed, falling back to lanczos: %s", kind, exc)
        return False
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if raw_out.exists():
            try:
                raw_out.unlink()
            except OSError:
                pass
        if model is not None:
            del model
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _probe_duration(path: Path) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            text=True,
            timeout=10,
        ).strip()
        return float(out)
    except Exception:
        return 0.0


def export_timeline(
    clips: list[ClipSpec],
    output_path: Path,
    settings: ExportSettings,
    on_progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Assemble clips into a finished MP4 with optional interpolation, upscaling, and audio."""
    if not clips:
        raise ValueError("No clips provided for export")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_w = settings.width * (2 if settings.upscale == 2 else 1)
    target_h = settings.height * (2 if settings.upscale == 2 else 1)
    # Keep even dimensions for H.264/H.265
    target_w -= target_w % 2
    target_h -= target_h % 2
    out_fps = settings.interpolate_fps if settings.interpolate_fps > settings.fps else settings.fps

    if on_progress:
        on_progress(0.05, "preparing_clips")

    # Step 1: normalize each clip to a uniform intermediate segment
    tmp_dir = output_path.parent / f".tmp_{output_path.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    normalized: list[Path] = []

    try:
        use_esrgan = False
        if settings.upscale == 2 and settings.upscaler.startswith("realesrgan"):
            try:
                import torch

                use_esrgan = bool(torch.cuda.is_available())
            except Exception:
                use_esrgan = False

        base_w = settings.width - (settings.width % 2)
        base_h = settings.height - (settings.height % 2)
        scale_filter = (
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={target_w}:{target_h},setsar=1"
        )
        if settings.upscale == 2:
            scale_filter += ",unsharp=5:5:0.45:5:5:0.0"
        pre_esrgan_filter = (
            f"scale={base_w}:{base_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={base_w}:{base_h},setsar=1"
        )

        for idx, clip in enumerate(clips):
            if not clip.path.exists():
                raise FileNotFoundError(f"Missing clip file: {clip.path}")
            seg_path = tmp_dir / f"seg_{idx:03d}.mp4"
            dur = max(0.25, float(clip.duration_s))

            if use_esrgan:
                pre_path = tmp_dir / f"pre_{idx:03d}.mp4"
                if clip.is_image:
                    pre_cmd = [
                        "ffmpeg",
                        "-y",
                        "-loop",
                        "1",
                        "-t",
                        f"{dur:.3f}",
                        "-i",
                        str(clip.path),
                        "-vf",
                        f"{pre_esrgan_filter},fps={settings.fps},format=yuv420p",
                        "-c:v",
                        "libx264",
                        "-crf",
                        "14",
                        "-preset",
                        "veryfast",
                        "-an",
                        str(pre_path),
                    ]
                else:
                    src_dur = _probe_duration(clip.path) or dur
                    input_args = ["-ss", f"{max(0.0, clip.trim_start_s):.3f}"]
                    if src_dur - clip.trim_start_s < dur - 0.05:
                        input_args = ["-stream_loop", "-1", "-ss", f"{max(0.0, clip.trim_start_s):.3f}"]
                    pre_cmd = [
                        "ffmpeg",
                        "-y",
                        *input_args,
                        "-i",
                        str(clip.path),
                        "-t",
                        f"{dur:.3f}",
                        "-vf",
                        f"{pre_esrgan_filter},fps={settings.fps},format=yuv420p",
                        "-c:v",
                        "libx264",
                        "-crf",
                        "14",
                        "-preset",
                        "veryfast",
                        "-an",
                        str(pre_path),
                    ]
                subprocess.run(pre_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                if _upscale_video_realesrgan(pre_path, seg_path, settings.upscaler, target_w, target_h, settings.fps):
                    normalized.append(seg_path)
                    if on_progress:
                        on_progress(0.1 + 0.45 * ((idx + 1) / len(clips)), f"upscaled_clip_{idx + 1}")
                    continue
                # Fallback to lanczos+unsharp for this clip (and disable further attempts)
                use_esrgan = False

            if clip.is_image:
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-loop",
                    "1",
                    "-t",
                    f"{dur:.3f}",
                    "-i",
                    str(clip.path),
                    "-vf",
                    f"{scale_filter},fps={settings.fps},format=yuv420p",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "16",
                    "-preset",
                    "veryfast",
                    "-an",
                    str(seg_path),
                ]
            else:
                src_dur = _probe_duration(clip.path) or dur
                # Loop/slow or trim cleanly to match target duration
                vf_parts = [scale_filter, f"fps={settings.fps}", "format=yuv420p"]
                input_args = ["-ss", f"{max(0.0, clip.trim_start_s):.3f}"]
                if src_dur - clip.trim_start_s < dur - 0.05:
                    input_args = ["-stream_loop", "-1", "-ss", f"{max(0.0, clip.trim_start_s):.3f}"]
                cmd = [
                    "ffmpeg",
                    "-y",
                    *input_args,
                    "-i",
                    str(clip.path),
                    "-t",
                    f"{dur:.3f}",
                    "-vf",
                    ",".join(vf_parts),
                    "-c:v",
                    "libx264",
                    "-crf",
                    "16",
                    "-preset",
                    "veryfast",
                    "-an",
                    str(seg_path),
                ]

            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            normalized.append(seg_path)
            if on_progress:
                on_progress(0.1 + 0.45 * ((idx + 1) / len(clips)), f"normalized_clip_{idx + 1}")

        # Step 2: concatenate (cut or crossfade)
        joined_path = tmp_dir / "joined.mp4"
        total_duration = sum(max(0.25, c.duration_s) for c in clips)

        if settings.transition == "crossfade" and len(normalized) > 1:
            xf = min(settings.crossfade_s, min(c.duration_s for c in clips) * 0.4)
            inputs: list[str] = []
            for seg in normalized:
                inputs.extend(["-i", str(seg)])
            filter_parts: list[str] = []
            offset = max(0.25, clips[0].duration_s) - xf
            prev_label = "0:v"
            for i in range(1, len(normalized)):
                out_label = f"v{i}"
                filter_parts.append(
                    f"[{prev_label}][{i}:v]xfade=transition=fade:duration={xf:.3f}:offset={offset:.3f}[{out_label}]"
                )
                prev_label = out_label
                if i < len(normalized) - 1:
                    offset += max(0.25, clips[i].duration_s) - xf
            total_duration -= xf * (len(normalized) - 1)
            cmd_join = [
                "ffmpeg",
                "-y",
                *inputs,
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                f"[{prev_label}]",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "veryfast",
                str(joined_path),
            ]
        else:
            concat_txt = tmp_dir / "concat.txt"
            concat_txt.write_text("\n".join(f"file '{p.resolve()}'" for p in normalized), encoding="utf-8")
            cmd_join = [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c",
                "copy",
                str(joined_path),
            ]

        if on_progress:
            on_progress(0.62, "assembling_sequence")
        subprocess.run(cmd_join, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        # Step 3: optional frame interpolation + audio mux + final encode
        final_vf: list[str] = []
        if settings.interpolate_fps > settings.fps:
            final_vf.append(f"minterpolate=fps={out_fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1")
        final_vf.append("format=yuv420p")

        cmd_final: list[str] = ["ffmpeg", "-y", "-i", str(joined_path)]
        has_audio = settings.audio_path is not None and settings.audio_path.exists()
        if has_audio:
            cmd_final.extend(["-i", str(settings.audio_path)])

        cmd_final.extend(["-vf", ",".join(final_vf)])
        cmd_final.extend(["-c:v", settings.codec, "-crf", str(settings.crf), "-preset", settings.preset])
        if settings.codec == "libx264":
            cmd_final.extend(["-movflags", "+faststart"])

        if has_audio:
            fade_start = max(0.0, total_duration - settings.audio_fade_out_s)
            af = f"afade=t=out:st={fade_start:.3f}:d={settings.audio_fade_out_s:.3f}" if settings.audio_fade_out_s > 0 else "anull"
            cmd_final.extend(["-map", "0:v:0", "-map", "1:a:0", "-af", af, "-c:a", "aac", "-b:a", "192k", "-shortest"])
        else:
            cmd_final.append("-an")

        cmd_final.append(str(output_path))
        if on_progress:
            on_progress(0.8, "encoding_final_mp4")
        subprocess.run(cmd_final, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        final_dur = _probe_duration(output_path) or total_duration
        size_bytes = output_path.stat().st_size if output_path.exists() else 0
        if on_progress:
            on_progress(1.0, "completed")
        return {
            "output_path": str(output_path),
            "width": target_w,
            "height": target_h,
            "fps": out_fps,
            "duration_s": round(final_dur, 3),
            "size_bytes": size_bytes,
            "has_audio": has_audio,
            "upscale": settings.upscale,
            "transition": settings.transition,
        }
    finally:
        # Clean temporary segments
        for p in tmp_dir.glob("*"):
            try:
                p.unlink()
            except OSError:
                pass
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
