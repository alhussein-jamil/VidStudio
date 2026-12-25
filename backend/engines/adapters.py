"""Unified interchangeable model adapters for Image and Video generation."""

from __future__ import annotations

import logging
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from backend.engines.memory import (
    PIPELINE_CACHE,
    OOMGuard,
    apply_mmgp_offload,
    flush_cuda,
    get_peak_vram_mib,
    get_process_ram_mib,
    reset_peak_vram,
)
from backend.engines.registry import ModelSpec, get_model_spec

logger = logging.getLogger("vidstudio.adapters")


class GenerationCancelled(Exception):
    """Raised cleanly from diffusion step callbacks when a job is cancelled."""


ProgressCB = Callable[[int, int, str], None]


@dataclass
class ImageRequest:
    model_id: str
    prompt: str
    negative_prompt: str = ""
    width: int = 1024
    height: int = 576
    steps: int = 4
    guidance_scale: float = 1.0
    seed: int = -1
    preset: str = "balanced"
    reference_images: list[Path] = field(default_factory=list)
    strength: float = 0.75
    offload_profile: str = "HighRAM_LowVRAM"
    quantize: bool | None = None
    lora_path: str = ""
    lora_scale: float = 0.8


@dataclass
class VideoRequest:
    model_id: str
    prompt: str
    negative_prompt: str = ""
    width: int = 704
    height: int = 416
    num_frames: int = 49
    fps: int = 24
    steps: int = 25
    guidance_scale: float = 3.5
    seed: int = -1
    preset: str = "balanced"
    first_frame: Path | None = None
    last_frame: Path | None = None
    offload_profile: str = "HighRAM_LowVRAM"
    quantize: bool | None = None
    lora_path: str = ""
    lora_scale: float = 0.8


@dataclass
class GenerationResult:
    output_path: Path
    kind: str  # "image" | "video"
    model_id: str
    seed: int
    width: int
    height: int
    num_frames: int
    fps: float
    duration_s: float
    load_time_s: float
    gen_time_s: float
    sec_per_step: float
    peak_vram_mib: float
    peak_ram_mib: float
    offload_info: dict[str, Any]
    used_fallback: bool = False


def _resolve_seed(seed: int) -> int:
    if seed is None or seed < 0:
        return random.randint(1, 2_147_483_646)
    return int(seed)


def _round_mult(value: int, mult: int) -> int:
    return max(mult, (int(value) // mult) * mult)


def _make_step_callback(
    total_steps: int,
    cancel_event: threading.Event | None,
    progress_cb: ProgressCB | None,
    stage: str = "denoising",
) -> Callable[..., Any]:
    def _cb(pipe: Any, step_index: int, timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled("Cancelled by user")
        if progress_cb is not None:
            progress_cb(min(step_index + 1, total_steps), total_steps, stage)
        return callback_kwargs

    return _cb


def _export_frames_mp4(frames: list[Image.Image], output_path: Path, fps: int) -> float:
    import subprocess

    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    w -= w % 2
    h -= h % 2

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames:
            im = fr.convert("RGB")
            if im.size != (w, h):
                im = im.resize((w, h), Image.Resampling.LANCZOS)
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"FFmpeg encode failed (rc={rc}): {stderr.decode(errors='ignore')[-400:]}")
    finally:
        if proc.poll() is None:
            proc.kill()
    return round(len(frames) / max(fps, 1), 3)


def _normalize_video_frames(raw_frames: Any) -> list[Image.Image]:
    out: list[Image.Image] = []
    if isinstance(raw_frames, np.ndarray):
        arr = raw_frames
        if arr.ndim == 5:
            arr = arr[0]
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
        for f in arr:
            out.append(Image.fromarray(f))
        return out
    for f in raw_frames:
        if isinstance(f, Image.Image):
            out.append(f)
        else:
            arr = np.asarray(f)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np.uint8)
            out.append(Image.fromarray(arr))
    return out


def _get_torch_dtype(name: str):
    import torch

    return torch.bfloat16 if name == "bfloat16" else torch.float16


def _resolve_lora_path(lora_path: str) -> Path | None:
    raw = (lora_path or "").strip()
    if not raw:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p
    try:
        from backend.app import config as _cfg

        loras_dir = getattr(_cfg, "LORAS_DIR", _cfg.DATA_DIR / "loras")
    except Exception:
        loras_dir = Path("data/loras")
    return loras_dir / p


def _apply_optional_lora(pipe: Any, lora_path: str, lora_scale: float) -> None:
    """Load, switch, scale, or unload an optional LoRA adapter without fusing weights."""
    current_path = getattr(pipe, "_vidstudio_lora", "")
    current_scale = getattr(pipe, "_vidstudio_lora_scale", None)
    resolved = _resolve_lora_path(lora_path)
    target_path = str(resolved) if resolved is not None else ""
    target_scale = float(lora_scale)

    if not target_path:
        if current_path:
            try:
                pipe.unload_lora_weights()
                logger.info("Unloaded LoRA weights: %s", current_path)
            except Exception as exc:
                logger.warning("Failed to unload LoRA %s: %s", current_path, exc)
            setattr(pipe, "_vidstudio_lora", "")
            setattr(pipe, "_vidstudio_lora_scale", None)
        return

    if current_path == target_path and current_scale == target_scale:
        return

    if not resolved.exists():
        logger.warning("LoRA file not found, skipping: %s", resolved)
        return

    if current_path and current_path != target_path:
        try:
            pipe.unload_lora_weights()
        except Exception as exc:
            logger.warning("Failed to unload previous LoRA %s: %s", current_path, exc)
        setattr(pipe, "_vidstudio_lora", "")
        setattr(pipe, "_vidstudio_lora_scale", None)

    try:
        if current_path != target_path:
            pipe.load_lora_weights(str(resolved))
            logger.info("Loaded LoRA weights: %s (scale=%.2f)", resolved, target_scale)
        if hasattr(pipe, "set_adapters"):
            adapter_names = list(getattr(pipe, "get_active_adapters", lambda: [])() or [])
            if adapter_names:
                pipe.set_adapters(adapter_names, adapter_weights=[target_scale] * len(adapter_names))
        setattr(pipe, "_vidstudio_lora", target_path)
        setattr(pipe, "_vidstudio_lora_scale", target_scale)
    except Exception as exc:
        logger.error("Failed to apply LoRA %s: %s", resolved, exc)
        try:
            if hasattr(pipe, "unload_lora_weights"):
                pipe.unload_lora_weights()
        except Exception:
            pass
        setattr(pipe, "_vidstudio_lora", "")
        setattr(pipe, "_vidstudio_lora_scale", None)


def _load_pipeline(
    spec: ModelSpec,
    offload_profile: str | None = None,
    quantize: bool | None = None,
    pipeline_class_override: str | None = None,
) -> tuple[Any, dict[str, Any], float]:
    """Load (or fetch from RAM cache) a diffusers pipeline configured with mmgp."""
    profile = offload_profile or spec.recommended_offload
    do_quant = spec.quantize_default if quantize is None else quantize
    if pipeline_class_override == "LTXConditionPipeline":
        # Pure BF16 transformer & T5-XXL prevents noisy latents under LTX conditioning.
        do_quant = False
    cls_name = pipeline_class_override or spec.pipeline_class
    cache_key = f"{spec.id}:{cls_name}:{profile}:q={int(do_quant)}"

    cached = PIPELINE_CACHE.get(cache_key)
    if cached is not None:
        pipe, meta = cached
        return pipe, meta, 0.0

    # On 8 GB VRAM cards, evict any other cached model before loading a new one
    # so pinned VRAM preloads from the previous model never collide with loading.
    PIPELINE_CACHE.clear()
    flush_cuda()

    t0 = time.perf_counter()
    import torch
    import diffusers
    from huggingface_hub import snapshot_download

    # Download only required diffusers subdirs (avoids duplicated single-file safetensors!)
    local_dir = snapshot_download(
        repo_id=spec.repo_id,
        allow_patterns=spec.allow_patterns,
        ignore_patterns=spec.ignore_patterns,
    )

    pipe_cls = getattr(diffusers, cls_name, None)
    if pipe_cls is None:
        # Try AutoPipeline or DiffusionPipeline fallback
        pipe_cls = diffusers.DiffusionPipeline

    dtype = _get_torch_dtype(spec.dtype)
    logger.info("Loading %s (%s) from %s dtype=%s", spec.id, pipe_cls.__name__, local_dir, dtype)
    # Force CPU loading so 8 GB VRAM is never spiked during initialization
    with torch.device("cpu"):
        pipe = pipe_cls.from_pretrained(local_dir, dtype=dtype, low_cpu_mem_usage=True)

    # Keep LTX VAE in matching bfloat16 dtype so I2V image encoding matches conv biases
    if spec.family == "LTX-Video" and hasattr(pipe, "vae") and pipe.vae is not None:
        pipe.vae.to(dtype=dtype)

    if pipeline_class_override == "LTXConditionPipeline" and hasattr(pipe, "scheduler") and pipe.scheduler is not None:
        sched_cfg = getattr(pipe.scheduler, "config", None)
        if sched_cfg is not None and getattr(sched_cfg, "use_dynamic_shifting", False):
            pipe.scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_config(
                sched_cfg,
                use_dynamic_shifting=False,
            )

    offload_info = apply_mmgp_offload(
        pipe,
        profile_name=profile,
        quantize_transformer=do_quant,
        # Quantize Qwen3 text encoders (FLUX/Z-Image); keep LTX T5-XXL in BF16 to prevent
        # semantic conditioning drift on long multi-second video clips.
        quantize_text_encoder=(spec.family != "LTX-Video"),
        pinned_memory=(False if profile == "LowRAM_LowVRAM" else None),
        task_kind=spec.kind,
    )
    meta = {
        "model_id": spec.id,
        "repo_id": spec.repo_id,
        "pipeline_class": pipe_cls.__name__,
        "offload": offload_info,
        "local_dir": local_dir,
    }
    PIPELINE_CACHE.put(cache_key, pipe, meta)
    load_time = round(time.perf_counter() - t0, 2)
    return pipe, meta, load_time


def generate_image(
    req: ImageRequest,
    output_path: Path,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressCB | None = None,
) -> GenerationResult:
    """Run image generation (T2I or reference-conditioned I2I/Edit)."""
    import torch

    spec = get_model_spec(req.model_id)
    if spec.kind != "image":
        raise ValueError(f"Model {req.model_id} is not an image model")

    seed = _resolve_seed(req.seed)
    width = _round_mult(req.width, 16)
    height = _round_mult(req.height, 16)
    steps = max(1, int(req.steps))

    ref_imgs: list[Image.Image] = []
    for p in req.reference_images:
        if p and Path(p).exists():
            ref_imgs.append(Image.open(p).convert("RGB"))

    with PIPELINE_CACHE.acquire_gpu():
        flush_cuda()
        reset_peak_vram()
        if progress_cb:
            progress_cb(0, steps, "loading_model")

        pipe, meta, load_time = _load_pipeline(spec, req.offload_profile, req.quantize)
        t_gen = time.perf_counter()

        def _invoke(target_pipe: Any, w: int, h: int) -> Image.Image:
            _apply_optional_lora(target_pipe, req.lora_path, req.lora_scale)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            cb = _make_step_callback(steps, cancel_event, progress_cb, "denoising")
            kwargs: dict[str, Any] = {
                "prompt": req.prompt,
                "width": w,
                "height": h,
                "num_inference_steps": steps,
                "guidance_scale": float(req.guidance_scale),
                "generator": gen,
                "callback_on_step_end": cb,
            }
            if req.negative_prompt and spec.id != "flux2-klein-4b":
                kwargs["negative_prompt"] = req.negative_prompt

            if ref_imgs and "i2i" in spec.capabilities:
                if spec.id == "flux2-klein-4b":
                    kwargs["image"] = ref_imgs if len(ref_imgs) > 1 else ref_imgs[0]
                else:
                    kwargs["image"] = ref_imgs[0]
                    kwargs["strength"] = float(req.strength)

            with torch.inference_mode():
                try:
                    out = target_pipe(**kwargs)
                except TypeError:
                    # Some distilled pipelines omit negative_prompt or callback_on_step_end
                    kwargs.pop("negative_prompt", None)
                    kwargs.pop("callback_on_step_end", None)
                    out = target_pipe(**kwargs)
            return out.images[0]

        def _fallback() -> Image.Image:
            PIPELINE_CACHE.clear()
            fb_pipe, fb_meta, _ = _load_pipeline(spec, "LowRAM_LowVRAM", True)
            meta.update(fb_meta)
            return _invoke(fb_pipe, _round_mult(int(width * 0.75), 16), _round_mult(int(height * 0.75), 16))

        image, used_fallback = OOMGuard.run(
            primary=lambda: _invoke(pipe, width, height),
            fallback=_fallback,
            label=f"image:{spec.id}",
        )
        gen_time = round(time.perf_counter() - t_gen, 2)
        peak_vram = get_peak_vram_mib()
        peak_ram = get_process_ram_mib()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(str(output_path), format="PNG")
        if progress_cb:
            progress_cb(steps, steps, "completed")

        return GenerationResult(
            output_path=output_path,
            kind="image",
            model_id=spec.id,
            seed=seed,
            width=image.width,
            height=image.height,
            num_frames=1,
            fps=0.0,
            duration_s=0.0,
            load_time_s=load_time,
            gen_time_s=gen_time,
            sec_per_step=round(gen_time / max(steps, 1), 3),
            peak_vram_mib=peak_vram,
            peak_ram_mib=peak_ram,
            offload_info=meta.get("offload", {}),
            used_fallback=used_fallback,
        )


def generate_video(
    req: VideoRequest,
    output_path: Path,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressCB | None = None,
) -> GenerationResult:
    """Run video generation (T2V, I2V, or First+Last Frame conditioning)."""
    import torch

    spec = get_model_spec(req.model_id)
    if spec.kind != "video":
        raise ValueError(f"Model {req.model_id} is not a video model")

    seed = _resolve_seed(req.seed)
    steps = max(1, int(req.steps))

    # Align resolutions & frame counts to each architecture's latent compression
    if spec.family == "LTX-Video":
        width = _round_mult(req.width, 32)
        height = _round_mult(req.height, 32)
        # LTX requires num_frames = 8*k + 1
        num_frames = max(9, ((int(req.num_frames) - 1) // 8) * 8 + 1)
    else:
        # Wan requires multiples of 16/32 and num_frames = 4*k + 1
        width = _round_mult(req.width, 32)
        height = _round_mult(req.height, 32)
        num_frames = max(5, ((int(req.num_frames) - 1) // 4) * 4 + 1)

    first_img = Image.open(req.first_frame).convert("RGB") if (req.first_frame and Path(req.first_frame).exists()) else None
    last_img = Image.open(req.last_frame).convert("RGB") if (req.last_frame and Path(req.last_frame).exists()) else None

    with PIPELINE_CACHE.acquire_gpu():
        flush_cuda()
        reset_peak_vram()
        if progress_cb:
            progress_cb(0, steps, "loading_model")

        cls_override: str | None = None
        if spec.family == "LTX-Video":
            if first_img is not None and last_img is not None:
                cls_override = "LTXConditionPipeline"
            elif first_img is not None:
                cls_override = "LTXImageToVideoPipeline"
        elif spec.family == "Wan" and first_img is not None and "i2v" in spec.capabilities:
            cls_override = "WanImageToVideoPipeline"

        pipe, meta, load_time = _load_pipeline(
            spec, req.offload_profile, req.quantize, pipeline_class_override=cls_override
        )
        t_gen = time.perf_counter()

        def _invoke(target_pipe: Any, w: int, h: int, nf: int) -> list[Image.Image]:
            _apply_optional_lora(target_pipe, req.lora_path, req.lora_scale)
            gen = torch.Generator(device="cpu").manual_seed(seed)
            cb = _make_step_callback(steps, cancel_event, progress_cb, "denoising")

            kwargs: dict[str, Any] = {
                "prompt": req.prompt,
                "negative_prompt": req.negative_prompt or "worst quality, inconsistent motion, blurry, jittery, distorted",
                "width": w,
                "height": h,
                "num_frames": nf,
                "num_inference_steps": steps,
                "guidance_scale": float(req.guidance_scale),
                "generator": gen,
                "callback_on_step_end": cb,
            }

            if spec.family == "LTX-Video":
                kwargs["frame_rate"] = int(req.fps)
                if cls_override == "LTXConditionPipeline" and first_img is not None and last_img is not None:
                    from diffusers.pipelines.ltx.pipeline_ltx_condition import (
                        LTXVideoCondition,
                        linear_quadratic_schedule,
                    )

                    kwargs["conditions"] = [
                        LTXVideoCondition(
                            image=first_img.resize((w, h), Image.Resampling.LANCZOS),
                            frame_index=0,
                        ),
                        LTXVideoCondition(
                            image=last_img.resize((w, h), Image.Resampling.LANCZOS),
                            frame_index=nf - 1,
                        ),
                    ]
                    kwargs["timesteps"] = [float(s) * 1000.0 for s in linear_quadratic_schedule(steps)]
                    kwargs["decode_timestep"] = 0.05
                    kwargs["decode_noise_scale"] = 0.025
                elif first_img is not None:
                    kwargs["image"] = first_img.resize((w, h), Image.Resampling.LANCZOS)
            elif spec.family == "Wan":
                if first_img is not None and "i2v" in spec.capabilities:
                    kwargs["image"] = first_img.resize((w, h), Image.Resampling.LANCZOS)
                    if last_img is not None:
                        kwargs["last_image"] = last_img.resize((w, h), Image.Resampling.LANCZOS)

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                try:
                    out = target_pipe(**kwargs)
                except TypeError as exc:
                    if spec.family == "Wan" and "last_image" in kwargs:
                        logger.warning(
                            "Wan pipeline rejected last_image (%s); retrying with first frame only.", exc
                        )
                        kwargs.pop("last_image", None)
                        out = target_pipe(**kwargs)
                    else:
                        kwargs.pop("callback_on_step_end", None)
                        kwargs.pop("frame_rate", None)
                        kwargs.pop("decode_timestep", None)
                        kwargs.pop("decode_noise_scale", None)
                        out = target_pipe(**kwargs)
            return _normalize_video_frames(out.frames[0])

        def _fallback() -> list[Image.Image]:
            nonlocal pipe
            pipe = None
            PIPELINE_CACHE.clear()
            fb_pipe, fb_meta, _ = _load_pipeline(
                spec, "LowRAM_LowVRAM", True, pipeline_class_override=cls_override
            )
            meta.update(fb_meta)
            fb_w = _round_mult(int(width * 0.75), 32)
            fb_h = _round_mult(int(height * 0.75), 32)
            fb_nf = max(17, ((int(num_frames * 0.6) - 1) // 8) * 8 + 1)
            return _invoke(fb_pipe, fb_w, fb_h, fb_nf)

        frames, used_fallback = OOMGuard.run(
            primary=lambda: _invoke(pipe, width, height, num_frames),
            fallback=_fallback,
            label=f"video:{spec.id}",
        )
        gen_time = round(time.perf_counter() - t_gen, 2)
        peak_vram = get_peak_vram_mib()
        peak_ram = get_process_ram_mib()

        if progress_cb:
            progress_cb(steps, steps, "encoding_mp4")
        duration_s = _export_frames_mp4(frames, output_path, int(req.fps))

        if progress_cb:
            progress_cb(steps, steps, "completed")

        fw, fh = frames[0].size
        return GenerationResult(
            output_path=output_path,
            kind="video",
            model_id=spec.id,
            seed=seed,
            width=fw,
            height=fh,
            num_frames=len(frames),
            fps=float(req.fps),
            duration_s=duration_s,
            load_time_s=load_time,
            gen_time_s=gen_time,
            sec_per_step=round(gen_time / max(steps, 1), 3),
            peak_vram_mib=peak_vram,
            peak_ram_mib=peak_ram,
            offload_info=meta.get("offload", {}),
            used_fallback=used_fallback,
        )
