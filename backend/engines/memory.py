"""Memory management, mmgp offloading, INT8 quantization, and OOM-safe execution."""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import psutil

from backend.app.config import MAX_RAM_CACHE_GIB

logger = logging.getLogger("vidstudio.memory")


def flush_cuda() -> None:
    """Release Python garbage and PyTorch CUDA allocator cache."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def get_peak_vram_mib() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def get_allocated_vram_mib() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
    except Exception:
        pass
    return 0.0


def reset_peak_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)
    except Exception:
        pass


def get_process_ram_mib() -> float:
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


def is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg or "cublas_status_alloc_failed" in msg


def configure_cuda_perf() -> None:
    """Enable Ampere TF32 math and cuDNN autotuning for maximum GPU throughput."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def compute_vram_budgets(task_kind: str = "image", profile_name: str = "HighRAM_LowVRAM") -> tuple[dict[str, int], float]:
    """Compute adaptive mmgp VRAM budgets (in MB) from live free GPU memory.

    Overrides mmgp's hardcoded 1200 MB transformer cap so the full 8 GB RTX 3070 Ti
    is actually used while preserving headroom for activations and VAE decode.
    """
    if profile_name == "LowRAM_LowVRAM":
        return {"transformer": 1600, "*": 2400}, 0.80

    free_mib = 7200
    try:
        import torch

        if torch.cuda.is_available():
            free_b, _ = torch.cuda.mem_get_info(0)
            free_mib = int(free_b // (1024 * 1024))
    except Exception:
        pass

    if task_kind == "video":
        # Reserve ~2.6 GB for 3D video latent activations & tiled VAE decode
        transformer_mb = max(2200, min(4600, free_mib - 2600))
        default_mb = max(2400, min(5000, free_mib - 2200))
    else:
        # Image models need less activation headroom — keep DiT nearly/fully resident in VRAM
        transformer_mb = max(2400, min(5800, free_mib - 1500))
        default_mb = max(2400, min(5200, free_mib - 2000))
    return {"transformer": transformer_mb, "*": default_mb}, 0.88


def apply_mmgp_offload(
    pipe: Any,
    profile_name: str = "HighRAM_LowVRAM",
    quantize_transformer: bool = True,
    quantize_text_encoder: bool = True,
    pinned_memory: bool | str | None = None,
    task_kind: str = "image",
    extra_models: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach mmgp memory offloading to a diffusers pipeline (with graceful fallback).

    Uses adaptive VRAM budgets + transformer-only partial pinning so most/all transformer
    blocks stay resident on the GPU without pinning large text encoders into RAM.
    """
    configure_cuda_perf()

    if pinned_memory is None:
        if profile_name == "LowRAM_LowVRAM":
            effective_pin: bool | str = False
            partial_pin = False
        elif os.environ.get("VIDSTUDIO_PIN_TRANSFORMER") == "0":
            effective_pin = False
            partial_pin = False
        else:
            effective_pin = "transformer"
            partial_pin = True
    else:
        effective_pin = pinned_memory
        partial_pin = (effective_pin == "transformer")

    budgets, safety_coeff = compute_vram_budgets(task_kind=task_kind, profile_name=profile_name)

    info: dict[str, Any] = {
        "engine": "none",
        "profile": profile_name,
        "quantized": False,
        "quantized_text_encoder": False,
        "pinned_memory": effective_pin,
        "partial_pinning": partial_pin,
        "budgets_mb": budgets,
        "vram_safety_coefficient": safety_coeff,
        "perc_reserved_mem_max": 0.25,
    }

    try:
        import safetensors
        from mmgp import offload, profile_type, safetensors2

        # mmgp 3.8.2 monkey-patches safe_open across safetensors, accelerate, and transformers
        # with a wrapper that rejects the `backend` kwarg introduced in diffusers 0.44+ / transformers 5+.
        orig_open = getattr(safetensors2, "_old_safe_open", None)
        if orig_open is not None:
            safetensors.safe_open = orig_open
            try:
                import accelerate.utils.modeling as _acc_mod

                _acc_mod.safe_open = orig_open
            except Exception:
                pass
            try:
                import transformers.modeling_utils as _tf_mod

                _tf_mod.safe_open = orig_open
            except Exception:
                pass

        profile_map = {
            "HighRAM_HighVRAM": profile_type.HighRAM_HighVRAM,
            "HighRAM_LowVRAM": profile_type.HighRAM_LowVRAM,
            "HighRAM_LowVRAM_Fast": profile_type.HighRAM_LowVRAM,
            "LowRAM_HighVRAM": profile_type.LowRAM_HighVRAM,
            "LowRAM_LowVRAM": profile_type.LowRAM_LowVRAM,
            "VerylowRAM_LowVRAM": profile_type.VerylowRAM_LowVRAM,
        }
        chosen = profile_map.get(profile_name, profile_type.HighRAM_LowVRAM)

        kwargs: dict[str, Any] = {
            "quantizeTransformer": bool(quantize_transformer),
            "pinnedMemory": effective_pin,
            "partialPinning": partial_pin,
            "budgets": budgets,
            "vram_safety_coefficient": safety_coeff,
            "perc_reserved_mem_max": 0.25,
        }
        extra_quant: list[str] = []
        if quantize_text_encoder:
            if getattr(pipe, "text_encoder", None) is not None:
                extra_quant.append("text_encoder")
            if getattr(pipe, "text_encoder_2", None) is not None:
                extra_quant.append("text_encoder_2")
        if extra_quant:
            kwargs["extraModelsToQuantize"] = extra_quant

        # Enable diffusers attention / VAE memory savers before offloading
        _enable_vae_savers(pipe)

        target: Any = pipe
        if extra_models:
            target = dict(extra_models)
            for attr in ("transformer", "text_encoder", "text_encoder_2", "vae"):
                obj = getattr(pipe, attr, None)
                if obj is not None and attr not in target:
                    target[attr] = obj

        logger.info(
            "Applying mmgp offload profile=%s kind=%s budgets=%s quantize=%s extra_quant=%s pinned=%s partial=%s",
            profile_name,
            task_kind,
            budgets,
            quantize_transformer,
            extra_quant,
            effective_pin,
            partial_pin,
        )
        offload_obj = offload.profile(target, chosen, **kwargs)
        # Retain controller so _dispose_entry can call unload_all() and release()
        try:
            setattr(pipe, "_vidstudio_offload", offload_obj)
        except Exception:
            pass
        info["engine"] = "mmgp"
        info["quantized"] = bool(quantize_transformer)
        info["quantized_text_encoder"] = bool(extra_quant)
        return info
    except Exception as exc:
        logger.warning("mmgp offload failed (%s); falling back to diffusers CPU offload", exc)

    # Fallback: diffusers sequential/model CPU offload + optional optimum-quanto INT8
    _enable_vae_savers(pipe)
    try:
        if quantize_transformer and hasattr(pipe, "transformer") and pipe.transformer is not None:
            from optimum.quanto import freeze, qint8, quantize

            logger.info("Quantizing transformer to INT8 with optimum-quanto")
            quantize(pipe.transformer, weights=qint8)
            freeze(pipe.transformer)
            info["quantized"] = True
    except Exception as qexc:
        logger.warning("optimum-quanto INT8 quantization skipped: %s", qexc)

    try:
        if profile_name == "LowRAM_LowVRAM":
            pipe.enable_sequential_cpu_offload()
            info["engine"] = "diffusers_sequential_offload"
        else:
            pipe.enable_model_cpu_offload()
            info["engine"] = "diffusers_model_offload"
    except Exception as fexc:
        logger.warning("diffusers CPU offload failed (%s); leaving on current device", fexc)
        info["engine"] = "manual"
    return info


def _enable_vae_savers(pipe: Any) -> None:
    vae = getattr(pipe, "vae", None)
    if vae is None:
        return
    for method in ("enable_slicing", "enable_tiling"):
        fn = getattr(vae, method, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
    for method in ("enable_vae_slicing", "enable_vae_tiling"):
        fn = getattr(pipe, method, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass


class PipelineCache:
    """Thread-safe RAM-resident LRU cache of loaded pipelines with strict GPU lock."""

    def __init__(self, max_ram_gib: float = MAX_RAM_CACHE_GIB) -> None:
        self.max_ram_gib = max_ram_gib
        self._lock = threading.RLock()
        self._gpu_lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[Any, dict[str, Any], float]] = OrderedDict()

    @contextmanager
    def acquire_gpu(self) -> Iterator[None]:
        self._gpu_lock.acquire()
        try:
            yield
        finally:
            self._gpu_lock.release()

    def get(self, key: str) -> tuple[Any, dict[str, Any]] | None:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            self._entries.move_to_end(key)
            return item[0], item[1]

    def put(self, key: str, pipe: Any, meta: dict[str, Any]) -> None:
        with self._lock:
            self._entries[key] = (pipe, meta, time.time())
            self._entries.move_to_end(key)
            self._evict_if_needed(keep_key=key)

    def _evict_if_needed(self, keep_key: str) -> None:
        while len(self._entries) > 1:
            rss_gib = psutil.Process().memory_info().rss / (1024**3)
            avail_gib = psutil.virtual_memory().available / (1024**3)
            if rss_gib <= self.max_ram_gib and avail_gib >= 6.0:
                break
            oldest_key = next(iter(self._entries))
            if oldest_key == keep_key:
                break
            self._dispose_entry(oldest_key)

    def evict(self, key: str) -> bool:
        with self._lock:
            if key in self._entries:
                self._dispose_entry(key)
                return True
            return False

    def clear(self) -> None:
        with self._lock:
            for k in list(self._entries.keys()):
                self._dispose_entry(k)
        flush_cuda()

    def _dispose_entry(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        pipe, _, _ = entry
        logger.info("Evicting cached pipeline: %s", key)
        try:
            offload_obj = getattr(pipe, "_vidstudio_offload", None)
            if offload_obj is not None:
                if hasattr(offload_obj, "unload_all"):
                    offload_obj.unload_all()
                if hasattr(offload_obj, "release"):
                    offload_obj.release()
                try:
                    delattr(pipe, "_vidstudio_offload")
                except Exception:
                    pass
            if hasattr(pipe, "_mmgp_hook"):
                delattr(pipe, "_mmgp_hook")
            if hasattr(pipe, "remove_all_hooks"):
                pipe.remove_all_hooks()
            # Ensure mmgp-hooked submodels release VRAM references & default device
            for attr in ("transformer", "text_encoder", "text_encoder_2", "vae"):
                sub = getattr(pipe, attr, None)
                if sub is not None and hasattr(sub, "_offload_hooks"):
                    delattr(sub, "_offload_hooks")
        except Exception as exc:
            logger.warning("Error releasing mmgp offload controller for %s: %s", key, exc)
        try:
            import torch

            torch.set_default_device("cpu")
        except Exception:
            pass
        del pipe
        flush_cuda()

    def list_loaded(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"key": k, "loaded_at": ts, "meta": meta}
                for k, (_, meta, ts) in self._entries.items()
            ]


class OOMGuard:
    """Helper to run a GPU callable with one automatic cache-flush + fallback retry."""

    @staticmethod
    def run(
        primary: Callable[[], Any],
        fallback: Callable[[], Any] | None = None,
        label: str = "generation",
    ) -> tuple[Any, bool]:
        """Returns (result, used_fallback)."""
        try:
            return primary(), False
        except Exception as exc:
            if not is_oom_error(exc):
                raise
            logger.warning("CUDA OOM during %s; flushing caches and retrying...", label)
            flush_cuda()
            if fallback is not None:
                return fallback(), True
            return primary(), False


PIPELINE_CACHE = PipelineCache()
