"""Hardware discovery and live GPU/RAM/CPU telemetry."""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

import psutil

from backend.app.config import ROOT_DIR

try:
    import pynvml

    _NVML_AVAILABLE = True
except Exception:
    pynvml = None  # type: ignore[assignment]
    _NVML_AVAILABLE = False

_nvml_initialized = False


def _ensure_nvml() -> bool:
    global _nvml_initialized
    if not _NVML_AVAILABLE:
        return False
    if not _nvml_initialized:
        try:
            pynvml.nvmlInit()
            _nvml_initialized = True
        except Exception:
            return False
    return True


@dataclass
class HardwareProfile:
    os: str
    kernel: str
    cpu_model: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    ram_total_gib: float
    ram_available_gib: float
    swap_total_gib: float
    disk_total_gib: float
    disk_free_gib: float
    gpu_available: bool
    gpu_name: str
    gpu_vram_total_mib: int
    gpu_vram_free_mib: int
    gpu_compute_cap: str
    gpu_driver: str
    cuda_version: str
    torch_version: str
    supports_bf16: bool
    supports_native_fp8: bool
    recommended_profile: str
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "Unknown CPU"


def inspect_hardware() -> HardwareProfile:
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    disk = shutil.disk_usage(ROOT_DIR)

    gpu_available = False
    gpu_name = "CPU Only"
    vram_total_mib = 0
    vram_free_mib = 0
    compute_cap = "N/A"
    driver = "N/A"
    cuda_version = "N/A"
    torch_version = "N/A"
    supports_bf16 = False
    supports_native_fp8 = False

    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda or "N/A"
        if torch.cuda.is_available():
            gpu_available = True
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_total_mib = int(props.total_memory // (1024 * 1024))
            compute_cap = f"{props.major}.{props.minor}"
            supports_bf16 = props.major >= 8
            supports_native_fp8 = (props.major > 8) or (props.major == 8 and props.minor >= 9)
            free_b, _ = torch.cuda.mem_get_info(0)
            vram_free_mib = int(free_b // (1024 * 1024))
    except Exception:
        pass

    if _ensure_nvml():
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            drv = pynvml.nvmlSystemGetDriverVersion()
            driver = drv.decode("utf-8") if isinstance(drv, bytes) else str(drv)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            vram_total_mib = int(mem.total // (1024 * 1024))
            vram_free_mib = int(mem.free // (1024 * 1024))
            if not gpu_available:
                name = pynvml.nvmlDeviceGetName(handle)
                gpu_name = name.decode("utf-8") if isinstance(name, bytes) else str(name)
                gpu_available = True
        except Exception:
            pass
    else:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                timeout=3,
            ).strip()
            if out:
                driver = out.splitlines()[0].strip()
        except Exception:
            pass

    ram_total_gib = round(vm.total / (1024**3), 1)
    ram_avail_gib = round(vm.available / (1024**3), 1)

    notes: list[str] = []
    if gpu_available and vram_total_mib <= 9000 and ram_total_gib >= 32:
        recommended_profile = "HighRAM_LowVRAM"
        notes.append(
            f"8 GB VRAM class paired with {ram_total_gib} GiB RAM: optimal strategy is "
            "mmgp HighRAM_LowVRAM (pinned RAM offloading) + INT8 weight quantization + SDPA."
        )
    elif gpu_available and vram_total_mib <= 9000:
        recommended_profile = "LowRAM_LowVRAM"
        notes.append("Low VRAM and limited RAM: using aggressive sequential block offloading.")
    elif gpu_available and vram_total_mib >= 20000:
        recommended_profile = "HighRAM_HighVRAM"
        notes.append("High VRAM detected: full-GPU residency enabled.")
    else:
        recommended_profile = "LowRAM_LowVRAM"

    if supports_bf16 and not supports_native_fp8:
        notes.append(
            f"Compute capability {compute_cap} (Ampere): native BF16/TF32 supported; "
            "no native FP8 tensor cores — prefer BF16 compute with INT8 weight quantization."
        )

    return HardwareProfile(
        os=f"{platform.system()} {platform.release()}",
        kernel=platform.version(),
        cpu_model=_read_cpu_model(),
        cpu_cores_physical=psutil.cpu_count(logical=False) or 1,
        cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
        ram_total_gib=ram_total_gib,
        ram_available_gib=ram_avail_gib,
        swap_total_gib=round(sw.total / (1024**3), 1),
        disk_total_gib=round(disk.total / (1024**3), 1),
        disk_free_gib=round(disk.free / (1024**3), 1),
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        gpu_vram_total_mib=vram_total_mib,
        gpu_vram_free_mib=vram_free_mib,
        gpu_compute_cap=compute_cap,
        gpu_driver=driver,
        cuda_version=cuda_version,
        torch_version=torch_version,
        supports_bf16=supports_bf16,
        supports_native_fp8=supports_native_fp8,
        recommended_profile=recommended_profile,
        notes=notes,
    )


def sample_telemetry() -> dict[str, Any]:
    """Return lightweight live system telemetry for UI polling & WebSocket push."""
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(ROOT_DIR)
    data: dict[str, Any] = {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_used_mib": int((vm.total - vm.available) // (1024 * 1024)),
        "ram_total_mib": int(vm.total // (1024 * 1024)),
        "ram_percent": round(vm.percent, 1),
        "disk_free_gib": round(disk.free / (1024**3), 1),
        "gpu_util_percent": 0.0,
        "vram_used_mib": 0,
        "vram_total_mib": 0,
        "vram_percent": 0.0,
        "gpu_temp_c": 0,
        "gpu_power_w": 0.0,
    }
    if _ensure_nvml():
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
            data["gpu_util_percent"] = float(util.gpu)
            data["vram_used_mib"] = int(mem.used // (1024 * 1024))
            data["vram_total_mib"] = int(mem.total // (1024 * 1024))
            data["vram_percent"] = round((mem.used / max(mem.total, 1)) * 100.0, 1)
            data["gpu_temp_c"] = int(temp)
            data["gpu_power_w"] = round(power_mw / 1000.0, 1)
        except Exception:
            pass
    return data
