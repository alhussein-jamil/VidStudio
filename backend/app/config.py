"""Central configuration for VidStudio."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "data"
ASSETS_DIR = DATA_DIR / "assets"
PROJECTS_DIR = DATA_DIR / "projects"
LOGS_DIR = DATA_DIR / "logs"
EXPORTS_DIR = DATA_DIR / "exports"
AUDIO_DIR = DATA_DIR / "audio"
LORAS_DIR = DATA_DIR / "loras"
UPSCALERS_DIR = DATA_DIR / "upscalers"
SAMPLES_DIR = ROOT_DIR / "samples"
BENCHMARKS_DIR = ROOT_DIR / "benchmarks"
DOCS_DIR = ROOT_DIR / "docs"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"
DB_PATH = DATA_DIR / "vidstudio.db"
BENCHMARK_RESULTS_PATH = BENCHMARKS_DIR / "results.json"

for _d in (
    DATA_DIR,
    ASSETS_DIR,
    PROJECTS_DIR,
    LOGS_DIR,
    EXPORTS_DIR,
    AUDIO_DIR,
    LORAS_DIR,
    UPSCALERS_DIR,
    SAMPLES_DIR,
    BENCHMARKS_DIR,
    DOCS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# CUDA memory hygiene for 8 GB VRAM GPUs
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DEFAULT_HOST = os.environ.get("VIDSTUDIO_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("VIDSTUDIO_PORT", "7860"))

# Reserve ~512 MiB for desktop / background CUDA contexts
VRAM_SAFETY_MARGIN_MIB = int(os.environ.get("VIDSTUDIO_VRAM_MARGIN_MIB", "512"))
# Budget for RAM-resident pipeline caching (keep headroom for OS & desktop apps)
MAX_RAM_CACHE_GIB = float(os.environ.get("VIDSTUDIO_MAX_RAM_CACHE_GIB", "14.0"))
