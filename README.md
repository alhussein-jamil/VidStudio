# VidStudio — Local-First AI Video Production Studio

Standalone, local-first AI filmmaking and music-video studio built and benchmarked for **NVIDIA RTX 3070 Ti Laptop GPU (8 GB VRAM, Ampere CC 8.6) + 61 GiB RAM + 20-thread CPU**.

All inference, audio beat detection, project storage, and FFmpeg assembly run locally with zero paid APIs or mandatory external services.

## Setup

Requires Python 3.12 (`uv`), Node.js 20+, FFmpeg 8+, and an NVIDIA GPU (benchmarked on RTX 3070 Ti Laptop 8 GB VRAM + 61 GiB RAM).

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  torch torchvision --index-url https://download.pytorch.org/whl/cu132
uv pip install --python .venv/bin/python \
  "git+https://github.com/huggingface/diffusers.git" \
  accelerate transformers safetensors optimum-quanto mmgp hf-xet spandrel \
  fastapi "uvicorn[standard]" python-multipart pillow numpy librosa soundfile \
  psutil nvidia-ml-py "mcp>=2.4" pytest

cd frontend && npm install && npm run build && cd ..
```

## Quick Start

```bash
./launch.sh
```

Open **http://127.0.0.1:7860**.

Flags:
- `./launch.sh --port 8080` — custom port
- `./launch.sh --dev` — FastAPI hot reload + Vite dev server (`:5173`)

## Studio Views

- **Image Playground** — T2I, I2I reference editing, character conditioning, presets (`Fast Preview`, `Balanced`, `Maximum Quality`), collapsible advanced controls, one-click Animate.
- **Video Playground** — T2V, I2V, and First+Last Frame conditioning (LTX-Video), camera motion helpers, live step progress.
- **Character Studio** — Persistent character sheets generating portraits, turnarounds, expressions, and full-body poses from locked appearance/outfit traits.
- **Storyboard Studio** — Scene & shot organization with independent per-shot keyframe and video regeneration.
- **Music & Timeline** — Local `librosa` BPM detection, beat & transition markers, canvas waveform, beat-snapped timeline assembly, built-in synthetic demo beat generator.
- **Generation Queue** — SQLite-backed priority queue with crash recovery, step-level cancellation, and one-click retry.
- **Asset Library** — Search/filter assets, side-by-side A/B comparison, full seed/parameter/metric provenance, disk usage tracking.
- **Benchmark Dashboard** — Target hardware profile, measured latency/VRAM/RAM runs, license audit, and task-specific model recommendations.
- **Export Studio** — FFmpeg 8 assembly with hard cuts or crossfades, optional 2× Lanczos+unsharp upscaling, optional motion-compensated frame interpolation (48/60 fps), and soundtrack muxing.

## Architecture

- **Backend**: FastAPI + Uvicorn + SQLite (WAL) + WebSockets (`backend/`)
- **Inference**: `diffusers` + `mmgp` (`HighRAM_LowVRAM` pinned-RAM block offloading) + INT8 weight quantization (`optimum-quanto` / `mmgp`) + PyTorch SDPA + VAE tiling/slicing + OOM retry guard
- **Audio**: `librosa` + `soundfile` + `numpy`
- **Export**: FFmpeg 8.0.1 (`libx264` / `libx265`, `xfade`, `minterpolate`, `lanczos` + `unsharp`, AAC)
- **Frontend**: React 19 + TypeScript + Vite + Tailwind CSS v4 (`frontend/`), built to `frontend/dist` and served by FastAPI

## Model Portfolio & License Summary

See [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) for measured hardware benchmarks, exact licenses, and task recommendations.
See [docs/LIMITATIONS_AND_OPTIMIZATIONS.md](docs/LIMITATIONS_AND_OPTIMIZATIONS.md) for honest 8 GB VRAM limitations and future optimization paths.
See [docs/MCP.md](docs/MCP.md) for the full Model Context Protocol server (`./vidstudio-mcp`) tool catalog and client configuration.

## Automated Tests

```bash
.venv/bin/pytest backend/tests/
```
