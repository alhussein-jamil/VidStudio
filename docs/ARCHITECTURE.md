# VidStudio Architecture

```mermaid
flowchart TD
    UI["React 19 + Tailwind v4 SPA (frontend/dist)"] <-->|REST + WebSocket| API["FastAPI Server (backend/app/main.py)"]
    API --> DB["SQLite WAL DB (data/vidstudio.db)"]
    API --> Q["Priority Job Queue (backend/services/queue.py)"]
    API --> AU["Local Audio Analyzer (librosa)"]
    API --> HW["Hardware & Telemetry (pynvml + psutil)"]
    Q --> ADP["Unified Model Adapters (backend/engines/adapters.py)"]
    Q --> EXP["FFmpeg 8 Export Pipeline (backend/services/exporter.py)"]
    ADP --> MEM["mmgp HighRAM_LowVRAM + INT8 + OOMGuard"]
    MEM --> CACHE["RAM-Resident LRU Pipeline Cache (28 GiB budget)"]
    CACHE --> M1["FLUX.2 Klein 4B (T2I / I2I / Ref)"]
    CACHE --> M2["Z-Image Turbo 6B (T2I)"]
    CACHE --> M3["LTX-Video 2B (T2V / I2V / First+Last)"]
    CACHE --> M4["Wan 2.2 TI2V-5B (T2V / I2V)"]
```

## Key Design Decisions

1. **Single-Process GPU Worker**: Strict mutex lock prevents concurrent CUDA allocations from causing OOM on 8 GB VRAM.
2. **Crash Recovery**: On startup, any job left in `running` state after an unexpected shutdown is marked `interrupted` with one-click Retry.
3. **Mid-Step Cancellation**: Each active job owns a `threading.Event` checked inside diffusion `callback_on_step_end` for clean abort.
4. **OOM Resilience**: `OOMGuard` flushes CUDA cache, evicts RAM-cached models, drops to `LowRAM_LowVRAM` + lower resolution/frame budget, and retries automatically.
5. **Reproducible Provenance**: Every generated image, video, and export stores full parameters (`model_id`, `seed`, `steps`, `cfg`, `width`, `height`, `num_frames`, `fps`, `ref_ids`) and measured telemetry (`load_time_s`, `gen_time_s`, `peak_vram_mib`, `peak_ram_mib`).
6. **Direct Local Storage**: Media files live under `data/assets/`, `data/audio/`, and `data/exports/` with HTTP Range support for smooth video seeking.
