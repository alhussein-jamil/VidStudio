# Remaining Limitations & Optimization Roadmap

Target machine: **NVIDIA GeForce RTX 3070 Ti Laptop GPU (8,192 MiB VRAM, Ampere CC 8.6)**, **Intel i7-12700H (14C / 20T)**, **61 GiB RAM**, **NVMe storage**.

## Hardware-Bound Limitations

1. **8 GB VRAM Ceiling & No Native FP8 Tensor Cores (Ampere 8.6)**:
   - Flagship 14B–33B video models (`Wan 2.2 A14B`, `LTX-2 19B`, `MiniMax H3 33B`) require 16–32+ GB VRAM even with aggressive quantization.
   - Ampere CC 8.6 lacks native FP8 tensor cores (introduced on Ada CC 8.9 / Hopper CC 9.0), so VidStudio relies on **BF16 compute with INT8 weight quantization (`mmgp` / `optimum-quanto`)** and **pinned-RAM block offloading** (`HighRAM_LowVRAM`).
2. **Host-to-GPU Offloading Bandwidth**:
   - Because weights larger than ~7 GB stream from system RAM over PCIe during denoising, generation latency scales primarily with PCIe transfer overhead and transformer parameter count.
   - Models run fastest when kept warm in RAM (LRU cache budget: `28 GiB`) and evicted only when switching families or free RAM drops below `12 GiB`.
3. **Video Clip Duration & Native Resolution**:
   - Practical single-pass clips on 8 GB VRAM are 1–3 seconds (`25–73` frames) at `512×320` to `832×480`.
   - Longer cinematic films and music videos are produced by **multi-shot assembly on beat markers** plus **2× post-upscaling** and optional **frame interpolation** in the Export Studio.
4. **Licensing & Regional Constraints**:
   - `MiniMax H3` is excluded from default local installation due to both size (`498.5 GB` raw) and its Community License excluding EU, UK, US, and South Korea.
   - `LTX-2` (19B) requires a paid commercial agreement for entities ≥ $10M annual revenue.
   - VidStudio's default installed stack (`FLUX.2 [klein] 4B`, `Z-Image Turbo`, `Wan 2.2 TI2V-5B`) is **Apache 2.0** (unrestricted commercial/worldwide use); `LTX-Video 2B` uses Lightricks' Open Weights License 0.X.
5. **Post-Processing Quality**:
   - Export Studio currently uses FFmpeg `lanczos` + `unsharp` for 2× upscaling and `minterpolate` (MCI) for 48/60 fps frame interpolation. Neural upscalers and optical-flow interpolators (below) offer sharper motion and detail.

## Highest-Impact Next Optimizations

1. **SageAttention / FlashAttention-2 Triton Kernels**:
   - Replacing PyTorch SDPA with quantized attention (`SageAttention` INT8/INT4 QK) can cut attention compute time by 1.5×–2.2× on Ampere GPUs for video transformers.
2. **Neural Upscaling & Interpolation (`Real-ESRGAN` + `RIFE`)**:
   - Integrate `spandrel` + Real-ESRGAN x2/x4 (tiled FP16) and RIFE v4.x optical-flow interpolation into `backend/services/exporter.py` for superior 1080p/60fps masters compared to `lanczos` and `minterpolate`.
3. **GGUF / Q4 Quantized Backends (`Wan2GP` / `ComfyUI-GGUF` Adapter)**:
   - Adding an optional external ComfyUI-GGUF adapter in `backend/engines/` would unlock experimental `Qwen-Image (Q4_K_M)` and `Wan 2.2 14B (Q4_K_M)` slow-render hero shots using 61 GiB RAM without modifying the UI.
4. **LoRA, IP-Adapter & ControlNet Support**:
   - Load lightweight character/style LoRAs dynamically on `FLUX.2` and `Wan 2.2` for stronger cross-shot identity lock than prompt+reference conditioning alone.
5. **Audio-Reactive Video Conditioning**:
   - Map detected beat energy and onset curves to keyframe/camera prompts or LTX-2/audio-conditioned models once smaller audio-video checkpoints mature for 8 GB VRAM.
6. **Pre-Cached Shared Text Encoders**:
   - Deduplicate `UMT5-XXL` / `T5-XXL` weights on disk and keep quantized text-encoder outputs cached in SQLite so iterative seed/CFG sweeps skip re-encoding the prompt entirely.
