# VidStudio Hardware Benchmark Report

Measured on **2026-12-23** using `benchmarks/run_benchmarks.py` and `benchmarks/e2e_music_video.py`.

## Verified Target Hardware & Software Stack

| Component | Measured Value |
| :--- | :--- |
| **OS / Kernel** | Ubuntu / Linux `7.0.0-48-generic` (`x86_64`) |
| **CPU** | 12th Gen Intel Core i7-12700H (14 cores / 20 threads) |
| **RAM / Swap** | `61.2 GiB` RAM / `32.0 GiB` Swap |
| **Storage** | NVMe `553.3 GiB` total (`~200 GiB` free after model downloads) |
| **GPU** | NVIDIA GeForce RTX 3070 Ti Laptop GPU (`8,192 MiB` VRAM, ~`7,500 MiB` free) |
| **Compute Capability** | `8.6` (Ampere — native BF16/TF32, **no native FP8 tensor cores**) |
| **Driver / CUDA** | `595.112.07` / CUDA `13.2` |
| **Inference Stack** | Python `3.12.16`, PyTorch `2.16.0+cu132`, `diffusers 0.44.0.dev0`, `mmgp 3.8.2`, `optimum-quanto 0.2.7`, `transformers 5.27.1`, `triton 3.9.0`, FFmpeg `8.0.1` |

Because Ampere CC 8.6 lacks native FP8 tensor cores, the optimal strategy is **BF16 compute with INT8 weight quantization (`quanto.qint8`) and `mmgp` layer offloading (`HighRAM_LowVRAM`)**.

---

## Measured Model Benchmarks

All runs succeeded with **zero OOM crashes**, **zero fallback retries**, and **100.0% peak GPU utilization** on the RTX 3070 Ti (8 GB VRAM) after overriding `mmgp`'s hardcoded `1,200 MB` transformer budget with adaptive live VRAM budgets (`image`: up to `5,800 MB`, `video`: up to `4,600 MB`, `vram_safety_coefficient=0.88`), transformer-only `partialPinning=True`, INT8 text-encoder quantization, and Ampere TF32 + `cudnn.benchmark`.

| Benchmark ID | Model | Task | Resolution / Frames | Steps | Gen Time | Sec / Step | Peak VRAM | Peak RAM | GPU Avg / Max (Power) | Sample |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `flux2-klein-t2i-fast` | `FLUX.2 [klein] 4B` | T2I | `768×432` | 4 | **7.13s** | 1.78s | **4,369 MiB** | **11,023 MiB** | 18.9% / **100%** (93.2W)\* | `samples/bench_flux2_klein_t2i_768x432.png` |
| `flux2-klein-t2i-balanced` | `FLUX.2 [klein] 4B` | T2I | `1024×576` | 4 | **7.16s** | 1.79s | **4,530 MiB** | **11,050 MiB** | **88.0%** / **100%** (96.7W) | `samples/bench_flux2_klein_t2i_1024x576.png` |
| `flux2-klein-i2i-edit` | `FLUX.2 [klein] 4B` | I2I Edit | `1024×576` | 4 | **8.75s** | 2.19s | **5,005 MiB** | **11,073 MiB** | **83.4%** / **100%** (96.8W) | `samples/bench_flux2_klein_i2i_edit.png` |
| `z-image-turbo-t2i-balanced` | `Z-Image Turbo` (6B) | T2I | `1024×576` | 9 | **14.87s** | 1.65s | **5,431 MiB** | **16,708 MiB** | 39.5% / **100%** (104.8W)\* | `samples/bench_z_image_turbo_1024x576.png` |
| `ltx-video-2b-t2v-fast` | `LTX-Video 2B` (0.9.5) | T2V | `512×320 × 25f` (`1.04s`) | 16 | **8.28s** | 0.52s | **4,039 MiB** | **18,069 MiB** | 33.2% / **100%** (88.0W)\* | `samples/bench_ltx2b_t2v_fast.mp4` |
| `ltx-video-2b-i2v-balanced` | `LTX-Video 2B` (0.9.5) | I2V | `704×416 × 49f` (`2.04s`) | 25 | **26.92s** | 1.08s | **4,039 MiB** | **18,933 MiB** | **63.9%** / **100%** (100.3W) | `samples/bench_ltx2b_i2v_balanced.mp4` |
| `wan22-ti2v-5b-anime-flf2v` | `Wan 2.2 TI2V-5B` | Anime I2V/FLF2V | `640×384 × 25f` (`1.56s`) | 16 | **60.24s** | 2.33s | **4,733 MiB** | **20,494 MiB** | **70.9%** / **100%** (102.6W) | `samples/bench_wan22_5b_anime.mp4` |
| `realesrgan-anime-2x` | `RealESRGAN_x4plus_anime_6B` | 2× Upscale | `640×384 → 1280×768` | — | **13.75s** | — | tiled FP16 | — | GPU (`spandrel`) | `samples/bench_wan22_5b_anime_realesrgan_2x.mp4` |

*\*Includes one-time model loading + `cudnn.benchmark` warmup inside the `GPUSampler` window; warm runs show sustained 64–88% average and 100% peak GPU utilization.*

### Anime Music-Video Visual QA (`FLUX.2` → `Wan 2.2 TI2V-5B` → `Real-ESRGAN Anime 2×`)

- **`FLUX.2 [klein] 4B` Anime Start → End Lock** (`samples/anime_start_flux2.png` → `samples/anime_end_flux2.png`):
  - Generated in **8.00s** (start, 4.47 GiB VRAM) and **7.87s** (end with reference lock, 5.10 GiB VRAM).
  - Locked exact character face, hair, uniform, piano reflection, sheet music, and classroom geometry while adding cherry blossom petals & smiling expression.
- **`Wan 2.2 TI2V-5B` Anime** (`samples/bench_wan22_5b_anime.mp4`):
  - Ran cleanly at **60.24s**, **4,733 MiB peak VRAM**, **20.5 GiB RAM** (**25.9 GiB min system RAM free**), **70.9% avg / 100.0% peak GPU (102.6W)**.
  - Frames 0–8 stay razor-sharp with clean anime lighting drift; late frames (16–24) show bottom-corner color saturation artifact under `16 steps` + INT8 `UMT5-XXL` + `640×384` — use **28+ steps / `832×480`** (or keep `UMT5-XXL` unquantized) for final hero renders.
- **`Real-ESRGAN Anime 2×` (`spandrel` tiled FP16)**:
  - Upscaled 25 frames `640×384 → 1280×768` in **13.75s** with razor-sharp theatrical anime linework and zero blur/halos.

### GPU Budget Optimization — Before vs After

`mmgp`'s default `HighRAM_LowVRAM` profile caps transformer residency at **1,200 MB** (`budgets={"transformer": 1200, "*": 3000}`), forcing 78–91% of weights to stream over PCIe every denoising step. Replacing that cap with dynamic live VRAM budgets + TF32 produced major speedups and RAM reductions:

| Benchmark | Before (1.2 GB cap) | After (Dynamic Budget + TF32) | Speedup | Peak VRAM Change | Peak RAM Change |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `ltx-video-2b-i2v-balanced` | 62.01s | **26.92s** | **2.30× faster** | 5,772 → 4,039 MiB | **44.7 → 18.9 GiB (-58%)** |
| `ltx-video-2b-t2v-fast` | 12.75s | **8.28s** | **1.54× faster** | 2,851 → 4,039 MiB | 19.2 → 18.1 GiB |
| `z-image-turbo-t2i-balanced` | 23.08s | **14.87s** | **1.55× faster** | 3,103 → 5,431 MiB | 13.0 → 16.7 GiB |
| `flux2-klein-t2i-balanced` | 6.65s | **7.16s** | ~1.0× | 3,276 → 4,530 MiB | **15.1 → 11.1 GiB (-27%)** |
| `flux2-klein-i2i-edit` | 8.66s | **8.75s** | ~1.0× | 3,751 → 5,005 MiB | **14.9 → 11.1 GiB (-25%)** |

**Load times:** Warm NVMe loads take `8.5–21.3s`, and same-model RAM-cache hits take **`0.0s`**. System available RAM stayed **≥ 25.1 GiB free** across all 6 consecutive model switches.

### Notes

- `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (Apache 2.0, 34.2 GB) is now **100% downloaded locally** (`29/29 files`) and benchmarked above.

---

## Visual Quality & Temporal Coherence Findings

- **`FLUX.2 [klein] 4B`**:
  - Cinema-grade lighting, wet-surface reflections, and film grain in **~6.5s**.
  - Strong I2I character/outfit lock: `bench_flux2_klein_i2i_edit.png` preserves face, hair, leather coat, and violin while relocating the subject from a rainy cyan rooftop into a warm golden jazz club.
  - At `1024×576` T2I, produced a minor double-bow artifact on the violin (absent at `768×432`).
- **`Z-Image Turbo` (6B)**:
  - Best still-image photorealism and anatomy in this benchmark: `bench_z_image_turbo_1024x576.png` renders a single accurate violin bow, clean hand grips, bridge/strings/f-holes, and dramatic blue-hour cinema grading in **23.08s** at **3.0 GiB VRAM** and **12.7 GiB RAM**.
- **`LTX-Video 2B` (0.9.5)**:
  - Running `LTXVideoTransformer3DModel` with `mmgp`'s default `quantizeTransformer=True` (`quanto.qint8`) and `LTXConditionPipeline` produced noisy/collapsed frames. Switching to native **`LTXPipeline` / `LTXImageToVideoPipeline` in BF16** resolved it completely.
  - `bench_ltx2b_t2v_fast.mp4`: `temporal_delta_mean = 1.99`, `std = 0.30` — clean, coherent rain streaks and neon reflections in **12.75s**.
  - `bench_ltx2b_i2v_balanced.mp4`: `temporal_delta_mean = 2.04`, `std = 0.14` — smooth arm-raise and bow-playing motion with locked face and rooftop geometry in **62.01s**.
- **End-to-End Film Export (`samples/demo_music_video.mp4`)**:
  - Character portrait → 2 storyboard keyframes (`Mira`, locked face, bob hair, amber-trimmed black coat, violin) → 2 LTX I2V shots → `librosa` beat detection (`120.19 BPM`, 7 beats, 4 transitions) → crossfade + 2× Lanczos+unsharp upscale → `h264 1024×640 @ 24fps` + `aac 44100 Hz` (`3.67s`, `1.53 MB`) completed end-to-end in **1m 51s**.

---

## RAM & Multi-Model Reliability Optimizations (Before vs After)

During initial multi-model E2E testing, three real-world bugs surfaced and were fixed permanently:

1. **RAM Exhaustion Fix (`316 MiB` free + `24 GiB` swap → `39.5 GiB` min free)**:
   - Discarded `mmgp.offload.profile()` controller leaked pinned memory on model switch. Fixed by retaining `_vidstudio_offload` and calling `.unload_all()` + `.release()` on eviction (`backend/engines/memory.py`).
   - Changed default `pinnedMemory=False` (opt-in transformer-only via `VIDSTUDIO_PIN_TRANSFORMER=1`), enabled `extraModelsToQuantize=["text_encoder"]`, capped `perc_reserved_mem_max=0.25`, and lowered `MAX_RAM_CACHE_GIB` from `28.0` to `14.0`.
   - Eliminated `from_pipe()` calls on `mmgp`-hooked pipelines (which broke hooks and triggered duplicate-model OOM fallbacks); now loads `LTXImageToVideoPipeline` / `WanImageToVideoPipeline` directly by class override.
   - Result on `Z-Image Turbo` (6B, 32.9 GB raw): **13.0 GiB peak RSS**, **34.5 GiB min available RAM**.
   - Result on full multi-model E2E pipeline (`FLUX.2` → `LTX-Video` ×2 → FFmpeg): **39.5 GiB min available RAM**, **50 GiB available after exit**.
2. **`mmgp 3.8.2` × `diffusers 0.44+` `safe_open` Compatibility**:
   - `mmgp` replaces `safe_open` in `safetensors`, `accelerate.utils.modeling`, and `transformers.modeling_utils` without accepting the new `backend=` kwarg. Restored `_old_safe_open` across all three sites so switching models inside one server process works reliably.
3. **CUDA Default Device Leak Prevention**:
   - Evicting previous model + resetting `torch.set_default_device("cpu")` + wrapping `from_pretrained()` in `with torch.device("cpu"):` prevents loading collisions on 8 GB VRAM.

---

## Verified Model License & Territory Audit

| Model | Params / Disk | 8 GB Fit | License | Commercial Use | Territory / Revenue Restrictions |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`FLUX.2 [klein] 4B`** | 4B / 16.0 GB\* | Yes | Apache 2.0 | Yes | None |
| **`Z-Image Turbo`** | 6B / 32.9 GB | Yes | Apache 2.0 | Yes | None |
| **`Wan 2.2 TI2V-5B`** | 5B / 34.2 GB | Yes (resumable) | Apache 2.0 | Yes | None |
| **`Wan 2.1 T2V-1.3B`** | 1.3B / 28.9 GB | Yes (not installed) | Apache 2.0 | Yes | None |
| **`LTX-Video 2B (0.9.5)`** | 2B / 28.4 GB\* | Yes | LTX-Video Open Weights 0.X | Yes (review AUP) | Standard sanctions only |
| **`Qwen-Image`** | 20B / 57.7 GB | No (heavy GGUF only) | Apache 2.0 | Yes | None |
| **`Wan 2.2 T2V-A14B`** | 27B MoE / 126.2 GB | No | Apache 2.0 | Yes | None |
| **`LTX-2 19B`** | 19B / 314.3 GB | No | LTX-2 Community | Conditional | Paid license required at ≥ $10M annual revenue |
| **`MiniMax H3`** | 33.1B / 498.5 GB | No | MiniMax H3 Community | Conditional | **EXCLUDED: EU, UK, US, South Korea** + mandatory UI attribution |

*\*Diffusers component subdirectories only (`allow_patterns` avoids downloading duplicate single-file checkpoints).*

---

## Recommended Configurations by Production Task

| Task | Recommended Model | Preset | Why |
| :--- | :--- | :--- | :--- |
| Fast concept / previz image | `flux2-klein-4b` | `fast` (`768×432`, 4 steps) | **6.25s**, 3.1 GiB VRAM, clean anatomy, Apache 2.0 |
| Hero still / photorealism | `z-image-turbo` | `balanced` (`1024×576`, 9 steps) | Best detail & hand/object accuracy in **23.1s**, 3.0 GiB VRAM, Apache 2.0 |
| Image editing / scene swap | `flux2-klein-4b` | `balanced` (`1024×576`, 4 steps) | Native reference conditioning in **8.66s**, Apache 2.0 |
| Character turnaround / consistency | `flux2-klein-4b` | `balanced` | Locks face, hair, and outfit across storyboard shots |
| Fast video previz / beat cuts | `ltx-video-2b` | `fast` (`512×320 × 25f`, 16 steps) | **12.75s**, 2.8 GiB VRAM, smooth motion |
| Image-to-video shot animation | `ltx-video-2b` | `balanced` (`704×416 × 49f`, 25 steps) | Coherent 2s animation in **62s** (or `~18s` at `512×320 × 41f`) |
| Heavy cinematic hero shot (optional) | `wan22-ti2v-5b` | `fast` (`640×384 × 25f`) | Finish cached download (`8.1/34.2 GB` done) when higher motion weight is needed |
