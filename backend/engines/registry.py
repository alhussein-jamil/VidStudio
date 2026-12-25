"""Model registry, verified licenses, presets, and task-based auto-recommendations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PresetConfig:
    name: str
    label: str
    description: str
    width: int
    height: int
    steps: int
    guidance_scale: float
    num_frames: int = 1
    fps: int = 24
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    family: str
    repo_id: str
    pipeline_class: str
    kind: str  # "image" | "video"
    capabilities: list[str]  # t2i, i2i, ref_edit, t2v, i2v, first_last
    params_b: float
    disk_gb: float
    vram_min_gb: float
    recommended_offload: str
    quantize_default: bool
    dtype: str  # "bfloat16" | "float16"
    license_id: str
    license_summary: str
    commercial_ok: bool
    territory_restrictions: str
    supported_on_8gb: bool
    installed_default: bool
    strengths: str
    limitations: str
    presets: dict[str, PresetConfig] = field(default_factory=dict)
    allow_patterns: list[str] | None = None
    ignore_patterns: list[str] | None = None
    best_for: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["presets"] = {k: v.to_dict() for k, v in self.presets.items()}
        return d


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "flux2-klein-4b": ModelSpec(
        id="flux2-klein-4b",
        name="FLUX.2 [klein] 4B",
        family="FLUX",
        repo_id="black-forest-labs/FLUX.2-klein-4B",
        pipeline_class="Flux2KleinPipeline",
        kind="image",
        capabilities=["t2i", "i2i", "ref_edit"],
        params_b=4.0,
        disk_gb=16.0,
        vram_min_gb=6.0,
        recommended_offload="HighRAM_LowVRAM",
        quantize_default=True,
        dtype="bfloat16",
        license_id="apache-2.0",
        license_summary="Apache 2.0 — unrestricted commercial and worldwide use.",
        commercial_ok=True,
        territory_restrictions="None",
        supported_on_8gb=True,
        installed_default=True,
        strengths="Ultra-fast 4-step distilled T2I + native multi-reference image editing and character consistency.",
        limitations="4B capacity can lag behind larger 12B–20B models on ultra-dense text layouts.",
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "text_encoder/*",
            "transformer/*",
            "vae/*",
        ],
        best_for=["image_edit", "character_consistency", "fast_keyframe", "storyboard_keyframe"],
        presets={
            "fast": PresetConfig(
                name="fast",
                label="Fast Preview",
                description="4-step 768x432 widescreen preview",
                width=768,
                height=432,
                steps=4,
                guidance_scale=1.0,
            ),
            "balanced": PresetConfig(
                name="balanced",
                label="Balanced",
                description="4-step 1024x576 cinematic frame",
                width=1024,
                height=576,
                steps=4,
                guidance_scale=1.0,
            ),
            "quality": PresetConfig(
                name="quality",
                label="Maximum Quality",
                description="6-step 1280x720 HD frame",
                width=1280,
                height=720,
                steps=6,
                guidance_scale=1.0,
            ),
        },
    ),
    "z-image-turbo": ModelSpec(
        id="z-image-turbo",
        name="Z-Image Turbo",
        family="Z-Image",
        repo_id="Tongyi-MAI/Z-Image-Turbo",
        pipeline_class="ZImagePipeline",
        kind="image",
        capabilities=["t2i"],
        params_b=6.0,
        disk_gb=32.9,
        vram_min_gb=7.0,
        recommended_offload="HighRAM_LowVRAM",
        quantize_default=True,
        dtype="bfloat16",
        license_id="apache-2.0",
        license_summary="Apache 2.0 — unrestricted commercial and worldwide use.",
        commercial_ok=True,
        territory_restrictions="None",
        supported_on_8gb=True,
        installed_default=True,
        strengths="6B single-stream DiT, 8–9 steps, exceptional photorealism and bilingual typography.",
        limitations="T2I only (no native reference-image editing in Turbo checkpoint).",
        best_for=["t2i_quality", "photorealism", "typography", "establishing_shot"],
        presets={
            "fast": PresetConfig(
                name="fast",
                label="Fast Preview",
                description="8-step 768x432 preview",
                width=768,
                height=432,
                steps=8,
                guidance_scale=0.0,
            ),
            "balanced": PresetConfig(
                name="balanced",
                label="Balanced",
                description="9-step 1024x576 cinematic frame",
                width=1024,
                height=576,
                steps=9,
                guidance_scale=0.0,
            ),
            "quality": PresetConfig(
                name="quality",
                label="Maximum Quality",
                description="12-step 1280x720 HD frame",
                width=1280,
                height=720,
                steps=12,
                guidance_scale=0.0,
            ),
        },
    ),
    "ltx-video-2b": ModelSpec(
        id="ltx-video-2b",
        name="LTX-Video 2B (0.9.5)",
        family="LTX-Video",
        repo_id="Lightricks/LTX-Video",
        pipeline_class="LTXPipeline",
        kind="video",
        capabilities=["t2v", "i2v", "first_last"],
        params_b=2.0,
        disk_gb=28.4,
        vram_min_gb=6.0,
        recommended_offload="HighRAM_LowVRAM",
        quantize_default=False,
        dtype="bfloat16",
        license_id="ltx-video-open-weights-0.x",
        license_summary="LTX-Video Open Weights License — royalty-free worldwide limited license; review AUP.",
        commercial_ok=True,
        territory_restrictions="Standard sanctions only",
        supported_on_8gb=True,
        installed_default=True,
        strengths="Fastest video generator on 8 GB VRAM; supports T2V, I2V, and First+Last Frame conditioning.",
        limitations="2B model can drift on complex faces/hands during fast camera motion.",
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "text_encoder/*",
            "transformer/*",
            "vae/*",
        ],
        best_for=["fast_video", "first_last_frame", "music_video_cuts", "previz"],
        presets={
            "fast": PresetConfig(
                name="fast",
                label="Fast Preview",
                description="25 frames @ 24fps (1.0s), 512x320, 16 steps",
                width=512,
                height=320,
                steps=16,
                guidance_scale=3.0,
                num_frames=25,
                fps=24,
            ),
            "balanced": PresetConfig(
                name="balanced",
                label="Balanced",
                description="49 frames @ 24fps (2.0s), 704x416, 25 steps",
                width=704,
                height=416,
                steps=25,
                guidance_scale=3.5,
                num_frames=49,
                fps=24,
            ),
            "quality": PresetConfig(
                name="quality",
                label="Maximum Quality",
                description="73 frames @ 24fps (3.0s), 768x448, 35 steps",
                width=768,
                height=448,
                steps=35,
                guidance_scale=3.5,
                num_frames=73,
                fps=24,
            ),
        },
    ),
    "wan22-ti2v-5b": ModelSpec(
        id="wan22-ti2v-5b",
        name="Wan 2.2 TI2V-5B",
        family="Wan",
        repo_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        pipeline_class="WanPipeline",
        kind="video",
        capabilities=["t2v", "i2v", "first_last"],
        params_b=5.0,
        disk_gb=34.2,
        vram_min_gb=7.5,
        recommended_offload="HighRAM_LowVRAM",
        quantize_default=True,
        dtype="bfloat16",
        license_id="apache-2.0",
        license_summary="Apache 2.0 — unrestricted commercial and worldwide use.",
        commercial_ok=True,
        territory_restrictions="None",
        supported_on_8gb=True,
        installed_default=True,
        strengths="Hybrid T2V + I2V with high-compression 3D VAE, First+Last Frame (`last_image`) conditioning, and strong anime/stylized motion physics.",
        limitations="Slower than LTX-Video 2B on 8 GB VRAM due to 5B DiT block offloading.",
        best_for=["anime_video", "hero_shot", "i2v_quality", "first_last_frame", "cinematic_motion"],
        presets={
            "fast": PresetConfig(
                name="fast",
                label="Fast Preview",
                description="25 frames @ 16fps (1.5s), 640x384, 16 steps",
                width=640,
                height=384,
                steps=16,
                guidance_scale=5.0,
                num_frames=25,
                fps=16,
            ),
            "balanced": PresetConfig(
                name="balanced",
                label="Balanced",
                description="49 frames @ 24fps (2.0s), 832x480, 28 steps",
                width=832,
                height=480,
                steps=28,
                guidance_scale=5.0,
                num_frames=49,
                fps=24,
            ),
            "quality": PresetConfig(
                name="quality",
                label="Maximum Quality",
                description="65 frames @ 24fps (2.7s), 832x480, 40 steps",
                width=832,
                height=480,
                steps=40,
                guidance_scale=5.0,
                num_frames=65,
                fps=24,
            ),
        },
    ),
    # --- Evaluated & Documented Models (not auto-installed due to VRAM/disk/license) ---
    "qwen-image": ModelSpec(
        id="qwen-image",
        name="Qwen-Image",
        family="Qwen",
        repo_id="Qwen/Qwen-Image",
        pipeline_class="QwenImagePipeline",
        kind="image",
        capabilities=["t2i"],
        params_b=20.0,
        disk_gb=57.7,
        vram_min_gb=12.0,
        recommended_offload="LowRAM_LowVRAM",
        quantize_default=True,
        dtype="bfloat16",
        license_id="apache-2.0",
        license_summary="Apache 2.0 — unrestricted commercial and worldwide use.",
        commercial_ok=True,
        territory_restrictions="None",
        supported_on_8gb=False,
        installed_default=False,
        strengths="Top-tier multilingual typography and complex semantic prompt following.",
        limitations="40.9 GB transformer + 16.6 GB VLM text encoder = 57.7 GB raw; impractical on 8 GB VRAM without heavy GGUF offloading.",
    ),
    "wan21-t2v-1.3b": ModelSpec(
        id="wan21-t2v-1.3b",
        name="Wan 2.1 T2V-1.3B",
        family="Wan",
        repo_id="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        pipeline_class="WanPipeline",
        kind="video",
        capabilities=["t2v"],
        params_b=1.3,
        disk_gb=28.9,
        vram_min_gb=5.5,
        recommended_offload="HighRAM_LowVRAM",
        quantize_default=False,
        dtype="bfloat16",
        license_id="apache-2.0",
        license_summary="Apache 2.0 — unrestricted commercial and worldwide use.",
        commercial_ok=True,
        territory_restrictions="None",
        supported_on_8gb=True,
        installed_default=False,
        strengths="Lightweight 1.3B T2V baseline with permissive Apache 2.0 license.",
        limitations="Superseded by Wan 2.2 TI2V-5B for quality and I2V, and includes a 22.7 GB FP32 UMT5 text encoder.",
    ),
    "wan22-t2v-a14b": ModelSpec(
        id="wan22-t2v-a14b",
        name="Wan 2.2 T2V-A14B (MoE)",
        family="Wan",
        repo_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        pipeline_class="WanPipeline",
        kind="video",
        capabilities=["t2v"],
        params_b=27.0,
        disk_gb=126.2,
        vram_min_gb=16.0,
        recommended_offload="LowRAM_LowVRAM",
        quantize_default=True,
        dtype="bfloat16",
        license_id="apache-2.0",
        license_summary="Apache 2.0 — unrestricted commercial and worldwide use.",
        commercial_ok=True,
        territory_restrictions="None",
        supported_on_8gb=False,
        installed_default=False,
        strengths="High-noise/low-noise MoE experts deliver flagship cinematic motion.",
        limitations="126.2 GB raw download (two 57.2 GB transformers); exceeds practical 8 GB laptop VRAM/latency budget.",
    ),
    "ltx-2-19b": ModelSpec(
        id="ltx-2-19b",
        name="LTX-2 19B",
        family="LTX-Video",
        repo_id="Lightricks/LTX-2",
        pipeline_class="LTX2Pipeline",
        kind="video",
        capabilities=["t2v", "i2v"],
        params_b=19.0,
        disk_gb=314.3,
        vram_min_gb=16.0,
        recommended_offload="LowRAM_LowVRAM",
        quantize_default=True,
        dtype="bfloat16",
        license_id="ltx-2-community-license",
        license_summary="LTX-2 Community License — free under $10M annual revenue; paid commercial license required at ≥ $10M.",
        commercial_ok=True,
        territory_restrictions="Sanctioned regions excluded; $10M revenue cap for free commercial use",
        supported_on_8gb=False,
        installed_default=False,
        strengths="Native audio-video joint generation with spatial/temporal latent upsamplers.",
        limitations="314 GB repo (37.8 GB transformer, 100.4 GB text encoder); exceeds 8 GB VRAM even with FP8.",
    ),
    "minimax-h3": ModelSpec(
        id="minimax-h3",
        name="MiniMax H3 (Hailuo 3.0)",
        family="MiniMax",
        repo_id="MiniMaxAI/MiniMax-H3",
        pipeline_class="MiniMaxH3ModularPipeline",
        kind="video",
        capabilities=["t2v", "i2v", "first_last", "ref2v"],
        params_b=33.1,
        disk_gb=498.5,
        vram_min_gb=24.0,
        recommended_offload="LowRAM_LowVRAM",
        quantize_default=True,
        dtype="bfloat16",
        license_id="minimax-h3-community-license",
        license_summary="MiniMax H3 Community License — requires prominent UI attribution and excludes EU/UK/US/South Korea.",
        commercial_ok=False,
        territory_restrictions="EXCLUDED: European Union, United Kingdom, United States, Republic of Korea",
        supported_on_8gb=False,
        installed_default=False,
        strengths="Flagship 33B omni-modal video+audio transformer with multi-reference consistency.",
        limitations="498.5 GB repo (66.3 GB transformer + 66.7 GB text encoder) — OOM on 8 GB VRAM, plus territorial license exclusion in EU/US/UK/KR.",
    ),
}

STYLE_PRESETS: dict[str, dict[str, str]] = {
    "none": {
        "id": "none",
        "label": "Custom / No Preset",
        "description": "Use your own style prompt only",
        "prompt": "",
    },
    "anime_film": {
        "id": "anime_film",
        "label": "Anime Film (Modern)",
        "description": "High-budget theatrical anime, luminous lighting, crisp cel shading",
        "prompt": "high-budget theatrical anime film still, Makoto Shinkai and CoMix Wave inspired lighting, crisp cel shading, expressive detailed eyes, lush painted skies, cinematic composition",
    },
    "anime_cel": {
        "id": "anime_cel",
        "label": "90s Cel Anime",
        "description": "Classic hand-drawn cel animation with soft halation",
        "prompt": "classic 1990s hand-drawn cel anime frame, rich ink linework, subtle film grain, warm soft halation, authentic painted matte background",
    },
    "ghibli_painterly": {
        "id": "ghibli_painterly",
        "label": "Painterly Anime",
        "description": "Warm watercolor & gouache hand-painted look",
        "prompt": "painterly hand-drawn animated film still, watercolor and gouache background textures, soft organic lighting, warm storybook palette, expressive character animation",
    },
    "cinematic_live": {
        "id": "cinematic_live",
        "label": "Cinematic Live-Action",
        "description": "35mm anamorphic film realism",
        "prompt": "cinematic 35mm anamorphic live-action film still, natural film grain, shallow depth of field, moody volumetric lighting, rich color grading",
    },
    "cyberpunk_noir": {
        "id": "cyberpunk_noir",
        "label": "Stylized Sci-Fi Noir",
        "description": "Neon-lit rain-soaked stylized atmosphere",
        "prompt": "stylized sci-fi noir frame, dramatic cyan and amber neon reflections, rain-soaked atmosphere, high-contrast rim lighting, cinematic depth",
    },
    "3d_stylized": {
        "id": "3d_stylized",
        "label": "Stylized 3D Animation",
        "description": "Painterly 3D animated feature shaders",
        "prompt": "stylized 3D animated feature film frame, painterly surface textures, dramatic studio rim lighting, expressive stylized proportions, rich color palette",
    },
}

TASK_RECOMMENDATIONS: dict[str, dict[str, Any]] = {
    "t2i_fast": {
        "model_id": "flux2-klein-4b",
        "preset": "fast",
        "reason": "4-step distilled Apache 2.0 model — fastest image turnaround on RTX 3070 Ti.",
    },
    "t2i_quality": {
        "model_id": "z-image-turbo",
        "preset": "balanced",
        "reason": "6B single-stream DiT delivers best photorealism and typography under Apache 2.0.",
    },
    "image_edit": {
        "model_id": "flux2-klein-4b",
        "preset": "balanced",
        "reason": "Only installed Apache 2.0 model with native reference-image editing.",
    },
    "character_consistency": {
        "model_id": "flux2-klein-4b",
        "preset": "balanced",
        "reason": "Multi-reference conditioning locks face, outfit, and style across shots.",
    },
    "storyboard_keyframe": {
        "model_id": "flux2-klein-4b",
        "preset": "balanced",
        "reason": "Fast iteration with optional character reference conditioning.",
    },
    "t2v_fast": {
        "model_id": "ltx-video-2b",
        "preset": "fast",
        "reason": "Lowest latency video model on 8 GB VRAM for rapid previz and beat-cut tests.",
    },
    "t2v_quality": {
        "model_id": "wan22-ti2v-5b",
        "preset": "balanced",
        "reason": "5B high-compression 3D VAE produces superior motion physics under Apache 2.0.",
    },
    "i2v_quality": {
        "model_id": "wan22-ti2v-5b",
        "preset": "balanced",
        "reason": "Strongest temporal coherence when animating keyframes into hero shots.",
    },
    "anime_keyframe": {
        "model_id": "flux2-klein-4b",
        "preset": "balanced",
        "reason": "Multi-photo reference conditioning locks character identity into anime keyframes.",
    },
    "anime_environment": {
        "model_id": "z-image-turbo",
        "preset": "balanced",
        "reason": "6B DiT excels at lush anime backgrounds, atmospheric skies, and luminous lighting.",
    },
    "anime_video": {
        "model_id": "wan22-ti2v-5b",
        "preset": "fast",
        "reason": "Best open-weight anime motion physics and FLF2V under Apache 2.0.",
    },
    "first_last_frame": {
        "model_id": "wan22-ti2v-5b",
        "preset": "balanced",
        "reason": "Strongest temporal coherence with last_image conditioning; ltx-video-2b also supports FLF2V via LTXConditionPipeline for fast previz.",
    },
    "music_video_cuts": {
        "model_id": "ltx-video-2b",
        "preset": "balanced",
        "reason": "Ideal balance of speed and first/last conditioning for multi-shot beat-synced edits.",
    },
}


def get_model_spec(model_id: str) -> ModelSpec:
    if model_id not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model id: {model_id}")
    return MODEL_REGISTRY[model_id]


def list_models(kind: str | None = None, supported_only: bool = False) -> list[dict[str, Any]]:
    out = []
    for spec in MODEL_REGISTRY.values():
        if kind and spec.kind != kind:
            continue
        if supported_only and not spec.supported_on_8gb:
            continue
        out.append(spec.to_dict())
    return out


def recommend_model(task: str) -> dict[str, Any]:
    return TASK_RECOMMENDATIONS.get(task, TASK_RECOMMENDATIONS["t2i_fast"])
