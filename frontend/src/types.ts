export interface PresetConfig {
  name: string;
  label: string;
  description: string;
  width: number;
  height: number;
  steps: number;
  guidance_scale: number;
  num_frames: number;
  fps: number;
}

export interface ModelSpec {
  id: string;
  name: string;
  family: string;
  repo_id: string;
  pipeline_class: string;
  kind: 'image' | 'video';
  capabilities: string[];
  params_b: number;
  disk_gb: number;
  vram_min_gb: number;
  recommended_offload: string;
  quantize_default: boolean;
  dtype: string;
  license_id: string;
  license_summary: string;
  commercial_ok: boolean;
  territory_restrictions: string;
  supported_on_8gb: boolean;
  installed_default: boolean;
  strengths: string;
  limitations: string;
  presets: Record<string, PresetConfig>;
  best_for: string[];
}

export interface Telemetry {
  cpu_percent: number;
  ram_used_mib: number;
  ram_total_mib: number;
  ram_percent: number;
  disk_free_gib: number;
  gpu_util_percent: number;
  vram_used_mib: number;
  vram_total_mib: number;
  vram_percent: number;
  gpu_temp_c: number;
  gpu_power_w: number;
}

export interface HardwareProfile {
  os: string;
  cpu_model: string;
  cpu_cores_physical: number;
  cpu_cores_logical: number;
  ram_total_gib: number;
  ram_available_gib: number;
  disk_free_gib: number;
  gpu_available: boolean;
  gpu_name: string;
  gpu_vram_total_mib: number;
  gpu_vram_free_mib: number;
  gpu_compute_cap: string;
  gpu_driver: string;
  cuda_version: string;
  torch_version: string;
  supports_bf16: boolean;
  supports_native_fp8: boolean;
  recommended_profile: string;
  notes: string[];
}

export interface StylePreset {
  id: string;
  label: string;
  description: string;
  prompt: string;
}

export interface LoraFile {
  name: string;
  path: string;
  size_bytes: number;
}

export interface LyricSection {
  id: string;
  project_id: string;
  audio_track_id: string | null;
  title: string;
  lyrics_text: string;
  start_s: number;
  end_s: number;
  order_index: number;
  scene_id: string | null;
  created_at: number;
}

export interface Project {
  id: string;
  name: string;
  description: string;
  aspect_ratio: string;
  target_fps: number;
  style_prompt: string;
  style_preset?: string;
  created_at: number;
  updated_at: number;
}

export interface Asset {
  id: string;
  project_id: string | null;
  kind: 'image' | 'video' | 'export' | 'other';
  filename: string;
  rel_path: string;
  mime_type: string;
  width: number;
  height: number;
  duration_s: number;
  fps: number;
  num_frames: number;
  size_bytes: number;
  model_id: string;
  prompt: string;
  negative_prompt: string;
  seed: number | null;
  preset: string;
  tags: string[];
  params: Record<string, unknown>;
  metrics: Record<string, unknown>;
  created_at: number;
}

export interface CharacterRef {
  id: string;
  character_id: string;
  asset_id: string;
  label: string;
  rel_path?: string;
}

export interface Character {
  id: string;
  project_id: string | null;
  name: string;
  description: string;
  appearance_prompt: string;
  outfit_prompt: string;
  style_prompt: string;
  primary_asset_id: string | null;
  primary_asset?: Asset | null;
  refs?: CharacterRef[];
}

export interface Shot {
  id: string;
  project_id: string;
  scene_id: string;
  title: string;
  prompt: string;
  motion_prompt: string;
  negative_prompt: string;
  camera_control: string;
  duration_s: number;
  order_index: number;
  character_ids: string[];
  style_ref_asset_id: string | null;
  keyframe_asset_id: string | null;
  mid_frame_asset_id?: string | null;
  last_frame_asset_id: string | null;
  video_asset_id: string | null;
  start_s?: number;
  lyric_line?: string;
  lora_path?: string;
  lora_scale?: number;
  status: string;
  keyframe_asset?: Asset | null;
  mid_frame_asset?: Asset | null;
  last_frame_asset?: Asset | null;
  video_asset?: Asset | null;
  style_ref_asset?: Asset | null;
}

export interface Scene {
  id: string;
  project_id: string;
  title: string;
  description: string;
  order_index: number;
  shots: Shot[];
}

export interface Job {
  id: string;
  project_id: string | null;
  job_type: 'image' | 'video' | 'export';
  model_id: string;
  priority: number;
  status: 'queued' | 'running' | 'completed' | 'failed' | 'cancelled' | 'interrupted';
  progress: number;
  current_step: number;
  total_steps: number;
  stage: string;
  payload: Record<string, unknown>;
  result: Record<string, unknown>;
  error: string;
  retry_count: number;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
}

export interface AudioTrack {
  id: string;
  project_id: string | null;
  name: string;
  rel_path: string;
  duration_s: number;
  sample_rate: number;
  bpm: number;
  beats: number[];
  transitions: number[];
  waveform: number[];
  created_at: number;
}

export interface TimelineClip {
  id: string;
  project_id: string;
  shot_id: string | null;
  asset_id: string;
  track_index: number;
  start_s: number;
  duration_s: number;
  trim_start_s: number;
  label: string;
  asset?: Asset | null;
}

export interface ExportRecord {
  id: string;
  project_id: string | null;
  audio_track_id: string | null;
  rel_path: string;
  settings: Record<string, unknown>;
  status: string;
  size_bytes: number;
  duration_s: number;
  error: string;
  created_at: number;
  finished_at: number | null;
}

export interface BenchmarkRun {
  id: string;
  model_id: string;
  task: string;
  preset: string;
  kind: 'image' | 'video';
  status: string;
  sample_rel?: string;
  width?: number;
  height?: number;
  num_frames?: number;
  fps?: number;
  duration_s?: number;
  steps?: number;
  load_time_s?: number;
  gen_time_s?: number;
  sec_per_step?: number;
  peak_vram_mib?: number;
  peak_ram_mib?: number;
  error?: string;
  quality_check?: Record<string, unknown>;
}
