import { useEffect, useState } from 'react';
import { ChevronDown, ChevronUp, Clapperboard, Film, X } from 'lucide-react';
import { api } from '../api';
import { PresetBar } from '../components/PresetBar';
import type { Asset, Job, LoraFile, ModelSpec, Project } from '../types';

interface Props {
  projectId: string;
  currentProject: Project | null;
  models: ModelSpec[];
  assets: Asset[];
  jobs: Job[];
  loras: LoraFile[];
  initialFirstFrameId: string | null;
  onClearInitial: () => void;
  notify: (msg: string, tone?: 'info' | 'success' | 'error') => void;
  onQueued: () => void;
}

const CAMERA_PRESETS = [
  'slow dolly-in',
  'smooth pan left to right',
  'handheld cinema tracking',
  'low-angle hero crane up',
  'aerial drone push forward',
  'subtle breathing static shot',
];

export function VideoPlayground({
  projectId,
  currentProject,
  models,
  assets,
  jobs,
  loras,
  initialFirstFrameId,
  onClearInitial,
  notify,
  onQueued,
}: Props) {
  const videoModels = models.filter((m) => m.kind === 'video' && m.supported_on_8gb && m.installed_default);
  const [modelId, setModelId] = useState(videoModels[0]?.id || 'ltx-video-2b');
  const [preset, setPreset] = useState('fast');
  const [prompt, setPrompt] = useState('');
  const [negPrompt, setNegPrompt] = useState('worst quality, inconsistent motion, blurry, jittery, distorted');
  const [applyProjectStyle, setApplyProjectStyle] = useState(Boolean(currentProject?.style_prompt));
  const [firstFrameId, setFirstFrameId] = useState<string | null>(initialFirstFrameId);
  const [lastFrameId, setLastFrameId] = useState<string | null>(null);
  const [showAdv, setShowAdv] = useState(false);
  const [width, setWidth] = useState<number | ''>('');
  const [height, setHeight] = useState<number | ''>('');
  const [numFrames, setNumFrames] = useState<number | ''>('');
  const [fps, setFps] = useState<number | ''>('');
  const [steps, setSteps] = useState<number | ''>('');
  const [cfg, setCfg] = useState<number | ''>('');
  const [seed, setSeed] = useState(-1);
  const [loraPath, setLoraPath] = useState('');
  const [loraScale, setLoraScale] = useState(0.8);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (initialFirstFrameId) {
      setFirstFrameId(initialFirstFrameId);
      onClearInitial();
    }
  }, [initialFirstFrameId, onClearInitial]);

  useEffect(() => {
    setApplyProjectStyle(Boolean(currentProject?.style_prompt));
  }, [currentProject?.id, currentProject?.style_prompt]);

  const spec = videoModels.find((m) => m.id === modelId);
  const supportsFirstLast = Boolean(spec?.capabilities.includes('first_last'));
  const presetCfg = spec?.presets[preset];
  const images = assets.filter((a) => a.kind === 'image');
  const videos = assets.filter((a) => a.kind === 'video').slice(0, 8);
  const activeJob = jobs.find((j) => j.job_type === 'video' && (j.status === 'running' || j.status === 'queued'));

  const handleGenerate = async () => {
    setError('');
    setSubmitting(true);
    const finalPrompt =
      applyProjectStyle && currentProject?.style_prompt
        ? [currentProject.style_prompt, prompt.trim()].filter(Boolean).join(', ')
        : prompt.trim();
    try {
      await api.post('/generate/video', {
        project_id: projectId,
        model_id: modelId,
        preset,
        prompt: finalPrompt,
        negative_prompt: negPrompt,
        width: width === '' ? null : Number(width),
        height: height === '' ? null : Number(height),
        num_frames: numFrames === '' ? null : Number(numFrames),
        fps: fps === '' ? null : Number(fps),
        steps: steps === '' ? null : Number(steps),
        guidance_scale: cfg === '' ? null : Number(cfg),
        seed: Number(seed),
        first_frame_asset_id: firstFrameId,
        last_frame_asset_id: supportsFirstLast ? lastFrameId : null,
        lora_path: loraPath || undefined,
        lora_scale: loraPath ? loraScale : undefined,
      });
      notify(`Queued video generation (${modelId})`, 'info');
      onQueued();
    } catch (e) {
      const msg = String(e);
      setError(msg);
      notify(`Failed to queue video: ${msg}`, 'error');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      <div className="lg:col-span-5 space-y-4">
        <div className="studio-panel p-4 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-zinc-100">Video Playground</h2>
            <span className="text-[11px] rounded-full bg-sky-500/10 text-sky-300 border border-sky-500/30 px-2 py-0.5">
              {firstFrameId && lastFrameId && supportsFirstLast
                ? 'First + Last'
                : firstFrameId
                  ? 'Image-to-Video'
                  : 'Text-to-Video'}
            </span>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs text-zinc-400">Video Model</label>
            <select className="studio-input w-full" value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {videoModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.license_id}) — {m.capabilities.join(', ')}
                </option>
              ))}
            </select>
            {spec && <p className="text-[11px] text-zinc-500">{spec.strengths}</p>}
          </div>

          <div className="space-y-1.5">
            <label className="text-xs text-zinc-400">Quality Preset</label>
            <PresetBar value={preset} onChange={setPreset} presets={spec?.presets} />
          </div>

          <div className="space-y-1.5">
            <label className="text-xs text-zinc-400">Motion & Scene Prompt</label>
            <textarea
              className="studio-input w-full min-h-[88px] resize-y"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Describe subject motion, camera movement, lighting, and atmosphere..."
            />
            {currentProject?.style_prompt && (
              <label className="flex items-center gap-2 text-xs text-zinc-300 pt-0.5 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={applyProjectStyle}
                  onChange={(e) => setApplyProjectStyle(e.target.checked)}
                  className="accent-amber-500"
                />
                <span>Apply Project Style</span>
                <span className="text-[11px] text-zinc-500 truncate max-w-[220px]">
                  ({currentProject.style_prompt})
                </span>
              </label>
            )}
            <div className="flex flex-wrap gap-1 pt-0.5">
              {CAMERA_PRESETS.map((cp) => (
                <button
                  key={cp}
                  type="button"
                  onClick={() => setPrompt((p) => (p.includes(cp) ? p : p.trim() ? `${p}, ${cp}` : cp))}
                  className="text-[10px] rounded border border-zinc-800 bg-zinc-900 px-2 py-0.5 text-zinc-400 hover:text-amber-200 hover:border-amber-500/40 cursor-pointer"
                >
                  + {cp}
                </button>
              ))}
            </div>
          </div>

          {/* First / Last Frame Conditioning */}
          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1.5">
              <label className="text-xs text-zinc-400">First Frame (I2V)</label>
              <select
                className="studio-input w-full text-xs"
                value={firstFrameId || ''}
                onChange={(e) => setFirstFrameId(e.target.value || null)}
              >
                <option value="">None (T2V)</option>
                {images.map((im) => (
                  <option key={im.id} value={im.id}>
                    {im.filename}
                  </option>
                ))}
              </select>
              {firstFrameId && (
                <div className="relative aspect-video rounded overflow-hidden border border-zinc-700">
                  <img src={api.assetUrl(firstFrameId)} alt="first" className="h-full w-full object-cover" />
                  <button
                    type="button"
                    onClick={() => setFirstFrameId(null)}
                    className="absolute top-1 right-1 rounded-full bg-black/70 p-0.5 text-white cursor-pointer"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              )}
            </div>

            <div className="space-y-1.5">
              <label className="text-xs text-zinc-400">
                Last Frame {!supportsFirstLast && '(unsupported by model)'}
              </label>
              <select
                className="studio-input w-full text-xs"
                value={lastFrameId || ''}
                disabled={!supportsFirstLast}
                onChange={(e) => setLastFrameId(e.target.value || null)}
              >
                <option value="">None</option>
                {images.map((im) => (
                  <option key={im.id} value={im.id}>
                    {im.filename}
                  </option>
                ))}
              </select>
              {lastFrameId && supportsFirstLast && (
                <div className="relative aspect-video rounded overflow-hidden border border-zinc-700">
                  <img src={api.assetUrl(lastFrameId)} alt="last" className="h-full w-full object-cover" />
                  <button
                    type="button"
                    onClick={() => setLastFrameId(null)}
                    className="absolute top-1 right-1 rounded-full bg-black/70 p-0.5 text-white cursor-pointer"
                  >
                    <X className="h-3 w-3" />
                  </button>
                </div>
              )}
            </div>
          </div>

          <button
            type="button"
            onClick={() => setShowAdv((v) => !v)}
            className="flex w-full items-center justify-between text-xs text-zinc-400 hover:text-zinc-200 py-1 cursor-pointer"
          >
            <span>Advanced Parameters</span>
            {showAdv ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
          </button>

          {showAdv && (
            <div className="grid grid-cols-2 gap-2.5 pt-1 border-t border-zinc-800/80">
              <div>
                <label className="text-[11px] text-zinc-500">Width ({presetCfg?.width})</label>
                <input
                  className="studio-input w-full mt-1"
                  type="number"
                  step={32}
                  value={width}
                  onChange={(e) => setWidth(e.target.value ? Number(e.target.value) : '')}
                  placeholder={String(presetCfg?.width || 512)}
                />
              </div>
              <div>
                <label className="text-[11px] text-zinc-500">Height ({presetCfg?.height})</label>
                <input
                  className="studio-input w-full mt-1"
                  type="number"
                  step={32}
                  value={height}
                  onChange={(e) => setHeight(e.target.value ? Number(e.target.value) : '')}
                  placeholder={String(presetCfg?.height || 320)}
                />
              </div>
              <div>
                <label className="text-[11px] text-zinc-500">Frames ({presetCfg?.num_frames})</label>
                <input
                  className="studio-input w-full mt-1"
                  type="number"
                  step={8}
                  value={numFrames}
                  onChange={(e) => setNumFrames(e.target.value ? Number(e.target.value) : '')}
                  placeholder={String(presetCfg?.num_frames || 25)}
                />
              </div>
              <div>
                <label className="text-[11px] text-zinc-500">FPS ({presetCfg?.fps})</label>
                <input
                  className="studio-input w-full mt-1"
                  type="number"
                  value={fps}
                  onChange={(e) => setFps(e.target.value ? Number(e.target.value) : '')}
                  placeholder={String(presetCfg?.fps || 24)}
                />
              </div>
              <div>
                <label className="text-[11px] text-zinc-500">Steps ({presetCfg?.steps})</label>
                <input
                  className="studio-input w-full mt-1"
                  type="number"
                  value={steps}
                  onChange={(e) => setSteps(e.target.value ? Number(e.target.value) : '')}
                  placeholder={String(presetCfg?.steps || 16)}
                />
              </div>
              <div>
                <label className="text-[11px] text-zinc-500">CFG ({presetCfg?.guidance_scale})</label>
                <input
                  className="studio-input w-full mt-1"
                  type="number"
                  step={0.5}
                  value={cfg}
                  onChange={(e) => setCfg(e.target.value ? Number(e.target.value) : '')}
                  placeholder={String(presetCfg?.guidance_scale ?? 3.5)}
                />
              </div>
              <div>
                <label className="text-[11px] text-zinc-500">Seed (-1 random)</label>
                <input
                  className="studio-input w-full mt-1"
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value))}
                />
              </div>

              {/* Optional LoRA */}
              <div className="col-span-2 pt-2 border-t border-zinc-800/60 space-y-2">
                <label className="text-[11px] text-zinc-400">Optional LoRA</label>
                <select
                  className="studio-input w-full text-xs"
                  value={loraPath}
                  onChange={(e) => setLoraPath(e.target.value)}
                >
                  <option value="">None</option>
                  {loras.map((l) => (
                    <option key={l.path} value={l.path}>
                      {l.name}
                    </option>
                  ))}
                </select>
                {loraPath && (
                  <div className="flex items-center gap-2 text-[11px] text-zinc-400">
                    <span className="shrink-0">Scale</span>
                    <input
                      type="range"
                      min={0}
                      max={1.5}
                      step={0.05}
                      value={loraScale}
                      onChange={(e) => setLoraScale(Number(e.target.value))}
                      className="flex-1 accent-amber-500"
                    />
                    <span className="font-mono w-9 text-right">{loraScale.toFixed(2)}</span>
                  </div>
                )}
              </div>

              <div className="col-span-2">
                <label className="text-[11px] text-zinc-500">Negative Prompt</label>
                <input
                  className="studio-input w-full mt-1"
                  value={negPrompt}
                  onChange={(e) => setNegPrompt(e.target.value)}
                />
              </div>
            </div>
          )}

          {error && (
            <p className="text-xs text-rose-400 bg-rose-500/10 border border-rose-500/30 rounded-md p-2">{error}</p>
          )}

          <button type="button" onClick={handleGenerate} disabled={submitting || !prompt.trim()} className="btn-primary w-full">
            <Clapperboard className="h-4 w-4" />
            {submitting ? 'Queuing...' : 'Generate Video'}
          </button>

          {activeJob && (
            <div className="rounded-lg border border-sky-500/30 bg-sky-500/5 p-3 space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-sky-200 font-medium">{activeJob.stage}</span>
                <span className="text-zinc-400">
                  {activeJob.current_step}/{activeJob.total_steps} ({Math.round(activeJob.progress * 100)}%)
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-zinc-800 overflow-hidden">
                <div
                  className="h-full bg-sky-400 transition-all"
                  style={{ width: `${Math.max(4, activeJob.progress * 100)}%` }}
                />
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="lg:col-span-7">
        <div className="studio-panel p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-zinc-200">Generated Video Clips</h3>
            <span className="text-xs text-zinc-500">{videos.length} shown</span>
          </div>
          {videos.length === 0 ? (
            <div className="flex flex-col items-center justify-center h-72 rounded-lg border border-dashed border-zinc-800 text-zinc-500 gap-2">
              <Film className="h-8 w-8 opacity-40" />
              <p className="text-sm">No video clips yet. Generate your first shot on the left.</p>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {videos.map((vid) => (
                <div key={vid.id} className="rounded-lg overflow-hidden border border-zinc-800 bg-zinc-900/70">
                  <video src={api.assetUrl(vid.id)} controls loop muted className="w-full aspect-video bg-black" />
                  <div className="p-2.5 space-y-1">
                    <p className="text-xs text-zinc-300 truncate">{vid.prompt || vid.filename}</p>
                    <div className="flex items-center justify-between text-[10px] text-zinc-500">
                      <span>{vid.model_id}</span>
                      <span>
                        {vid.width}x{vid.height} · {vid.duration_s.toFixed(1)}s · {vid.fps}fps
                      </span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
