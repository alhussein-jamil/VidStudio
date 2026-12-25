import { useEffect, useState } from 'react';
import { ChevronDown, ChevronUp, Film, ImagePlus, Sparkles, Upload, X } from 'lucide-react';
import { api } from '../api';
import { PresetBar } from '../components/PresetBar';
import type { Asset, Character, Job, LoraFile, ModelSpec, Project } from '../types';

interface Props {
  projectId: string;
  currentProject: Project | null;
  models: ModelSpec[];
  assets: Asset[];
  characters: Character[];
  jobs: Job[];
  loras: LoraFile[];
  notify: (msg: string, tone?: 'info' | 'success' | 'error') => void;
  onQueued: () => void;
  onSendToVideo: (assetId: string) => void;
}

export function ImagePlayground({
  projectId,
  currentProject,
  models,
  assets,
  characters,
  jobs,
  loras,
  notify,
  onQueued,
  onSendToVideo,
}: Props) {
  const imageModels = models.filter((m) => m.kind === 'image' && m.supported_on_8gb);
  const [modelId, setModelId] = useState(imageModels[0]?.id || 'flux2-klein-4b');
  const [preset, setPreset] = useState('balanced');
  const [prompt, setPrompt] = useState('');
  const [negPrompt, setNegPrompt] = useState('blurry, low quality, deformed hands, watermark');
  const [applyProjectStyle, setApplyProjectStyle] = useState(Boolean(currentProject?.style_prompt));
  const [refIds, setRefIds] = useState<string[]>([]);
  const [selectedCharIds, setSelectedCharIds] = useState<string[]>([]);
  const [showAdv, setShowAdv] = useState(false);
  const [width, setWidth] = useState<number | ''>('');
  const [height, setHeight] = useState<number | ''>('');
  const [steps, setSteps] = useState<number | ''>('');
  const [cfg, setCfg] = useState<number | ''>('');
  const [seed, setSeed] = useState(-1);
  const [strength, setStrength] = useState(0.75);
  const [loraPath, setLoraPath] = useState('');
  const [loraScale, setLoraScale] = useState(0.8);
  const [uploadingLora, setUploadingLora] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  const spec = imageModels.find((m) => m.id === modelId);
  const presetCfg = spec?.presets[preset];
  const recentImages = assets.filter((a) => a.kind === 'image').slice(0, 12);
  const activeJob = jobs.find((j) => j.job_type === 'image' && (j.status === 'running' || j.status === 'queued'));

  useEffect(() => {
    if (imageModels.length && !imageModels.some((m) => m.id === modelId)) {
      setModelId(imageModels[0].id);
    }
  }, [imageModels, modelId]);

  useEffect(() => {
    setApplyProjectStyle(Boolean(currentProject?.style_prompt));
  }, [currentProject?.id, currentProject?.style_prompt]);

  const handleUploadRef = async (file: File) => {
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('project_id', projectId);
      const created = await api.upload<Asset>('/assets/upload', fd);
      setRefIds((prev) => [...prev, created.id]);
      notify('Uploaded reference image', 'success');
      onQueued();
    } catch (e) {
      notify(`Reference upload failed: ${String(e)}`, 'error');
    }
  };

  const handleUploadLora = async (file: File | undefined) => {
    if (!file) return;
    setUploadingLora(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      const uploaded = await api.loraUpload(fd);
      setLoraPath(uploaded.path);
      notify(`Uploaded LoRA "${uploaded.name}"`, 'success');
      onQueued();
    } catch (e) {
      notify(`LoRA upload failed: ${String(e)}`, 'error');
    } finally {
      setUploadingLora(false);
    }
  };

  const handleGenerate = async () => {
    setError('');
    setSubmitting(true);
    const finalPrompt =
      applyProjectStyle && currentProject?.style_prompt
        ? [currentProject.style_prompt, prompt.trim()].filter(Boolean).join(', ')
        : prompt.trim();
    try {
      await api.post('/generate/image', {
        project_id: projectId,
        model_id: modelId,
        preset,
        prompt: finalPrompt,
        negative_prompt: negPrompt,
        width: width === '' ? null : Number(width),
        height: height === '' ? null : Number(height),
        steps: steps === '' ? null : Number(steps),
        guidance_scale: cfg === '' ? null : Number(cfg),
        seed: Number(seed),
        reference_asset_ids: refIds,
        character_ids: selectedCharIds,
        strength,
        lora_path: loraPath || undefined,
        lora_scale: loraPath ? loraScale : undefined,
      });
      notify(`Queued image generation (${modelId})`, 'info');
      onQueued();
    } catch (e) {
      const msg = String(e);
      setError(msg);
      notify(`Failed to queue image: ${msg}`, 'error');
    } finally {
      setSubmitting(false);
    }
  };

  const recommendedForRef = refIds.length > 0 || selectedCharIds.length > 0;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      <div className="lg:col-span-5 space-y-4">
        <div className="studio-panel p-4 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-zinc-100">Image Generation & Editing</h2>
            <span className="text-[11px] rounded-full bg-emerald-500/10 text-emerald-300 border border-emerald-500/30 px-2 py-0.5">
              {recommendedForRef ? 'Auto: FLUX.2 Klein (I2I Edit)' : 'Local 8GB Optimized'}
            </span>
          </div>

          <div className="space-y-1.5">
            <label className="text-xs text-zinc-400">Model</label>
            <select className="studio-input w-full" value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {imageModels.map((m) => (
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
            <label className="text-xs text-zinc-400">Prompt</label>
            <textarea
              className="studio-input w-full min-h-[96px] resize-y"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Describe the scene, subject, framing, lighting, and mood..."
            />
            {currentProject?.style_prompt && (
              <label className="flex items-center gap-2 text-xs text-zinc-300 pt-1 cursor-pointer select-none">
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
          </div>

          {/* Reference images & character consistency */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <label className="text-xs text-zinc-400">Reference Images (I2I / Style / Identity)</label>
              <label className="btn-ghost text-xs py-1 px-2 cursor-pointer">
                <Upload className="h-3.5 w-3.5" />
                Upload
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => e.target.files?.[0] && handleUploadRef(e.target.files[0])}
                />
              </label>
            </div>
            {refIds.length > 0 && (
              <div className="flex flex-wrap gap-2">
                {refIds.map((id) => (
                  <div key={id} className="relative h-14 w-20 rounded-md overflow-hidden border border-zinc-700">
                    <img src={api.assetUrl(id)} alt="ref" className="h-full w-full object-cover" />
                    <button
                      type="button"
                      onClick={() => setRefIds((prev) => prev.filter((x) => x !== id))}
                      className="absolute top-0.5 right-0.5 rounded-full bg-black/70 p-0.5 text-white cursor-pointer"
                    >
                      <X className="h-3 w-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}
            {characters.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {characters.map((ch) => {
                  const active = selectedCharIds.includes(ch.id);
                  return (
                    <button
                      key={ch.id}
                      type="button"
                      onClick={() =>
                        setSelectedCharIds((prev) =>
                          active ? prev.filter((x) => x !== ch.id) : [...prev, ch.id]
                        )
                      }
                      className={`text-xs rounded-full px-2.5 py-1 border cursor-pointer ${
                        active
                          ? 'bg-amber-500/20 border-amber-500/60 text-amber-200'
                          : 'bg-zinc-900 border-zinc-800 text-zinc-400 hover:border-zinc-700'
                      }`}
                    >
                      {ch.name}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Collapsible Advanced */}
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
                  step={16}
                  value={width}
                  onChange={(e) => setWidth(e.target.value ? Number(e.target.value) : '')}
                  placeholder={String(presetCfg?.width || 1024)}
                />
              </div>
              <div>
                <label className="text-[11px] text-zinc-500">Height ({presetCfg?.height})</label>
                <input
                  className="studio-input w-full mt-1"
                  type="number"
                  step={16}
                  value={height}
                  onChange={(e) => setHeight(e.target.value ? Number(e.target.value) : '')}
                  placeholder={String(presetCfg?.height || 576)}
                />
              </div>
              <div>
                <label className="text-[11px] text-zinc-500">Steps ({presetCfg?.steps})</label>
                <input
                  className="studio-input w-full mt-1"
                  type="number"
                  min={1}
                  max={50}
                  value={steps}
                  onChange={(e) => setSteps(e.target.value ? Number(e.target.value) : '')}
                  placeholder={String(presetCfg?.steps || 4)}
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
                  placeholder={String(presetCfg?.guidance_scale ?? 1.0)}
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
              <div>
                <label className="text-[11px] text-zinc-500">Edit Strength</label>
                <input
                  className="studio-input w-full mt-1"
                  type="number"
                  step={0.05}
                  min={0.1}
                  max={1.0}
                  value={strength}
                  onChange={(e) => setStrength(Number(e.target.value))}
                />
              </div>

              {/* Optional LoRA */}
              <div className="col-span-2 pt-2 border-t border-zinc-800/60 space-y-2">
                <div className="flex items-center justify-between">
                  <label className="text-[11px] text-zinc-400">Optional LoRA (.safetensors)</label>
                  <label className="btn-ghost text-[11px] py-1 px-2 cursor-pointer">
                    <Upload className="h-3 w-3" />
                    {uploadingLora ? 'Uploading...' : 'Upload .safetensors'}
                    <input
                      type="file"
                      accept=".safetensors"
                      className="hidden"
                      onChange={(e) => {
                        handleUploadLora(e.target.files?.[0]);
                        e.target.value = '';
                      }}
                    />
                  </label>
                </div>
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
            <Sparkles className="h-4 w-4" />
            {submitting ? 'Queuing...' : 'Generate Image'}
          </button>

          {activeJob && (
            <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 p-3 space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-amber-200 font-medium">{activeJob.stage}</span>
                <span className="text-zinc-400">
                  {activeJob.current_step}/{activeJob.total_steps} ({Math.round(activeJob.progress * 100)}%)
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-zinc-800 overflow-hidden">
                <div
                  className="h-full bg-amber-500 transition-all"
                  style={{ width: `${Math.max(5, activeJob.progress * 100)}%` }}
                />
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Right panel: recent generated images */}
      <div className="lg:col-span-7 space-y-4">
        <div className="studio-panel p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-zinc-200">Recent Images</h3>
            <span className="text-xs text-zinc-500">{recentImages.length} shown</span>
          </div>
          {recentImages.length === 0 ? (
            <div className="flex flex-col items-center justify-center h-72 rounded-lg border border-dashed border-zinc-800 text-zinc-500 gap-2">
              <ImagePlus className="h-8 w-8 opacity-40" />
              <p className="text-sm">No images generated yet. Enter a prompt and hit Generate.</p>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {recentImages.map((img) => (
                <div key={img.id} className="group rounded-lg overflow-hidden border border-zinc-800 bg-zinc-900/70">
                  <div className="aspect-video bg-black relative overflow-hidden">
                    <img src={api.assetUrl(img.id)} alt={img.prompt} className="h-full w-full object-cover" />
                    <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/85 to-transparent p-2 flex items-center justify-end gap-1.5 opacity-0 group-hover:opacity-100 transition">
                      <button
                        type="button"
                        onClick={() => setRefIds((prev) => (prev.includes(img.id) ? prev : [...prev, img.id]))}
                        className="rounded bg-zinc-900/90 border border-zinc-700 px-2 py-1 text-[11px] text-zinc-100 hover:border-amber-500 cursor-pointer"
                      >
                        Use Ref
                      </button>
                      <button
                        type="button"
                        onClick={() => onSendToVideo(img.id)}
                        className="inline-flex items-center gap-1 rounded bg-amber-500 px-2 py-1 text-[11px] font-semibold text-zinc-950 cursor-pointer"
                      >
                        <Film className="h-3 w-3" /> Animate
                      </button>
                    </div>
                  </div>
                  <div className="p-2.5 flex items-center justify-between gap-2">
                    <p className="text-xs text-zinc-300 truncate">{img.prompt || img.filename}</p>
                    <span className="text-[10px] text-zinc-500 shrink-0">
                      {img.width}x{img.height}
                    </span>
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
