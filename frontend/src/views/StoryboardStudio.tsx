import { useEffect, useMemo, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  Clapperboard,
  Film,
  Image as ImageIcon,
  Layers,
  Link2,
  Loader2,
  Plus,
  Send,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import { api } from '../api';
import type {
  Asset,
  Character,
  Job,
  LoraFile,
  ModelSpec,
  Project,
  Scene,
  Shot,
} from '../types';

interface Props {
  projectId: string;
  currentProject: Project | null;
  scenes: Scene[];
  characters: Character[];
  assets: Asset[];
  models: ModelSpec[];
  jobs: Job[];
  loras: LoraFile[];
  notify: (msg: string, tone?: 'info' | 'success' | 'error') => void;
  onRefresh: () => void;
}

type FrameTarget = 'keyframe' | 'mid_frame' | 'last_frame';

function fmtMmSs(totalSeconds: number): string {
  const s = Math.max(0, Math.round(totalSeconds || 0));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem.toString().padStart(2, '0')}`;
}

function chainModeLabel(shot: Shot): string {
  if (shot.keyframe_asset_id && shot.mid_frame_asset_id && shot.last_frame_asset_id) {
    return 'Start→Mid→End (2 clips)';
  }
  if (shot.keyframe_asset_id && shot.last_frame_asset_id) {
    return 'Start→End (FLF2V)';
  }
  return 'I2V';
}

function statusPillClass(status: string): string {
  switch (status) {
    case 'completed':
    case 'ready':
    case 'animated':
      return 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35';
    case 'running':
    case 'queued':
      return 'bg-amber-500/15 text-amber-300 border-amber-500/35';
    case 'failed':
      return 'bg-rose-500/15 text-rose-300 border-rose-500/35';
    default:
      return 'bg-zinc-800/80 text-zinc-400 border-zinc-700/60';
  }
}

export function StoryboardStudio({
  projectId,
  currentProject,
  scenes,
  characters,
  assets,
  models,
  jobs,
  loras,
  notify,
  onRefresh,
}: Props) {
  const [selectedSceneId, setSelectedSceneId] = useState<string | null>(scenes[0]?.id || null);
  const [newSceneTitle, setNewSceneTitle] = useState('');
  const [videoModel, setVideoModel] = useState('wan22-ti2v-5b');
  const [imageModel, setImageModel] = useState('flux2-klein-4b');
  const [preset, setPreset] = useState<'fast' | 'balanced' | 'quality'>('balanced');
  const [prependStyle, setPrependStyle] = useState(true);
  const [selectedLoraByShot, setSelectedLoraByShot] = useState<Record<string, string>>({});
  const [loraScaleByShot, setLoraScaleByShot] = useState<Record<string, number>>({});
  const [pushingTimeline, setPushingTimeline] = useState(false);
  const [busyShotId, setBusyShotId] = useState<string | null>(null);
  const [pickerState, setPickerState] = useState<{ shotId: string; target: FrameTarget } | null>(null);

  useEffect(() => {
    if (scenes.length === 0) {
      setSelectedSceneId(null);
      return;
    }
    if (!selectedSceneId || !scenes.some((s) => s.id === selectedSceneId)) {
      setSelectedSceneId(scenes[0].id);
    }
  }, [scenes, selectedSceneId]);

  const selectedScene = useMemo(
    () => scenes.find((s) => s.id === selectedSceneId) || scenes[0] || null,
    [scenes, selectedSceneId],
  );

  const imageAssets = useMemo(
    () => assets.filter((a) => a.kind === 'image'),
    [assets],
  );

  const videoModelOptions = useMemo(() => {
    const defaults = [
      { id: 'wan22-ti2v-5b', label: 'Wan 2.2 TI2V-5B (Hero / FLF2V)' },
      { id: 'ltx-video-2b', label: 'LTX-Video 2B (Fast Previz / FLF2V)' },
    ];
    const fromModels = models
      .filter((m) => m.kind === 'video')
      .filter((m) => !defaults.some((d) => d.id === m.id))
      .map((m) => ({ id: m.id, label: m.name }));
    return [...defaults, ...fromModels];
  }, [models]);

  const imageModelOptions = useMemo(() => {
    const defaults = [
      { id: 'flux2-klein-4b', label: 'FLUX.2 Klein 4B (Character Lock)' },
      { id: 'z-image-turbo', label: 'Z-Image Turbo (Environment / Quality)' },
    ];
    const fromModels = models
      .filter((m) => m.kind === 'image')
      .filter((m) => !defaults.some((d) => d.id === m.id))
      .map((m) => ({ id: m.id, label: m.name }));
    return [...defaults, ...fromModels];
  }, [models]);

  const activeJobsForShot = (shotId: string): Job[] =>
    jobs.filter(
      (j) =>
        j.payload?.shot_id === shotId &&
        (j.status === 'running' || j.status === 'queued'),
    );

  const addScene = async () => {
    const title = newSceneTitle.trim();
    if (!title) return;
    try {
      const created = await api.post<Scene>('/scenes', {
        project_id: projectId,
        title,
        order_index: scenes.length,
      });
      setNewSceneTitle('');
      if (created?.id) setSelectedSceneId(created.id);
      notify(`Created scene "${title}"`, 'success');
      onRefresh();
    } catch (err) {
      notify(`Failed to create scene: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const deleteScene = async (scene: Scene) => {
    try {
      await api.del(`/scenes/${scene.id}`);
      notify(`Deleted scene "${scene.title}"`, 'info');
      onRefresh();
    } catch (err) {
      notify(`Failed to delete scene: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const addShot = async (scene: Scene) => {
    try {
      await api.post('/shots', {
        project_id: projectId,
        scene_id: scene.id,
        title: `Shot ${scene.shots.length + 1}`,
        prompt: 'Cinematic establishing frame, atmospheric lighting, crisp composition',
        motion_prompt: 'slow dolly-in, gentle camera drift',
        duration_s: 3.5,
        order_index: scene.shots.length,
      });
      notify('Added shot to scene', 'success');
      onRefresh();
    } catch (err) {
      notify(`Failed to add shot: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const updateShot = async (shotId: string, patch: Record<string, unknown>) => {
    try {
      await api.patch(`/shots/${shotId}`, patch);
      onRefresh();
    } catch (err) {
      notify(`Failed to update shot: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const deleteShot = async (shotId: string) => {
    try {
      await api.del(`/shots/${shotId}`);
      notify('Shot deleted', 'info');
      onRefresh();
    } catch (err) {
      notify(`Failed to delete shot: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const moveShot = async (scene: Scene, index: number, direction: -1 | 1) => {
    const targetIdx = index + direction;
    if (targetIdx < 0 || targetIdx >= scene.shots.length) return;
    const ids = scene.shots.map((s) => s.id);
    [ids[index], ids[targetIdx]] = [ids[targetIdx], ids[index]];
    try {
      await api.post(`/projects/${projectId}/shots/reorder`, { shot_ids: ids });
      onRefresh();
    } catch (err) {
      notify(`Failed to reorder shots: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const generateFrame = async (shot: Shot, target: FrameTarget) => {
    const stylePrefix =
      prependStyle && currentProject?.style_prompt?.trim()
        ? `${currentProject.style_prompt.trim()}, `
        : '';
    const loraPath = selectedLoraByShot[shot.id] || undefined;
    const loraScale = loraPath ? (loraScaleByShot[shot.id] ?? 0.8) : undefined;
    const labelMap: Record<FrameTarget, string> = {
      keyframe: 'Start Frame',
      mid_frame: 'Mid Frame',
      last_frame: 'End Frame',
    };
    setBusyShotId(shot.id);
    try {
      await api.post('/generate/image', {
        project_id: projectId,
        shot_id: shot.id,
        target,
        model_id: imageModel,
        preset,
        prompt: `${stylePrefix}${shot.prompt || ''}`.trim(),
        character_ids: shot.character_ids || [],
        reference_asset_ids: shot.style_ref_asset_id ? [shot.style_ref_asset_id] : [],
        lora_path: loraPath || null,
        lora_scale: loraScale ?? 0.8,
        tags: ['storyboard', target],
      });
      notify(`Queued ${labelMap[target]} for "${shot.title}"`, 'success');
      onRefresh();
    } catch (err) {
      notify(`Frame generation failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
    } finally {
      setBusyShotId(null);
    }
  };

  const animateChain = async (shot: Shot) => {
    const loraPath = selectedLoraByShot[shot.id] || null;
    const loraScale = loraPath ? (loraScaleByShot[shot.id] ?? 0.8) : 0.8;
    const fps = currentProject?.target_fps || 24;
    setBusyShotId(shot.id);
    try {
      await api.post(`/shots/${shot.id}/chain-animate`, {
        model_id: videoModel,
        preset,
        fps,
        lora_path: loraPath,
        lora_scale: loraScale,
      });
      notify(`Queued chain animation (${chainModeLabel(shot)}) for "${shot.title}"`, 'success');
      onRefresh();
    } catch (err) {
      notify(`Chain animation failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
    } finally {
      setBusyShotId(null);
    }
  };

  const pushAllToTimeline = async () => {
    setPushingTimeline(true);
    try {
      await api.post(`/projects/${projectId}/storyboard-to-timeline`);
      notify('Pushed all storyboard shots to the timeline', 'success');
      onRefresh();
    } catch (err) {
      notify(`Failed to push shots to timeline: ${err instanceof Error ? err.message : String(err)}`, 'error');
    } finally {
      setPushingTimeline(false);
    }
  };

  const assignPickedAsset = async (assetId: string) => {
    if (!pickerState) return;
    const fieldMap: Record<FrameTarget, string> = {
      keyframe: 'keyframe_asset_id',
      mid_frame: 'mid_frame_asset_id',
      last_frame: 'last_frame_asset_id',
    };
    await updateShot(pickerState.shotId, { [fieldMap[pickerState.target]]: assetId });
    notify('Frame asset updated', 'success');
    setPickerState(null);
  };

  const renderFrameSlot = (
    shot: Shot,
    target: FrameTarget,
    title: string,
    assetId: string | null | undefined,
    prevEndAssetId?: string | null,
  ) => {
    const fieldMap: Record<FrameTarget, string> = {
      keyframe: 'keyframe_asset_id',
      mid_frame: 'mid_frame_asset_id',
      last_frame: 'last_frame_asset_id',
    };
    const isBusy = busyShotId === shot.id;
    return (
      <div className="flex flex-col gap-2 rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
        <div className="flex items-center justify-between gap-1">
          <span className="text-[11px] font-medium text-zinc-300 truncate">{title}</span>
          {target === 'keyframe' && prevEndAssetId && (
            <button
              type="button"
              onClick={() => updateShot(shot.id, { keyframe_asset_id: prevEndAssetId })}
              title="Copy previous shot's end frame (or keyframe) for visual continuity"
              className="text-[10px] text-amber-300 hover:text-amber-200 inline-flex items-center gap-0.5 cursor-pointer shrink-0"
            >
              <Link2 className="h-3 w-3" /> ← Prev End
            </button>
          )}
        </div>
        <div className="aspect-video rounded overflow-hidden bg-black border border-zinc-800/80 flex items-center justify-center">
          {assetId ? (
            <img
              src={api.assetUrl(assetId)}
              alt={`${shot.title} ${title}`}
              className="h-full w-full object-cover"
            />
          ) : (
            <span className="text-[11px] text-zinc-600">Empty</span>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={isBusy}
            onClick={() => generateFrame(shot, target)}
            className="btn-ghost text-[11px] py-1 px-2 flex-1"
          >
            <ImageIcon className="h-3 w-3 text-amber-400" /> Gen
          </button>
          <button
            type="button"
            onClick={() => setPickerState({ shotId: shot.id, target })}
            className="btn-ghost text-[11px] py-1 px-2 flex-1"
          >
            Pick
          </button>
          {target !== 'keyframe' && assetId && (
            <button
              type="button"
              onClick={() => updateShot(shot.id, { [fieldMap[target]]: null })}
              className="btn-ghost text-[11px] py-1 px-2 text-zinc-400 hover:text-rose-400"
              title="Clear frame"
            >
              Clear
            </button>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="flex flex-col lg:flex-row gap-5">
      {/* Left Scene Sidebar */}
      <aside className="w-full lg:w-64 shrink-0 studio-panel p-4 flex flex-col gap-4 h-fit">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400 flex items-center gap-1.5">
            <Layers className="h-3.5 w-3.5 text-amber-400" /> Scenes
          </h2>
          <span className="text-[11px] text-zinc-500 font-mono">{scenes.length}</span>
        </div>

        <div className="space-y-1.5 max-h-[420px] overflow-y-auto pr-1">
          {scenes.length === 0 ? (
            <p className="text-xs text-zinc-500 py-4 text-center border border-dashed border-zinc-800 rounded-lg">
              No scenes yet. Add one below or create from lyrics.
            </p>
          ) : (
            scenes.map((scene) => {
              const totalDur = scene.shots.reduce((sum, s) => sum + (s.duration_s || 0), 0);
              const isActive = selectedScene?.id === scene.id;
              return (
                <div
                  key={scene.id}
                  onClick={() => setSelectedSceneId(scene.id)}
                  className={`group rounded-lg border p-2.5 cursor-pointer transition-colors ${
                    isActive
                      ? 'border-amber-500/60 bg-amber-500/10'
                      : 'border-zinc-800/80 bg-zinc-900/40 hover:border-zinc-700'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <span
                      className={`text-xs font-medium leading-snug line-clamp-2 ${
                        isActive ? 'text-amber-100' : 'text-zinc-200'
                      }`}
                    >
                      {scene.title}
                    </span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        deleteScene(scene);
                      }}
                      className="text-zinc-600 hover:text-rose-400 opacity-70 group-hover:opacity-100 cursor-pointer shrink-0"
                      title="Delete scene"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[11px] text-zinc-500 font-mono">
                    <span>{scene.shots.length} shot{scene.shots.length === 1 ? '' : 's'}</span>
                    <span>{fmtMmSs(totalDur)}</span>
                  </div>
                </div>
              );
            })
          )}
        </div>

        <div className="pt-2 border-t border-zinc-800/80 space-y-2">
          <input
            className="studio-input w-full text-xs py-2"
            placeholder="New scene title..."
            value={newSceneTitle}
            onChange={(e) => setNewSceneTitle(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') addScene();
            }}
          />
          <button type="button" onClick={addScene} className="btn-primary w-full text-xs py-2">
            <Plus className="h-3.5 w-3.5" /> Add Scene
          </button>
        </div>
      </aside>

      {/* Right Shot Workspace */}
      <div className="flex-1 min-w-0 space-y-4">
        {/* Top Toolbar */}
        <div className="studio-panel p-4 flex flex-wrap items-end justify-between gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <div className="flex flex-col gap-1">
              <label className="text-[11px] text-zinc-400">Video Model</label>
              <select
                className="studio-input text-xs py-1.5"
                value={videoModel}
                onChange={(e) => setVideoModel(e.target.value)}
              >
                {videoModelOptions.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <label className="text-[11px] text-zinc-400">Image Model</label>
              <select
                className="studio-input text-xs py-1.5"
                value={imageModel}
                onChange={(e) => setImageModel(e.target.value)}
              >
                {imageModelOptions.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="flex flex-col gap-1">
              <label className="text-[11px] text-zinc-400">Quality Preset</label>
              <select
                className="studio-input text-xs py-1.5"
                value={preset}
                onChange={(e) => setPreset(e.target.value as 'fast' | 'balanced' | 'quality')}
              >
                <option value="fast">Fast</option>
                <option value="balanced">Balanced</option>
                <option value="quality">Quality</option>
              </select>
            </div>
          </div>

          <button
            type="button"
            disabled={pushingTimeline || scenes.length === 0}
            onClick={pushAllToTimeline}
            className="btn-primary text-xs py-2"
          >
            {pushingTimeline ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Send className="h-3.5 w-3.5" />
            )}
            Push All Shots → Timeline
          </button>
        </div>

        {/* Selected Scene Shots */}
        {!selectedScene ? (
          <div className="studio-panel p-12 text-center space-y-2">
            <Film className="h-8 w-8 text-zinc-600 mx-auto" />
            <p className="text-sm text-zinc-300">Select or create a scene to storyboard shots</p>
            <p className="text-xs text-zinc-500">
              Each shot supports Start, Mid, and End frames for smooth FLF2V chained animation.
            </p>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="studio-panel px-4 py-3 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-zinc-100">{selectedScene.title}</h3>
                <p className="text-xs text-zinc-500">
                  {selectedScene.shots.length} shot{selectedScene.shots.length === 1 ? '' : 's'} ·{' '}
                  {fmtMmSs(selectedScene.shots.reduce((sum, s) => sum + (s.duration_s || 0), 0))} total
                </p>
              </div>
              <div className="flex items-center gap-3">
                {currentProject?.style_prompt && (
                  <label className="flex items-center gap-1.5 text-[11px] text-zinc-400 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={prependStyle}
                      onChange={(e) => setPrependStyle(e.target.checked)}
                    />
                    Prepend project style
                  </label>
                )}
                <button type="button" onClick={() => addShot(selectedScene)} className="btn-ghost text-xs py-1.5">
                  <Plus className="h-3.5 w-3.5" /> Add Shot
                </button>
              </div>
            </div>

            {selectedScene.shots.length === 0 ? (
              <div className="studio-panel p-10 text-center space-y-3 border-dashed">
                <p className="text-xs text-zinc-500">
                  No shots in &ldquo;{selectedScene.title}&rdquo; yet.
                </p>
                <button type="button" onClick={() => addShot(selectedScene)} className="btn-primary text-xs">
                  <Plus className="h-3.5 w-3.5" /> Add First Shot
                </button>
              </div>
            ) : (
              <div className="space-y-4">
                {selectedScene.shots.map((shot, idx) => {
                  const prevShot = idx > 0 ? selectedScene.shots[idx - 1] : null;
                  const prevEndAssetId =
                    prevShot?.last_frame_asset_id || prevShot?.keyframe_asset_id || null;
                  const midFrameAssetId = (shot as Shot & { mid_frame_asset_id?: string | null })
                    .mid_frame_asset_id;
                  const lyricLine = (shot as Shot & { lyric_line?: string }).lyric_line;
                  const runningJobs = activeJobsForShot(shot.id);
                  const activeJob = runningJobs[0] || null;
                  const isBusy = busyShotId === shot.id || Boolean(activeJob);

                  return (
                    <div
                      key={`${shot.id}-${shot.status}-${shot.keyframe_asset_id || ''}-${midFrameAssetId || ''}-${shot.last_frame_asset_id || ''}-${shot.video_asset_id || ''}`}
                      className="studio-panel p-4 space-y-4"
                    >
                      {/* Shot Header */}
                      <div className="flex flex-wrap items-center gap-2.5">
                        <span className="h-6 min-w-6 px-1.5 rounded bg-zinc-800 text-zinc-300 text-xs font-mono flex items-center justify-center">
                          #{idx + 1}
                        </span>
                        <input
                          className="studio-input text-sm font-semibold py-1.5 flex-1 min-w-[160px]"
                          defaultValue={shot.title}
                          onBlur={(e) => {
                            if (e.target.value !== shot.title) {
                              updateShot(shot.id, { title: e.target.value });
                            }
                          }}
                        />
                        <div className="flex items-center gap-1 text-xs text-zinc-400">
                          <input
                            type="number"
                            step={0.5}
                            min={0.5}
                            max={60}
                            className="studio-input text-xs py-1.5 w-16 text-right font-mono"
                            defaultValue={shot.duration_s}
                            onBlur={(e) => {
                              const val = Number(e.target.value);
                              if (Number.isFinite(val) && val > 0 && val !== shot.duration_s) {
                                updateShot(shot.id, { duration_s: val });
                              }
                            }}
                          />
                          <span>s</span>
                        </div>
                        {lyricLine && (
                          <span className="text-[11px] rounded-full border border-sky-500/35 bg-sky-500/10 text-sky-200 px-2.5 py-0.5 max-w-[260px] truncate">
                            ♪ {lyricLine}
                          </span>
                        )}
                        <span
                          className={`text-[10px] uppercase tracking-wider rounded-full border px-2.5 py-0.5 font-medium ${statusPillClass(
                            activeJob ? activeJob.status : shot.status,
                          )}`}
                        >
                          {activeJob ? activeJob.status : shot.status}
                        </span>
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            disabled={idx === 0}
                            onClick={() => moveShot(selectedScene, idx, -1)}
                            className="btn-ghost p-1.5 disabled:opacity-35"
                            title="Move shot up"
                          >
                            <ArrowUp className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            disabled={idx === selectedScene.shots.length - 1}
                            onClick={() => moveShot(selectedScene, idx, 1)}
                            className="btn-ghost p-1.5 disabled:opacity-35"
                            title="Move shot down"
                          >
                            <ArrowDown className="h-3.5 w-3.5" />
                          </button>
                          <button
                            type="button"
                            onClick={() => deleteShot(shot.id)}
                            className="btn-ghost p-1.5 text-zinc-400 hover:text-rose-400"
                            title="Delete shot"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>

                      {/* Inline Live Job Progress */}
                      {activeJob && (
                        <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 space-y-1.5">
                          <div className="flex items-center justify-between text-xs">
                            <span className="text-amber-200 flex items-center gap-1.5">
                              <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              {activeJob.stage || (activeJob.status === 'queued' ? 'Queued...' : 'Generating...')}
                            </span>
                            <span className="font-mono text-amber-300">
                              {Math.round((activeJob.progress || 0) * 100)}%
                            </span>
                          </div>
                          <div className="h-1.5 rounded-full bg-zinc-900 overflow-hidden">
                            <div
                              className="h-full bg-amber-400 transition-all duration-300"
                              style={{ width: `${Math.min(100, Math.max(4, Math.round((activeJob.progress || 0) * 100)))}%` }}
                            />
                          </div>
                        </div>
                      )}

                      {/* 3 Frame Conditioning Slots + Video Result Slot */}
                      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                        {renderFrameSlot(shot, 'keyframe', 'Start Frame', shot.keyframe_asset_id, prevEndAssetId)}
                        {renderFrameSlot(shot, 'mid_frame', 'Mid Frame (opt)', midFrameAssetId)}
                        {renderFrameSlot(shot, 'last_frame', 'End Frame (opt)', shot.last_frame_asset_id)}

                        <div className="flex flex-col gap-2 rounded-lg border border-zinc-800 bg-zinc-950/70 p-2.5">
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-[11px] font-medium text-zinc-300 truncate">Rendered Video</span>
                            <span className="text-[10px] text-amber-300/90 font-mono shrink-0">
                              {chainModeLabel(shot)}
                            </span>
                          </div>
                          <div className="aspect-video rounded overflow-hidden bg-black border border-zinc-800/80 flex items-center justify-center">
                            {shot.video_asset_id ? (
                              <video
                                src={api.assetUrl(shot.video_asset_id)}
                                controls
                                muted
                                loop
                                className="h-full w-full object-cover"
                              />
                            ) : (
                              <span className="text-[11px] text-zinc-600">No video yet</span>
                            )}
                          </div>
                          <div className="text-[10px] text-zinc-500 text-center py-1">
                            Mode: {chainModeLabel(shot)}
                          </div>
                        </div>
                      </div>

                      {/* Prompts & Controls */}
                      <div className="space-y-2.5">
                        <div className="space-y-1">
                          <div className="flex items-center justify-between">
                            <label className="text-[11px] text-zinc-400">Visual Prompt</label>
                            {prependStyle && currentProject?.style_prompt && (
                              <span className="text-[10px] text-zinc-500 truncate max-w-[60%]">
                                Style prefix active: {currentProject.style_prompt}
                              </span>
                            )}
                          </div>
                          <textarea
                            className="studio-input w-full text-xs min-h-[60px]"
                            placeholder="Describe the scene composition, subject, lighting, mood..."
                            defaultValue={shot.prompt}
                            onBlur={(e) => {
                              if (e.target.value !== shot.prompt) {
                                updateShot(shot.id, { prompt: e.target.value });
                              }
                            }}
                          />
                        </div>

                        <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                          <input
                            className="studio-input text-xs py-1.5"
                            placeholder="Motion prompt (e.g. wind blowing hair, glowing particles)"
                            defaultValue={shot.motion_prompt}
                            onBlur={(e) => {
                              if (e.target.value !== shot.motion_prompt) {
                                updateShot(shot.id, { motion_prompt: e.target.value });
                              }
                            }}
                          />
                          <input
                            className="studio-input text-xs py-1.5"
                            placeholder="Camera control (e.g. slow dolly-in, pan right)"
                            defaultValue={shot.camera_control}
                            onBlur={(e) => {
                              if (e.target.value !== shot.camera_control) {
                                updateShot(shot.id, { camera_control: e.target.value });
                              }
                            }}
                          />
                        </div>
                      </div>

                      {/* Characters, LoRA & Primary Action Bar */}
                      <div className="flex flex-wrap items-center justify-between gap-3 pt-1 border-t border-zinc-800/70">
                        <div className="flex flex-wrap items-center gap-2">
                          {characters.length > 0 && (
                            <div className="flex flex-wrap items-center gap-1.5">
                              {characters.map((c) => {
                                const selected = (shot.character_ids || []).includes(c.id);
                                return (
                                  <button
                                    key={c.id}
                                    type="button"
                                    onClick={() => {
                                      const next = selected
                                        ? (shot.character_ids || []).filter((id) => id !== c.id)
                                        : [...(shot.character_ids || []), c.id];
                                      updateShot(shot.id, { character_ids: next });
                                    }}
                                    className={`text-[11px] rounded-full px-2.5 py-0.5 border cursor-pointer transition-colors ${
                                      selected
                                        ? 'border-amber-500/60 bg-amber-500/20 text-amber-200'
                                        : 'border-zinc-800 text-zinc-500 hover:border-zinc-600'
                                    }`}
                                  >
                                    {c.name}
                                  </button>
                                );
                              })}
                            </div>
                          )}

                          {loras.length > 0 && (
                            <div className="flex items-center gap-1.5">
                              <select
                                className="studio-input text-[11px] py-1 px-2 max-w-[180px]"
                                value={selectedLoraByShot[shot.id] || ''}
                                onChange={(e) =>
                                  setSelectedLoraByShot((prev) => ({
                                    ...prev,
                                    [shot.id]: e.target.value,
                                  }))
                                }
                              >
                                <option value="">No LoRA</option>
                                {loras.map((l) => (
                                  <option key={l.path} value={l.path}>
                                    {l.name}
                                  </option>
                                ))}
                              </select>
                              {selectedLoraByShot[shot.id] && (
                                <input
                                  type="number"
                                  step={0.05}
                                  min={0}
                                  max={2}
                                  className="studio-input text-[11px] py-1 px-1.5 w-14 font-mono"
                                  value={loraScaleByShot[shot.id] ?? 0.8}
                                  onChange={(e) =>
                                    setLoraScaleByShot((prev) => ({
                                      ...prev,
                                      [shot.id]: Number(e.target.value),
                                    }))
                                  }
                                />
                              )}
                            </div>
                          )}
                        </div>

                        <button
                          type="button"
                          disabled={isBusy}
                          onClick={() => animateChain(shot)}
                          className="btn-primary text-xs py-2 px-4"
                        >
                          {isBusy ? (
                            <Loader2 className="h-3.5 w-3.5 animate-spin" />
                          ) : (
                            <Clapperboard className="h-3.5 w-3.5" />
                          )}
                          Animate Chain
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Asset Picker Modal */}
      {pickerState && (
        <div
          className="fixed inset-0 z-50 bg-black/75 backdrop-blur-xs flex items-center justify-center p-4"
          onClick={() => setPickerState(null)}
        >
          <div
            className="studio-panel w-full max-w-3xl max-h-[82vh] flex flex-col overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-3 border-b border-zinc-800 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-amber-400" />
                <h3 className="text-sm font-semibold text-zinc-100">
                  Pick Image for{' '}
                  {pickerState.target === 'keyframe'
                    ? 'Start Frame'
                    : pickerState.target === 'mid_frame'
                      ? 'Mid Frame'
                      : 'End Frame'}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setPickerState(null)}
                className="text-zinc-400 hover:text-zinc-100 cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="p-4 overflow-y-auto">
              {imageAssets.length === 0 ? (
                <p className="text-xs text-zinc-500 py-10 text-center">
                  No project images available yet. Generate a frame first.
                </p>
              ) : (
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3">
                  {imageAssets.map((asset) => (
                    <button
                      key={asset.id}
                      type="button"
                      onClick={() => assignPickedAsset(asset.id)}
                      className="group text-left rounded-lg border border-zinc-800 bg-zinc-950 overflow-hidden hover:border-amber-500/70 transition-colors cursor-pointer"
                    >
                      <div className="aspect-video bg-black overflow-hidden">
                        <img
                          src={api.assetUrl(asset.id)}
                          alt={asset.filename}
                          className="h-full w-full object-cover group-hover:scale-105 transition-transform"
                        />
                      </div>
                      <div className="p-2">
                        <div className="text-[11px] text-zinc-200 truncate">{asset.filename}</div>
                        <div className="text-[10px] text-zinc-500 font-mono">
                          {asset.width}×{asset.height}
                        </div>
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
