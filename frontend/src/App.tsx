import { useCallback, useEffect, useState } from 'react';
import {
  BarChart3,
  Clapperboard,
  Film,
  FolderOpen,
  Image,
  LayoutGrid,
  ListChecks,
  Music,
  Plus,
  Settings,
  Trash2,
  User,
} from 'lucide-react';
import { api } from './api';
import { ProjectModal } from './components/ProjectModal';
import { ToastStack, type ToastItem, type ToastTone } from './components/Toast';
import type {
  Asset,
  AudioTrack,
  Character,
  ExportRecord,
  Job,
  LoraFile,
  LyricSection,
  ModelSpec,
  Project,
  Scene,
  StylePreset,
  Telemetry,
  TimelineClip,
} from './types';
import { ImagePlayground } from './views/ImagePlayground';
import { VideoPlayground } from './views/VideoPlayground';
import { CharacterStudio } from './views/CharacterStudio';
import { StoryboardStudio } from './views/StoryboardStudio';
import { MusicTimeline } from './views/MusicTimeline';
import { GenerationQueue } from './views/GenerationQueue';
import { AssetLibrary } from './views/AssetLibrary';
import { BenchmarkDashboard } from './views/BenchmarkDashboard';
import { ExportStudio } from './views/ExportStudio';

type TabKey =
  | 'image'
  | 'video'
  | 'characters'
  | 'storyboard'
  | 'music'
  | 'queue'
  | 'assets'
  | 'benchmarks'
  | 'export';

const NAV: { key: TabKey; label: string; Icon: typeof Image }[] = [
  { key: 'image', label: 'Image', Icon: Image },
  { key: 'video', label: 'Video', Icon: Clapperboard },
  { key: 'characters', label: 'Characters', Icon: User },
  { key: 'storyboard', label: 'Storyboard', Icon: LayoutGrid },
  { key: 'music', label: 'Music & Timeline', Icon: Music },
  { key: 'queue', label: 'Queue', Icon: ListChecks },
  { key: 'assets', label: 'Assets', Icon: FolderOpen },
  { key: 'benchmarks', label: 'Benchmarks', Icon: BarChart3 },
  { key: 'export', label: 'Export', Icon: Film },
];

export default function App() {
  const [tab, setTab] = useState<TabKey>('image');
  const [projects, setProjects] = useState<Project[]>([]);
  const [projectId, setProjectId] = useState('proj_default');
  const [models, setModels] = useState<ModelSpec[]>([]);
  const [stylePresets, setStylePresets] = useState<StylePreset[]>([]);
  const [loras, setLoras] = useState<LoraFile[]>([]);
  const [lyrics, setLyrics] = useState<LyricSection[]>([]);
  const [assets, setAssets] = useState<Asset[]>([]);
  const [characters, setCharacters] = useState<Character[]>([]);
  const [scenes, setScenes] = useState<Scene[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [tracks, setTracks] = useState<AudioTrack[]>([]);
  const [clips, setClips] = useState<TimelineClip[]>([]);
  const [exportsList, setExportsList] = useState<ExportRecord[]>([]);
  const [telemetry, setTelemetry] = useState<Telemetry | null>(null);
  const [initialVideoFrame, setInitialVideoFrame] = useState<string | null>(null);
  const [projectModal, setProjectModal] = useState<{ open: boolean; mode: 'create' | 'edit' }>({
    open: false,
    mode: 'create',
  });
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const notify = useCallback((message: string, tone: ToastTone = 'info') => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-4), { id, message, tone }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, tone === 'error' ? 7000 : 4000);
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [pRes, mRes, aRes, cRes, sbRes, jRes, auRes, tlRes, exRes] = await Promise.all([
        api.get<{ projects: Project[] }>('/projects'),
        api.get<{ models: ModelSpec[]; style_presets?: Record<string, StylePreset> | StylePreset[] }>('/models'),
        api.get<{ assets: Asset[] }>('/assets'),
        api.get<{ characters: Character[] }>(`/characters?project_id=${projectId}`),
        api.get<{ scenes: Scene[] }>(`/projects/${projectId}/storyboard`),
        api.get<{ jobs: Job[] }>('/jobs'),
        api.get<{ tracks: AudioTrack[] }>(`/audio?project_id=${projectId}`),
        api.get<{ clips: TimelineClip[] }>(`/projects/${projectId}/timeline`),
        api.get<{ exports: ExportRecord[] }>(`/exports?project_id=${projectId}`),
      ]);
      setProjects(pRes.projects);
      setModels(mRes.models);
      if (mRes.style_presets) {
        const list = Array.isArray(mRes.style_presets)
          ? mRes.style_presets
          : Object.entries(mRes.style_presets).map(([id, sp]) => ({
              ...sp,
              id: sp.id || id,
            }));
        setStylePresets(list);
      }
      setAssets(aRes.assets);
      setCharacters(cRes.characters);
      setScenes(sbRes.scenes);
      setJobs(jRes.jobs);
      setTracks(auRes.tracks);
      setClips(tlRes.clips);
      setExportsList(exRes.exports);
    } catch {
      // Backend starting up
    }

    try {
      const loraRes = await api.get<{ loras: LoraFile[] } | LoraFile[]>('/loras');
      setLoras(Array.isArray(loraRes) ? loraRes : loraRes.loras || []);
    } catch {
      setLoras([]);
    }

    try {
      const lyrRes = await api.get<{ sections?: LyricSection[]; lyrics?: LyricSection[] } | LyricSection[]>(
        `/projects/${projectId}/lyrics`
      );
      if (Array.isArray(lyrRes)) {
        setLyrics(lyrRes);
      } else {
        setLyrics(lyrRes.sections || lyrRes.lyrics || []);
      }
    } catch {
      setLyrics([]);
    }
  }, [projectId]);

  useEffect(() => {
    refreshAll();
    const timer = setInterval(refreshAll, 6000);
    return () => clearInterval(timer);
  }, [refreshAll]);

  // Real-time WebSocket stream for telemetry and job progress
  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === 'telemetry') {
          setTelemetry(msg.data);
        } else if (msg.type === 'job_progress') {
          setJobs((prev) =>
            prev.map((j) =>
              j.id === msg.data.id
                ? {
                    ...j,
                    progress: msg.data.progress,
                    current_step: msg.data.current_step,
                    total_steps: msg.data.total_steps,
                    stage: msg.data.stage,
                  }
                : j
            )
          );
        } else if (msg.type === 'job_completed') {
          const jobType = msg.data?.job_type || 'Generation';
          const modelId = msg.data?.model_id ? ` (${msg.data.model_id})` : '';
          notify(`${jobType.charAt(0).toUpperCase() + jobType.slice(1)} job completed${modelId}`, 'success');
          refreshAll();
        } else if (msg.type === 'job_failed') {
          const err = msg.data?.error ? `: ${String(msg.data.error).slice(0, 120)}` : '';
          notify(`Job failed${err}`, 'error');
          refreshAll();
        } else if (msg.type === 'job_updated') {
          refreshAll();
        }
      } catch {
        // ignore malformed message
      }
    };
    return () => ws.close();
  }, [refreshAll, notify]);

  const currentProject = projects.find((p) => p.id === projectId) || null;
  const activeStylePreset = currentProject?.style_preset
    ? stylePresets.find((sp) => sp.id === currentProject.style_preset)?.label || currentProject.style_preset
    : null;
  const activeJobsCount = jobs.filter((j) => j.status === 'running' || j.status === 'queued').length;

  const handleClearCache = async () => {
    try {
      await api.post('/system/clear-cache');
      const t = await api.get<Telemetry>('/system/telemetry');
      setTelemetry(t);
      notify('VRAM & model cache cleared', 'success');
    } catch (e) {
      notify(`Failed to clear cache: ${String(e)}`, 'error');
    }
  };

  const sendToVideo = (id: string) => {
    setInitialVideoFrame(id);
    setTab('video');
  };

  return (
    <div className="min-h-screen flex bg-zinc-950 text-zinc-100">
      {/* Left Navigation Rail */}
      <aside className="w-56 shrink-0 border-r border-zinc-800/80 bg-zinc-950/90 flex flex-col sticky top-0 h-screen">
        <div className="px-4 py-4 border-b border-zinc-800/80">
          <div className="flex items-center gap-2.5">
            <div className="h-8 w-8 rounded-lg bg-gradient-to-br from-amber-400 to-orange-600 flex items-center justify-center text-zinc-950 font-black text-sm">
              V
            </div>
            <div>
              <h1 className="text-sm font-bold tracking-tight text-zinc-100">VidStudio</h1>
              <p className="text-[10px] text-zinc-500">Local AI Film Studio</p>
            </div>
          </div>
        </div>

        <nav className="flex-1 p-2.5 space-y-1">
          {NAV.map(({ key, label, Icon }) => {
            const active = tab === key;
            return (
              <button
                key={key}
                type="button"
                onClick={() => setTab(key)}
                className={`w-full flex items-center justify-between gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition cursor-pointer ${
                  active
                    ? 'bg-amber-500/15 text-amber-200 border border-amber-500/30'
                    : 'text-zinc-400 hover:text-zinc-100 hover:bg-zinc-900 border border-transparent'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4" />
                  {label}
                </span>
                {key === 'queue' && activeJobsCount > 0 && (
                  <span className="rounded-full bg-amber-500 text-zinc-950 text-[10px] font-bold px-1.5 py-0.2">
                    {activeJobsCount}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="p-3 border-t border-zinc-800/80 text-[11px] text-zinc-500 space-y-2">
          <div className="flex items-center justify-between">
            <span>Local-only</span>
            <span className="text-emerald-400 font-medium">● Ready</span>
          </div>
          <button
            type="button"
            onClick={handleClearCache}
            className="w-full btn-ghost text-[11px] py-1.5"
            title="Free cached models from RAM & CUDA VRAM"
          >
            <Trash2 className="h-3 w-3" /> Free VRAM / Cache
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar with Project Picker & Live Hardware Telemetry */}
        <header className="h-14 border-b border-zinc-800/80 px-5 flex items-center justify-between gap-4 bg-zinc-950/80 backdrop-blur sticky top-0 z-20">
          <div className="flex items-center gap-2 min-w-0">
            <select
              className="studio-input text-xs py-1.5 max-w-[220px]"
              value={projectId}
              onChange={(e) => setProjectId(e.target.value)}
            >
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={() => setProjectModal({ open: true, mode: 'create' })}
              className="btn-ghost text-xs py-1.5 px-2.5 shrink-0"
              title="Create new project"
            >
              <Plus className="h-3.5 w-3.5" /> New
            </button>
            <button
              type="button"
              onClick={() => setProjectModal({ open: true, mode: 'edit' })}
              className="btn-ghost p-1.5 shrink-0"
              title="Project settings"
              disabled={!currentProject}
            >
              <Settings className="h-3.5 w-3.5" />
            </button>
            {activeStylePreset && (
              <span className="hidden md:inline-flex items-center rounded-full bg-amber-500/15 border border-amber-500/30 text-amber-200 text-[11px] font-medium px-2.5 py-0.5 shrink-0">
                {activeStylePreset}
              </span>
            )}
            <span className="text-xs text-zinc-500 hidden sm:inline truncate ml-1">
              {NAV.find((n) => n.key === tab)?.label} Studio
            </span>
          </div>

          {telemetry && (
            <div className="flex items-center gap-3 text-[11px] font-mono text-zinc-400 shrink-0">
              <div className="flex items-center gap-1.5 rounded-md bg-zinc-900 border border-zinc-800 px-2.5 py-1">
                <span className="text-zinc-500">VRAM</span>
                <span className={telemetry.vram_percent > 85 ? 'text-rose-400' : 'text-amber-300'}>
                  {(telemetry.vram_used_mib / 1024).toFixed(1)}/{(telemetry.vram_total_mib / 1024).toFixed(1)}G
                </span>
              </div>
              <div className="flex items-center gap-1.5 rounded-md bg-zinc-900 border border-zinc-800 px-2.5 py-1 hidden md:flex">
                <span className="text-zinc-500">RAM</span>
                <span className="text-sky-300">
                  {(telemetry.ram_used_mib / 1024).toFixed(0)}/{(telemetry.ram_total_mib / 1024).toFixed(0)}G
                </span>
              </div>
              <div className="flex items-center gap-1.5 rounded-md bg-zinc-900 border border-zinc-800 px-2.5 py-1 hidden lg:flex">
                <span className="text-zinc-500">GPU</span>
                <span className="text-emerald-300">
                  {telemetry.gpu_util_percent.toFixed(0)}% · {telemetry.gpu_temp_c}°C
                </span>
              </div>
            </div>
          )}
        </header>

        <main className="flex-1 p-5 overflow-y-auto max-w-[1600px] w-full mx-auto">
          {tab === 'image' && (
            <ImagePlayground
              projectId={projectId}
              currentProject={currentProject}
              models={models}
              assets={assets}
              characters={characters}
              jobs={jobs}
              loras={loras}
              notify={notify}
              onQueued={refreshAll}
              onSendToVideo={sendToVideo}
            />
          )}
          {tab === 'video' && (
            <VideoPlayground
              projectId={projectId}
              currentProject={currentProject}
              models={models}
              assets={assets}
              jobs={jobs}
              loras={loras}
              initialFirstFrameId={initialVideoFrame}
              onClearInitial={() => setInitialVideoFrame(null)}
              notify={notify}
              onQueued={refreshAll}
            />
          )}
          {tab === 'characters' && (
            <CharacterStudio
              projectId={projectId}
              currentProject={currentProject}
              characters={characters}
              assets={assets}
              jobs={jobs}
              notify={notify}
              onRefresh={refreshAll}
            />
          )}
          {tab === 'storyboard' && (
            <StoryboardStudio
              projectId={projectId}
              currentProject={currentProject}
              scenes={scenes}
              characters={characters}
              assets={assets}
              models={models}
              jobs={jobs}
              loras={loras}
              notify={notify}
              onRefresh={refreshAll}
            />
          )}
          {tab === 'music' && (
            <MusicTimeline
              projectId={projectId}
              tracks={tracks}
              clips={clips}
              assets={assets}
              lyrics={lyrics}
              scenes={scenes}
              notify={notify}
              onRefresh={refreshAll}
            />
          )}
          {tab === 'queue' && <GenerationQueue jobs={jobs} onRefresh={refreshAll} />}
          {tab === 'assets' && (
            <AssetLibrary
              projectId={projectId}
              assets={assets}
              notify={notify}
              onSendToVideo={sendToVideo}
              onRefresh={refreshAll}
            />
          )}
          {tab === 'benchmarks' && <BenchmarkDashboard />}
          {tab === 'export' && (
            <ExportStudio
              projectId={projectId}
              clips={clips}
              scenes={scenes}
              tracks={tracks}
              exportsList={exportsList}
              jobs={jobs}
              notify={notify}
              onRefresh={refreshAll}
            />
          )}
        </main>
      </div>

      <ProjectModal
        open={projectModal.open}
        mode={projectModal.mode}
        project={projectModal.mode === 'edit' ? currentProject : null}
        stylePresets={stylePresets}
        onClose={() => setProjectModal((prev) => ({ ...prev, open: false }))}
        onSaved={(saved) => {
          setProjectId(saved.id);
          refreshAll();
        }}
        notify={notify}
      />

      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}
