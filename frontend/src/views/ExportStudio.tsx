import { useMemo, useState } from 'react';
import { Download, Film, Loader2 } from 'lucide-react';
import { api, fmtBytes, fmtDuration } from '../api';
import type { AudioTrack, ExportRecord, Job, Scene, TimelineClip } from '../types';

interface Props {
  projectId: string;
  clips: TimelineClip[];
  scenes: Scene[];
  tracks: AudioTrack[];
  exportsList: ExportRecord[];
  jobs: Job[];
  notify: (msg: string, tone?: 'info' | 'success' | 'error') => void;
  onRefresh: () => void;
}

type ExportSource = 'timeline' | 'storyboard';
type UpscalerChoice = 'lanczos' | 'realesrgan-anime' | 'realesrgan-photo';

export function ExportStudio({
  projectId,
  clips,
  scenes,
  tracks,
  exportsList,
  jobs,
  notify,
  onRefresh,
}: Props) {
  const [source, setSource] = useState<ExportSource>(clips.length > 0 ? 'timeline' : 'storyboard');
  const [resolution, setResolution] = useState('1280x720');
  const [fps, setFps] = useState(24);
  const [upscale, setUpscale] = useState(1);
  const [upscaler, setUpscaler] = useState<UpscalerChoice>('realesrgan-anime');
  const [interpFps, setInterpFps] = useState(0);
  const [transition, setTransition] = useState('crossfade');
  const [codec, setCodec] = useState('libx264');
  const [crf, setCrf] = useState(20);
  const [audioId, setAudioId] = useState(tracks[0]?.id || '');
  const [submitting, setSubmitting] = useState(false);

  const storyboardClips = useMemo(
    () =>
      scenes.flatMap((scene) =>
        scene.shots
          .filter((s) => s.video_asset_id || s.keyframe_asset_id)
          .map((s) => ({
            asset_id: (s.video_asset_id || s.keyframe_asset_id) as string,
            duration_s: s.duration_s || 3.5,
            trim_start_s: 0,
          })),
      ),
    [scenes],
  );

  const exportPayloadClips = useMemo(
    () =>
      source === 'timeline'
        ? clips.map((c) => ({
            asset_id: c.asset_id,
            duration_s: c.duration_s,
            trim_start_s: c.trim_start_s || 0,
          }))
        : storyboardClips,
    [source, clips, storyboardClips],
  );

  const activeExportJob = useMemo(
    () =>
      jobs.find(
        (j) =>
          j.job_type === 'export' &&
          (j.status === 'running' || j.status === 'queued'),
      ) || null,
    [jobs],
  );

  const totalEstDuration = useMemo(
    () => exportPayloadClips.reduce((sum, c) => sum + (c.duration_s || 0), 0),
    [exportPayloadClips],
  );

  const handleExport = async () => {
    if (exportPayloadClips.length === 0) return;
    setSubmitting(true);
    try {
      const [w, h] = resolution.split('x').map(Number);
      await api.post('/export', {
        project_id: projectId,
        audio_track_id: audioId || null,
        clips: exportPayloadClips,
        width: w,
        height: h,
        fps,
        upscale,
        upscaler: upscale === 2 ? upscaler : 'lanczos',
        interpolate_fps: interpFps,
        transition,
        codec,
        crf,
      });
      notify(`Export queued (${exportPayloadClips.length} clips, ${w}×${h}${upscale === 2 ? ' 2×' : ''})`, 'success');
      onRefresh();
    } catch (err) {
      notify(`Export failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
      <div className="lg:col-span-5">
        <div className="studio-panel p-4 space-y-4">
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">Export Complete Film</h2>
            <p className="text-xs text-zinc-500 mt-1">
              Assembles {exportPayloadClips.length} clip(s) ({fmtDuration(totalEstDuration)}) via FFmpeg with optional frame interpolation, 2× upscaling, and audio muxing.
            </p>
          </div>

          {/* Source Toggle */}
          <div className="space-y-1.5">
            <label className="text-xs text-zinc-400">Source</label>
            <div className="grid grid-cols-2 gap-1.5 rounded-lg border border-zinc-800 bg-zinc-950 p-1">
              <button
                type="button"
                onClick={() => setSource('timeline')}
                className={`rounded-md py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                  source === 'timeline'
                    ? 'bg-amber-500 text-zinc-950'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                Timeline Clips ({clips.length})
              </button>
              <button
                type="button"
                onClick={() => setSource('storyboard')}
                className={`rounded-md py-1.5 text-xs font-medium cursor-pointer transition-colors ${
                  source === 'storyboard'
                    ? 'bg-amber-500 text-zinc-950'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                Storyboard Shots ({storyboardClips.length})
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="text-xs text-zinc-400">Base Resolution</label>
              <select
                className="studio-input w-full mt-1 text-xs"
                value={resolution}
                onChange={(e) => setResolution(e.target.value)}
              >
                <option value="854x480">854×480 (SD)</option>
                <option value="1280x720">1280×720 (HD)</option>
                <option value="1920x1080">1920×1080 (Full HD)</option>
              </select>
            </div>
            <div>
              <label className="text-xs text-zinc-400">Upscaling</label>
              <select
                className="studio-input w-full mt-1 text-xs"
                value={upscale}
                onChange={(e) => setUpscale(Number(e.target.value))}
              >
                <option value={1}>1× Native</option>
                <option value={2}>2× Upscale</option>
              </select>
            </div>

            {upscale === 2 && (
              <div className="col-span-2">
                <label className="text-xs text-zinc-400">Upscaler Engine</label>
                <select
                  className="studio-input w-full mt-1 text-xs"
                  value={upscaler}
                  onChange={(e) => setUpscaler(e.target.value as UpscalerChoice)}
                >
                  <option value="realesrgan-anime">Real-ESRGAN Anime (Sharp 1080p)</option>
                  <option value="realesrgan-photo">Real-ESRGAN Photo</option>
                  <option value="lanczos">Lanczos + Unsharp (Fast)</option>
                </select>
              </div>
            )}

            <div>
              <label className="text-xs text-zinc-400">Target FPS</label>
              <select
                className="studio-input w-full mt-1 text-xs"
                value={fps}
                onChange={(e) => setFps(Number(e.target.value))}
              >
                <option value={16}>16 fps</option>
                <option value={24}>24 fps (Cinema)</option>
                <option value={30}>30 fps</option>
              </select>
            </div>
            <div>
              <label className="text-xs text-zinc-400">Frame Interpolation</label>
              <select
                className="studio-input w-full mt-1 text-xs"
                value={interpFps}
                onChange={(e) => setInterpFps(Number(e.target.value))}
              >
                <option value={0}>Off</option>
                <option value={48}>48 fps (MCI)</option>
                <option value={60}>60 fps (MCI)</option>
              </select>
            </div>
            <div>
              <label className="text-xs text-zinc-400">Transitions</label>
              <select
                className="studio-input w-full mt-1 text-xs"
                value={transition}
                onChange={(e) => setTransition(e.target.value)}
              >
                <option value="cut">Hard Cut</option>
                <option value="crossfade">Crossfade</option>
              </select>
            </div>
            <div>
              <label className="text-xs text-zinc-400">Codec / CRF</label>
              <div className="flex gap-1.5 mt-1">
                <select
                  className="studio-input text-xs flex-1"
                  value={codec}
                  onChange={(e) => setCodec(e.target.value)}
                >
                  <option value="libx264">H.264</option>
                  <option value="libx265">H.265</option>
                </select>
                <input
                  className="studio-input text-xs w-20 font-mono"
                  type="number"
                  min={12}
                  max={32}
                  value={crf}
                  onChange={(e) => setCrf(Number(e.target.value))}
                />
              </div>
            </div>
          </div>

          <div>
            <label className="text-xs text-zinc-400">Soundtrack</label>
            <select
              className="studio-input w-full mt-1 text-xs"
              value={audioId}
              onChange={(e) => setAudioId(e.target.value)}
            >
              <option value="">No Audio</option>
              {tracks.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.name} ({fmtDuration(t.duration_s)})
                </option>
              ))}
            </select>
          </div>

          {/* Inline Active Export Progress */}
          {activeExportJob && (
            <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 p-3 space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-amber-200 flex items-center gap-1.5">
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  {activeExportJob.stage ||
                    (activeExportJob.status === 'queued' ? 'Queued...' : 'Rendering MP4...')}
                </span>
                <span className="font-mono text-amber-300">
                  {Math.round((activeExportJob.progress || 0) * 100)}%
                </span>
              </div>
              <div className="h-1.5 rounded-full bg-zinc-900 overflow-hidden">
                <div
                  className="h-full bg-amber-400 transition-all duration-300"
                  style={{
                    width: `${Math.min(100, Math.max(4, Math.round((activeExportJob.progress || 0) * 100)))}%`,
                  }}
                />
              </div>
            </div>
          )}

          <button
            type="button"
            onClick={handleExport}
            disabled={submitting || exportPayloadClips.length === 0}
            className="btn-primary w-full"
          >
            {submitting ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Film className="h-4 w-4" />
            )}
            {submitting ? 'Queuing Export...' : 'Render Final MP4'}
          </button>
        </div>
      </div>

      <div className="lg:col-span-7">
        <div className="studio-panel p-4 space-y-3">
          <h3 className="text-sm font-semibold text-zinc-200">Completed Exports</h3>
          {exportsList.length === 0 ? (
            <p className="text-xs text-zinc-500 py-10 text-center">
              No exports yet. Add clips on the Music & Timeline tab or select Storyboard Shots, then render here.
            </p>
          ) : (
            <div className="space-y-3">
              {exportsList.map((ex) => (
                <div
                  key={ex.id}
                  className="rounded-lg border border-zinc-800 bg-zinc-900/70 p-3 space-y-2.5"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <span className="font-mono text-zinc-300">{ex.id}</span>
                    <span className="text-zinc-500">
                      {ex.status} · {fmtDuration(ex.duration_s)} · {fmtBytes(ex.size_bytes)}
                    </span>
                  </div>
                  {ex.status === 'failed' && ex.error && (
                    <p className="text-xs text-rose-400">{ex.error}</p>
                  )}
                  {ex.status === 'completed' && (
                    <>
                      <video
                        src={api.exportUrl(ex.id)}
                        controls
                        className="w-full rounded bg-black max-h-72"
                      />
                      <a
                        href={api.exportUrl(ex.id)}
                        download={`${ex.id}.mp4`}
                        className="btn-ghost text-xs inline-flex"
                      >
                        <Download className="h-3.5 w-3.5" /> Download MP4
                      </a>
                    </>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
