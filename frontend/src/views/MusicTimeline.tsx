import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDownToLine,
  Clock,
  Magnet,
  Music,
  Pause,
  Play,
  Plus,
  Save,
  Trash2,
  Upload,
  Wand2,
  X,
} from 'lucide-react';
import { api, fmtDuration } from '../api';
import type { Asset, AudioTrack, LyricSection, Scene, TimelineClip } from '../types';

interface Props {
  projectId: string;
  tracks: AudioTrack[];
  clips: TimelineClip[];
  assets: Asset[];
  lyrics: LyricSection[];
  scenes: Scene[];
  notify: (msg: string, tone?: 'info' | 'success' | 'error') => void;
  onRefresh: () => void;
}

function fmtPlayhead(sec: number): string {
  const safe = Math.max(0, Number.isFinite(sec) ? sec : 0);
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${s.toFixed(1).padStart(4, '0')}`;
}

export function MusicTimeline({
  projectId,
  tracks,
  clips,
  assets,
  lyrics,
  scenes,
  notify,
  onRefresh,
}: Props) {
  const [selectedTrackId, setSelectedTrackId] = useState<string | null>(tracks[0]?.id || null);
  const [newClipAsset, setNewClipAsset] = useState('');
  const [snapToBeat, setSnapToBeat] = useState(true);
  const [zoom, setZoom] = useState<1 | 2 | 4>(1);
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);

  const [selectedClipId, setSelectedClipId] = useState<string | null>(null);
  const [clipDraft, setClipDraft] = useState({
    start_s: 0,
    duration_s: 2,
    trim_start_s: 0,
    label: '',
  });

  const [shotDurationForScene, setShotDurationForScene] = useState(3.5);
  const [newLyric, setNewLyric] = useState({
    title: '',
    lyrics_text: '',
    start_s: 0,
    end_s: 15,
  });
  const [editingLyricId, setEditingLyricId] = useState<string | null>(null);
  const [lyricDraft, setLyricDraft] = useState({
    title: '',
    lyrics_text: '',
    start_s: 0,
    end_s: 0,
  });

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const track = tracks.find((t) => t.id === selectedTrackId) || tracks[0] || null;
  const usableAssets = useMemo(
    () => assets.filter((a) => a.kind === 'video' || a.kind === 'image'),
    [assets],
  );
  const assetMap = useMemo(() => {
    const map = new Map<string, Asset>();
    for (const a of assets) map.set(a.id, a);
    return map;
  }, [assets]);

  const totalDur = useMemo(
    () =>
      Math.max(
        track?.duration_s || 0,
        clips.reduce((m, c) => Math.max(m, c.start_s + c.duration_s), 0),
        lyrics.reduce((m, l) => Math.max(m, l.end_s || 0), 0),
        8,
      ),
    [track, clips, lyrics],
  );

  const activeClip = useMemo(() => {
    const sorted = [...clips].sort((a, b) => a.start_s - b.start_s);
    return (
      sorted.find((c) => currentTime >= c.start_s && currentTime < c.start_s + c.duration_s) ||
      null
    );
  }, [clips, currentTime]);

  const activeAsset = activeClip ? activeClip.asset || assetMap.get(activeClip.asset_id) || null : null;

  const activeLyric = useMemo(
    () =>
      lyrics.find((l) => currentTime >= l.start_s && currentTime < l.end_s) || null,
    [lyrics, currentTime],
  );

  useEffect(() => {
    if (!selectedTrackId && tracks.length) setSelectedTrackId(tracks[0].id);
  }, [tracks, selectedTrackId]);

  useEffect(() => {
    const sel = clips.find((c) => c.id === selectedClipId);
    if (sel) {
      setClipDraft({
        start_s: sel.start_s,
        duration_s: sel.duration_s,
        trim_start_s: sel.trim_start_s || 0,
        label: sel.label || '',
      });
    } else if (selectedClipId) {
      setSelectedClipId(null);
    }
  }, [selectedClipId, clips]);

  // Sync preview video element time & play state with audio playhead
  useEffect(() => {
    const video = videoRef.current;
    if (!video || !activeClip || activeAsset?.kind !== 'video') return;
    const desired = Math.max(0, (activeClip.trim_start_s || 0) + (currentTime - activeClip.start_s));
    if (Math.abs(video.currentTime - desired) > 0.22) {
      try {
        video.currentTime = desired;
      } catch {
        // Ignore seek error before metadata loads
      }
    }
    if (isPlaying) {
      video.play().catch(() => {});
    } else {
      video.pause();
    }
  }, [currentTime, isPlaying, activeClip, activeAsset]);

  // Draw waveform with shaded lyric sections, beats, transitions, and playhead
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = '#0c0c0f';
    ctx.fillRect(0, 0, W, H);

    const dur = Math.max(totalDur, 0.1);

    // Lyric section bands
    const bandColors = [
      'rgba(56, 189, 248, 0.10)',
      'rgba(245, 158, 11, 0.10)',
      'rgba(167, 139, 250, 0.10)',
      'rgba(52, 211, 153, 0.10)',
    ];
    lyrics.forEach((sec, idx) => {
      const x1 = (sec.start_s / dur) * W;
      const x2 = (sec.end_s / dur) * W;
      if (x2 <= x1) return;
      ctx.fillStyle = bandColors[idx % bandColors.length];
      ctx.fillRect(x1, 0, x2 - x1, H);
      ctx.fillStyle = 'rgba(228, 228, 231, 0.72)';
      ctx.font = '10px Inter, sans-serif';
      ctx.fillText(sec.title, x1 + 4, 13);
    });

    // Waveform bars
    if (track?.waveform?.length) {
      const wf = track.waveform;
      const trackDur = Math.max(track.duration_s, 0.1);
      const trackW = (trackDur / dur) * W;
      const barW = trackW / wf.length;
      for (let i = 0; i < wf.length; i++) {
        const amp = wf[i] * (H * 0.36);
        ctx.fillStyle = '#52525b';
        ctx.fillRect(i * barW, H / 2 - amp, Math.max(1, barW - 0.5), amp * 2);
      }
    }

    // Beat markers (amber)
    if (track?.beats?.length) {
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.45)';
      ctx.lineWidth = 1;
      for (const b of track.beats) {
        const x = (b / dur) * W;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
        ctx.stroke();
      }
    }

    // Transitions (sky blue)
    if (track?.transitions?.length) {
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
      ctx.lineWidth = 2;
      for (const tr of track.transitions) {
        const x = (tr / dur) * W;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, H);
        ctx.stroke();
      }
    }

    // Live playhead cursor (white)
    const playX = Math.min(W, Math.max(0, (currentTime / dur) * W));
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(playX, 0);
    ctx.lineTo(playX, H);
    ctx.stroke();
  }, [track, lyrics, totalDur, currentTime, zoom]);

  const seekTo = (timeS: number) => {
    const clamped = Math.max(0, Math.min(totalDur, timeS));
    setCurrentTime(clamped);
    if (audioRef.current) {
      audioRef.current.currentTime = clamped;
    }
  };

  const handleWaveformClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (!rect.width) return;
    const ratio = (e.clientX - rect.left) / rect.width;
    seekTo(ratio * totalDur);
  };

  const togglePlay = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) {
      audio.play().catch(() => {});
    } else {
      audio.pause();
    }
  };

  const nearestBeat = (t: number): number => {
    if (!track?.beats?.length) return t;
    let best = t;
    let bestDist = Infinity;
    for (const b of track.beats) {
      const d = Math.abs(b - t);
      if (d < bestDist) {
        bestDist = d;
        best = b;
      }
    }
    return best;
  };

  const handleUpload = async (file: File) => {
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('project_id', projectId);
      const created = await api.upload<AudioTrack>('/audio/upload', fd);
      setSelectedTrackId(created.id);
      notify(`Imported audio "${created.name}" (${created.bpm} BPM)`, 'success');
      onRefresh();
    } catch (err) {
      notify(`Audio upload failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const handleDemoBeat = async () => {
    try {
      const created = await api.post<AudioTrack>(
        `/audio/demo-beat?project_id=${projectId}&bpm=120&duration_s=8`,
      );
      setSelectedTrackId(created.id);
      notify('Synthesized 120 BPM demo beat', 'success');
      onRefresh();
    } catch (err) {
      notify(`Demo beat failed: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const pullStoryboardShots = async () => {
    try {
      await api.post(`/projects/${projectId}/storyboard-to-timeline`);
      notify('Pulled storyboard shots into timeline', 'success');
      onRefresh();
    } catch (err) {
      notify(`Failed to pull storyboard shots: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const addClip = async () => {
    const aid = newClipAsset || usableAssets[0]?.id;
    if (!aid) return;
    const asset = usableAssets.find((a) => a.id === aid);
    const end = clips.reduce((mx, c) => Math.max(mx, c.start_s + c.duration_s), 0);
    const start = Number((snapToBeat ? nearestBeat(end) : end).toFixed(2));
    const dur = asset?.kind === 'video' && asset.duration_s > 0.5 ? asset.duration_s : 3.5;
    try {
      await api.post('/timeline/clips', {
        project_id: projectId,
        asset_id: aid,
        start_s: start,
        duration_s: Number(dur.toFixed(2)),
        label: asset?.filename || 'Clip',
      });
      notify('Added clip to timeline', 'success');
      onRefresh();
    } catch (err) {
      notify(`Failed to add clip: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const saveClipInspector = async () => {
    if (!selectedClipId) return;
    try {
      await api.patch(`/timeline/clips/${selectedClipId}`, {
        start_s: Number(clipDraft.start_s),
        duration_s: Math.max(0.1, Number(clipDraft.duration_s)),
        trim_start_s: Math.max(0, Number(clipDraft.trim_start_s)),
        label: clipDraft.label,
      });
      notify('Timeline clip updated', 'success');
      onRefresh();
    } catch (err) {
      notify(`Failed to update clip: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const deleteClip = async (id: string) => {
    try {
      await api.del(`/timeline/clips/${id}`);
      if (selectedClipId === id) setSelectedClipId(null);
      notify('Removed clip from timeline', 'info');
      onRefresh();
    } catch (err) {
      notify(`Failed to delete clip: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const addLyricSection = async () => {
    if (!newLyric.title.trim()) return;
    try {
      await api.post('/lyrics', {
        project_id: projectId,
        title: newLyric.title.trim(),
        lyrics_text: newLyric.lyrics_text,
        start_s: Number(newLyric.start_s),
        end_s: Math.max(Number(newLyric.start_s) + 0.5, Number(newLyric.end_s)),
      });
      setNewLyric({
        title: '',
        lyrics_text: '',
        start_s: Number(newLyric.end_s),
        end_s: Number(newLyric.end_s) + 15,
      });
      notify('Added lyric section', 'success');
      onRefresh();
    } catch (err) {
      notify(`Failed to add lyric section: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const saveLyricSection = async (id: string) => {
    try {
      await api.patch(`/lyrics/${id}`, {
        title: lyricDraft.title.trim(),
        lyrics_text: lyricDraft.lyrics_text,
        start_s: Number(lyricDraft.start_s),
        end_s: Math.max(Number(lyricDraft.start_s) + 0.5, Number(lyricDraft.end_s)),
      });
      setEditingLyricId(null);
      notify('Lyric section saved', 'success');
      onRefresh();
    } catch (err) {
      notify(`Failed to save lyric section: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const deleteLyricSection = async (id: string) => {
    try {
      await api.del(`/lyrics/${id}`);
      notify('Lyric section deleted', 'info');
      onRefresh();
    } catch (err) {
      notify(`Failed to delete lyric section: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const lyricToScene = async (sec: LyricSection) => {
    try {
      await api.post(`/lyrics/${sec.id}/to-scene`, {
        shot_duration_s: Math.max(1, Number(shotDurationForScene) || 3.5),
      });
      notify(`Created storyboard scene from "${sec.title}"`, 'success');
      onRefresh();
    } catch (err) {
      notify(`Failed to create scene: ${err instanceof Error ? err.message : String(err)}`, 'error');
    }
  };

  const totalShotCount = scenes.reduce((sum, s) => sum + s.shots.length, 0);
  const trackWidthPercent = zoom * 100;

  return (
    <div className="space-y-5">
      {/* Top Bar */}
      <div className="studio-panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <label className="btn-primary cursor-pointer text-xs">
            <Upload className="h-3.5 w-3.5" /> Import Audio
            <input
              type="file"
              accept="audio/*"
              className="hidden"
              onChange={(e) => e.target.files?.[0] && handleUpload(e.target.files[0])}
            />
          </label>
          <button type="button" onClick={handleDemoBeat} className="btn-ghost text-xs">
            <Wand2 className="h-3.5 w-3.5 text-amber-400" /> Synthesize Demo Beat
          </button>
          <button
            type="button"
            onClick={pullStoryboardShots}
            disabled={totalShotCount === 0}
            className="btn-ghost text-xs disabled:opacity-45"
          >
            <ArrowDownToLine className="h-3.5 w-3.5 text-sky-400" /> Pull Storyboard Shots
          </button>
        </div>

        {tracks.length > 0 && (
          <select
            className="studio-input text-xs py-1.5"
            value={track?.id || ''}
            onChange={(e) => setSelectedTrackId(e.target.value)}
          >
            {tracks.map((t) => (
              <option key={t.id} value={t.id}>
                {t.name} — {t.bpm} BPM ({fmtDuration(t.duration_s)})
              </option>
            ))}
          </select>
        )}
      </div>

      {/* Synchronized Audio + Video Preview Monitor */}
      <div className="studio-panel p-4 grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
        <div className="lg:col-span-7 relative aspect-video rounded-lg overflow-hidden bg-black border border-zinc-800 flex items-center justify-center">
          {activeAsset ? (
            activeAsset.kind === 'video' ? (
              <video
                ref={videoRef}
                key={activeAsset.id}
                src={api.assetUrl(activeAsset.id)}
                muted
                playsInline
                className="h-full w-full object-contain"
              />
            ) : (
              <img
                src={api.assetUrl(activeAsset.id)}
                alt={activeClip?.label || 'Preview'}
                className="h-full w-full object-contain"
              />
            )
          ) : (
            <div className="text-center space-y-1 px-4">
              <p className="text-xs text-zinc-500">No clip at {fmtPlayhead(currentTime)}</p>
              <p className="text-[11px] text-zinc-600">
                Pull storyboard shots or add clips to preview synced playback.
              </p>
            </div>
          )}

          {/* Lyric Overlay */}
          {activeLyric && (
            <div className="absolute bottom-2 left-3 right-3 rounded-md bg-black/75 backdrop-blur-xs border border-zinc-700/60 px-3 py-1.5 text-center">
              <div className="text-[10px] uppercase tracking-wider text-amber-300 font-semibold">
                {activeLyric.title}
              </div>
              {activeLyric.lyrics_text && (
                <div className="text-xs text-zinc-100 line-clamp-2">{activeLyric.lyrics_text}</div>
              )}
            </div>
          )}
        </div>

        <div className="lg:col-span-5 space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <div className="text-xs text-zinc-400">Preview Monitor</div>
              <div className="text-sm font-semibold text-zinc-100 truncate">
                {activeClip ? activeClip.label : 'Timeline Playhead'}
              </div>
            </div>
            <div className="font-mono text-sm text-amber-300">
              {fmtPlayhead(currentTime)} <span className="text-zinc-500">/ {fmtPlayhead(totalDur)}</span>
            </div>
          </div>

          {track ? (
            <>
              <audio
                ref={audioRef}
                src={api.audioUrl(track.id)}
                onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                onPlay={() => setIsPlaying(true)}
                onPause={() => setIsPlaying(false)}
                onEnded={() => setIsPlaying(false)}
                controls
                className="w-full h-9"
              />
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <button type="button" onClick={togglePlay} className="btn-primary text-xs py-1.5 px-3">
                  {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {isPlaying ? 'Pause' : 'Play'}
                </button>
                <span className="rounded bg-amber-500/15 text-amber-300 border border-amber-500/30 px-2 py-0.5 font-mono">
                  {track.bpm} BPM
                </span>
                <span className="text-zinc-400">{track.beats?.length || 0} beats</span>
                <span className="text-sky-400">{track.transitions?.length || 0} transitions</span>
              </div>
            </>
          ) : (
            <div className="rounded-lg border border-dashed border-zinc-800 p-4 text-xs text-zinc-500">
              Import a soundtrack or synthesize a demo beat to unlock synced audio-video preview and beat detection.
            </div>
          )}
        </div>
      </div>

      {/* Waveform + Visual Timeline Track (Zoomable & Horizontally Scrollable) */}
      <div className="studio-panel p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-3">
            <h3 className="text-sm font-semibold text-zinc-200 flex items-center gap-1.5">
              <Music className="h-4 w-4 text-amber-400" /> Waveform & Sequence Timeline
            </h3>
            <div className="flex items-center rounded-md border border-zinc-800 bg-zinc-950 p-0.5 text-[11px]">
              {([1, 2, 4] as const).map((z) => (
                <button
                  key={z}
                  type="button"
                  onClick={() => setZoom(z)}
                  className={`px-2 py-0.5 rounded cursor-pointer font-mono ${
                    zoom === z ? 'bg-amber-500 text-zinc-950 font-semibold' : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {z}×
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="flex items-center gap-1.5 text-xs text-zinc-400 cursor-pointer">
              <input
                type="checkbox"
                checked={snapToBeat}
                onChange={(e) => setSnapToBeat(e.target.checked)}
              />
              Snap to beat
            </label>
            <select
              className="studio-input text-xs py-1.5 max-w-[240px]"
              value={newClipAsset}
              onChange={(e) => setNewClipAsset(e.target.value)}
            >
              <option value="">Select clip or image...</option>
              {usableAssets.map((a) => (
                <option key={a.id} value={a.id}>
                  [{a.kind}] {a.filename} ({a.duration_s ? `${a.duration_s.toFixed(1)}s` : 'img'})
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={addClip}
              disabled={usableAssets.length === 0}
              className="btn-ghost text-xs py-1.5"
            >
              <Plus className="h-3.5 w-3.5" /> Add Clip
            </button>
          </div>
        </div>

        <div className="overflow-x-auto pb-2">
          <div style={{ width: `${trackWidthPercent}%`, minWidth: '100%' }} className="space-y-2">
            {/* Click-to-seek waveform */}
            <canvas
              ref={canvasRef}
              width={Math.round(1200 * zoom)}
              height={116}
              onClick={handleWaveformClick}
              className="w-full h-28 rounded-lg border border-zinc-800 cursor-crosshair block"
            />

            {/* Visual clip track */}
            <div className="relative h-20 rounded-lg bg-zinc-950 border border-zinc-800 overflow-hidden">
              {clips.map((c) => {
                const left = `${(c.start_s / totalDur) * 100}%`;
                const width = `${Math.max(2.2, (c.duration_s / totalDur) * 100)}%`;
                const isSelected = c.id === selectedClipId;
                return (
                  <div
                    key={c.id}
                    onClick={() => {
                      setSelectedClipId(c.id);
                      seekTo(c.start_s);
                    }}
                    style={{ left, width }}
                    className={`absolute top-2 bottom-2 rounded-md border px-2 py-1 flex flex-col justify-between overflow-hidden cursor-pointer transition-colors ${
                      isSelected
                        ? 'border-amber-400 bg-amber-500/30 ring-1 ring-amber-400/60'
                        : 'border-amber-500/45 bg-amber-500/15 hover:bg-amber-500/25'
                    }`}
                  >
                    <div className="text-[11px] font-medium text-amber-100 truncate">{c.label}</div>
                    <div className="text-[10px] text-amber-200/75 font-mono truncate">
                      {c.start_s.toFixed(1)}s · {c.duration_s.toFixed(1)}s
                    </div>
                  </div>
                );
              })}

              {/* Playhead overlay */}
              <div
                className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-white/90"
                style={{ left: `${Math.min(100, Math.max(0, (currentTime / totalDur) * 100))}%` }}
              />

              {clips.length === 0 && (
                <div className="h-full flex items-center justify-center text-xs text-zinc-600">
                  Timeline empty — click &ldquo;Pull Storyboard Shots&rdquo; or add generated assets above.
                </div>
              )}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap gap-4 text-[11px] text-zinc-500">
          <span>Amber lines: beats</span>
          <span className="text-sky-400">Blue lines: transitions / drops</span>
          <span>Shaded bands: lyric sections</span>
          <span>White bar: live playhead (click waveform to seek)</span>
        </div>

        {/* Inline Clip Inspector Bar */}
        {selectedClipId && (
          <div className="rounded-lg border border-amber-500/40 bg-zinc-900/90 p-3 flex flex-wrap items-end gap-3">
            <div className="flex flex-col gap-1 flex-1 min-w-[160px]">
              <label className="text-[10px] text-zinc-400 uppercase tracking-wider">Label</label>
              <input
                className="studio-input text-xs py-1.5"
                value={clipDraft.label}
                onChange={(e) => setClipDraft((d) => ({ ...d, label: e.target.value }))}
              />
            </div>
            <div className="flex flex-col gap-1 w-24">
              <label className="text-[10px] text-zinc-400 uppercase tracking-wider">Start (s)</label>
              <input
                type="number"
                step={0.1}
                min={0}
                className="studio-input text-xs py-1.5 font-mono"
                value={clipDraft.start_s}
                onChange={(e) => setClipDraft((d) => ({ ...d, start_s: Number(e.target.value) }))}
              />
            </div>
            <div className="flex flex-col gap-1 w-24">
              <label className="text-[10px] text-zinc-400 uppercase tracking-wider">Duration (s)</label>
              <input
                type="number"
                step={0.1}
                min={0.1}
                className="studio-input text-xs py-1.5 font-mono"
                value={clipDraft.duration_s}
                onChange={(e) => setClipDraft((d) => ({ ...d, duration_s: Number(e.target.value) }))}
              />
            </div>
            <div className="flex flex-col gap-1 w-24">
              <label className="text-[10px] text-zinc-400 uppercase tracking-wider">Trim In (s)</label>
              <input
                type="number"
                step={0.1}
                min={0}
                className="studio-input text-xs py-1.5 font-mono"
                value={clipDraft.trim_start_s}
                onChange={(e) => setClipDraft((d) => ({ ...d, trim_start_s: Number(e.target.value) }))}
              />
            </div>
            <button
              type="button"
              onClick={() =>
                setClipDraft((d) => ({
                  ...d,
                  start_s: Number(nearestBeat(d.start_s).toFixed(2)),
                }))
              }
              className="btn-ghost text-xs py-1.5"
              title="Snap start time to nearest detected beat"
            >
              <Magnet className="h-3.5 w-3.5 text-amber-400" /> Snap to Beat
            </button>
            <button type="button" onClick={saveClipInspector} className="btn-primary text-xs py-1.5">
              <Save className="h-3.5 w-3.5" /> Save
            </button>
            <button
              type="button"
              onClick={() => deleteClip(selectedClipId)}
              className="btn-ghost text-xs py-1.5 text-rose-400 hover:border-rose-500/50"
            >
              <Trash2 className="h-3.5 w-3.5" /> Delete
            </button>
            <button
              type="button"
              onClick={() => setSelectedClipId(null)}
              className="btn-ghost p-1.5"
              title="Close inspector"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>

      {/* Lyrics & Song Sections Panel */}
      <div className="studio-panel p-4 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-zinc-200">Lyrics & Song Sections</h3>
            <p className="text-xs text-zinc-500">
              Timestamp verses and choruses using the live playhead, then chunk any section straight into storyboard shots.
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs text-zinc-400">
            <span>Shot chunk duration:</span>
            <input
              type="number"
              step={0.5}
              min={1}
              max={15}
              className="studio-input text-xs py-1 w-16 text-right font-mono"
              value={shotDurationForScene}
              onChange={(e) => setShotDurationForScene(Number(e.target.value))}
            />
            <span>s</span>
          </div>
        </div>

        {/* Add new lyric section */}
        <div className="rounded-lg border border-zinc-800 bg-zinc-950/60 p-3 space-y-2.5">
          <div className="grid grid-cols-1 md:grid-cols-12 gap-2.5">
            <input
              className="studio-input text-xs py-1.5 md:col-span-3"
              placeholder="Section title (e.g. Chorus 1)"
              value={newLyric.title}
              onChange={(e) => setNewLyric((l) => ({ ...l, title: e.target.value }))}
            />
            <input
              className="studio-input text-xs py-1.5 md:col-span-5"
              placeholder="Lyrics text..."
              value={newLyric.lyrics_text}
              onChange={(e) => setNewLyric((l) => ({ ...l, lyrics_text: e.target.value }))}
            />
            <div className="md:col-span-2 flex items-center gap-1">
              <input
                type="number"
                step={0.1}
                min={0}
                className="studio-input text-xs py-1.5 w-full min-w-[72px] font-mono"
                value={newLyric.start_s}
                onChange={(e) => setNewLyric((l) => ({ ...l, start_s: Number(e.target.value) }))}
              />
              <button
                type="button"
                onClick={() =>
                  setNewLyric((l) => ({ ...l, start_s: Number(currentTime.toFixed(1)) }))
                }
                className="btn-ghost text-[10px] px-2 py-1.5 shrink-0"
                title="Capture live playhead as start time"
              >
                Set
              </button>
            </div>
            <div className="md:col-span-2 flex items-center gap-1">
              <input
                type="number"
                step={0.1}
                min={0}
                className="studio-input text-xs py-1.5 w-full min-w-[72px] font-mono"
                value={newLyric.end_s}
                onChange={(e) => setNewLyric((l) => ({ ...l, end_s: Number(e.target.value) }))}
              />
              <button
                type="button"
                onClick={() =>
                  setNewLyric((l) => ({ ...l, end_s: Number(currentTime.toFixed(1)) }))
                }
                className="btn-ghost text-[10px] px-2 py-1.5 shrink-0"
                title="Capture live playhead as end time"
              >
                Set
              </button>
            </div>
          </div>
          <div className="flex justify-end">
            <button type="button" onClick={addLyricSection} className="btn-primary text-xs py-1.5">
              <Plus className="h-3.5 w-3.5" /> Add Section
            </button>
          </div>
        </div>

        {/* Existing sections */}
        {lyrics.length === 0 ? (
          <p className="text-xs text-zinc-500 py-6 text-center border border-dashed border-zinc-800 rounded-lg">
            No lyric sections yet. Add Intro, Verse, or Chorus markers above.
          </p>
        ) : (
          <div className="space-y-2.5">
            {lyrics.map((sec) => {
              const isEditing = editingLyricId === sec.id;
              return (
                <div
                  key={sec.id}
                  className="rounded-lg border border-zinc-800 bg-zinc-900/50 p-3 flex flex-col gap-2.5"
                >
                  {isEditing ? (
                    <>
                      <div className="grid grid-cols-1 md:grid-cols-12 gap-2">
                        <input
                          className="studio-input text-xs py-1.5 md:col-span-3"
                          value={lyricDraft.title}
                          onChange={(e) => setLyricDraft((d) => ({ ...d, title: e.target.value }))}
                        />
                        <input
                          className="studio-input text-xs py-1.5 md:col-span-5"
                          value={lyricDraft.lyrics_text}
                          onChange={(e) =>
                            setLyricDraft((d) => ({ ...d, lyrics_text: e.target.value }))
                          }
                        />
                        <div className="md:col-span-2 flex gap-1">
                          <input
                            type="number"
                            step={0.1}
                            className="studio-input text-xs py-1.5 w-full font-mono"
                            value={lyricDraft.start_s}
                            onChange={(e) =>
                              setLyricDraft((d) => ({ ...d, start_s: Number(e.target.value) }))
                            }
                          />
                          <button
                            type="button"
                            onClick={() =>
                              setLyricDraft((d) => ({ ...d, start_s: Number(currentTime.toFixed(1)) }))
                            }
                            className="btn-ghost text-[10px] px-1.5 shrink-0"
                          >
                            In
                          </button>
                        </div>
                        <div className="md:col-span-2 flex gap-1">
                          <input
                            type="number"
                            step={0.1}
                            className="studio-input text-xs py-1.5 w-full font-mono"
                            value={lyricDraft.end_s}
                            onChange={(e) =>
                              setLyricDraft((d) => ({ ...d, end_s: Number(e.target.value) }))
                            }
                          />
                          <button
                            type="button"
                            onClick={() =>
                              setLyricDraft((d) => ({ ...d, end_s: Number(currentTime.toFixed(1)) }))
                            }
                            className="btn-ghost text-[10px] px-1.5 shrink-0"
                          >
                            Out
                          </button>
                        </div>
                      </div>
                      <div className="flex justify-end gap-2">
                        <button
                          type="button"
                          onClick={() => setEditingLyricId(null)}
                          className="btn-ghost text-xs py-1"
                        >
                          Cancel
                        </button>
                        <button
                          type="button"
                          onClick={() => saveLyricSection(sec.id)}
                          className="btn-primary text-xs py-1"
                        >
                          <Save className="h-3.5 w-3.5" /> Save
                        </button>
                      </div>
                    </>
                  ) : (
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="min-w-0 flex-1 space-y-0.5">
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => seekTo(sec.start_s)}
                            className="text-xs font-mono text-amber-300 hover:underline inline-flex items-center gap-1 cursor-pointer"
                          >
                            <Clock className="h-3 w-3" />
                            {fmtPlayhead(sec.start_s)}–{fmtPlayhead(sec.end_s)}
                          </button>
                          <span className="text-xs font-semibold text-zinc-100">{sec.title}</span>
                          <span className="text-[11px] text-zinc-500 font-mono">
                            ({Math.max(0, sec.end_s - sec.start_s).toFixed(1)}s)
                          </span>
                        </div>
                        {sec.lyrics_text && (
                          <p className="text-xs text-zinc-400 line-clamp-2">{sec.lyrics_text}</p>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => {
                            setEditingLyricId(sec.id);
                            setLyricDraft({
                              title: sec.title,
                              lyrics_text: sec.lyrics_text || '',
                              start_s: sec.start_s,
                              end_s: sec.end_s,
                            });
                          }}
                          className="btn-ghost text-[11px] py-1 px-2.5"
                        >
                          Edit
                        </button>
                        <button
                          type="button"
                          onClick={() => lyricToScene(sec)}
                          className="btn-primary text-[11px] py-1 px-2.5"
                        >
                          → Create Scene
                        </button>
                        <button
                          type="button"
                          onClick={() => deleteLyricSection(sec.id)}
                          className="btn-ghost p-1.5 text-zinc-400 hover:text-rose-400"
                          title="Delete section"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
