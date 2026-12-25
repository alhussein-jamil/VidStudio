import { useState } from 'react';
import { Columns2, Copy, Film, Scissors, Search, Trash2, Upload, X } from 'lucide-react';
import { api, fmtBytes } from '../api';
import type { Asset } from '../types';

interface Props {
  projectId: string;
  assets: Asset[];
  notify: (msg: string, tone?: 'info' | 'success' | 'error') => void;
  onSendToVideo: (assetId: string) => void;
  onRefresh: () => void;
}

export function AssetLibrary({ projectId, assets, notify, onSendToVideo, onRefresh }: Props) {
  const [filter, setFilter] = useState<'all' | 'image' | 'video' | 'export'>('all');
  const [query, setQuery] = useState('');
  const [selected, setSelected] = useState<Asset | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [uploading, setUploading] = useState(false);
  const [extractingId, setExtractingId] = useState<string | null>(null);

  const filtered = assets.filter((a) => {
    if (filter !== 'all' && a.kind !== filter) return false;
    if (query.trim()) {
      const q = query.toLowerCase();
      return (
        (a.prompt || '').toLowerCase().includes(q) ||
        (a.filename || '').toLowerCase().includes(q) ||
        (a.model_id || '').toLowerCase().includes(q)
      );
    }
    return true;
  });

  const totalBytes = assets.reduce((s, a) => s + (a.size_bytes || 0), 0);

  const toggleCompare = (id: string) => {
    setCompareIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : prev.length >= 2 ? [prev[1], id] : [...prev, id]
    );
  };

  const handleUploadMedia = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    try {
      for (const file of Array.from(files)) {
        const fd = new FormData();
        fd.append('file', file);
        fd.append('project_id', projectId);
        await api.upload<Asset>('/assets/upload', fd);
      }
      notify(`Uploaded ${files.length} media file${files.length === 1 ? '' : 's'}`, 'success');
      onRefresh();
    } catch (e) {
      notify(`Media upload failed: ${String(e)}`, 'error');
    } finally {
      setUploading(false);
    }
  };

  const handleExtractFrames = async (asset: Asset) => {
    setExtractingId(asset.id);
    try {
      await api.post(`/assets/${asset.id}/extract-frames`, { count: 6 });
      notify(`Extracted 6 frames from "${asset.filename}"`, 'success');
      onRefresh();
    } catch (e) {
      notify(`Frame extraction failed: ${String(e)}`, 'error');
    } finally {
      setExtractingId(null);
    }
  };

  const handleCopyParams = async (asset: Asset) => {
    const json = JSON.stringify(
      { model_id: asset.model_id, seed: asset.seed, prompt: asset.prompt, params: asset.params, metrics: asset.metrics },
      null,
      2
    );
    try {
      await navigator.clipboard.writeText(json);
      notify('Copied params JSON to clipboard', 'success');
    } catch {
      notify('Could not access clipboard', 'error');
    }
  };

  const del = async (id: string) => {
    try {
      await api.del(`/assets/${id}`);
      if (selected?.id === id) setSelected(null);
      notify('Asset deleted', 'info');
      onRefresh();
    } catch (e) {
      notify(`Failed to delete asset: ${String(e)}`, 'error');
    }
  };

  const compareAssets = compareIds.map((id) => assets.find((a) => a.id === id)).filter(Boolean) as Asset[];

  return (
    <div className="space-y-4">
      <div className="studio-panel p-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-1.5">
          {(['all', 'image', 'video', 'export'] as const).map((k) => (
            <button
              key={k}
              type="button"
              onClick={() => setFilter(k)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium capitalize cursor-pointer ${
                filter === k
                  ? 'bg-amber-500 text-zinc-950'
                  : 'bg-zinc-900 text-zinc-400 hover:text-zinc-200 border border-zinc-800'
              }`}
            >
              {k}
            </button>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <label className={`btn-primary text-xs py-1.5 px-3 cursor-pointer ${uploading ? 'opacity-60 pointer-events-none' : ''}`}>
            <Upload className="h-3.5 w-3.5" />
            {uploading ? 'Uploading...' : 'Upload Media'}
            <input
              type="file"
              accept="image/*,video/*"
              multiple
              className="hidden"
              onChange={(e) => {
                handleUploadMedia(e.target.files);
                e.target.value = '';
              }}
            />
          </label>
          <div className="relative">
            <Search className="h-3.5 w-3.5 text-zinc-500 absolute left-2.5 top-1/2 -translate-y-1/2" />
            <input
              className="studio-input pl-8 py-1.5 text-xs w-48"
              placeholder="Search prompt or model..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <span className="text-xs text-zinc-500 font-mono">
            {assets.length} items · {fmtBytes(totalBytes)}
          </span>
        </div>
      </div>

      {compareAssets.length === 2 && (
        <div className="studio-panel p-4 space-y-3 border-amber-500/40">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-amber-200 flex items-center gap-1.5">
              <Columns2 className="h-4 w-4" /> Side-by-Side Comparison
            </span>
            <button type="button" onClick={() => setCompareIds([])} className="btn-ghost text-xs py-1 px-2">
              Clear
            </button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {compareAssets.map((a) => (
              <div key={a.id} className="rounded-lg overflow-hidden border border-zinc-800 bg-black">
                {a.kind === 'image' ? (
                  <img src={api.assetUrl(a.id)} alt={a.filename} className="w-full aspect-video object-contain" />
                ) : (
                  <video src={api.assetUrl(a.id)} controls loop muted className="w-full aspect-video" />
                )}
                <div className="p-2 bg-zinc-900 text-xs flex justify-between text-zinc-300">
                  <span>
                    {a.model_id} · seed {a.seed ?? '—'}
                  </span>
                  <span className="font-mono text-zinc-500">
                    {a.width}x{a.height}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
        {filtered.map((a) => {
          const inCompare = compareIds.includes(a.id);
          return (
            <div
              key={a.id}
              onClick={() => setSelected(a)}
              className={`group rounded-lg overflow-hidden border bg-zinc-900/70 cursor-pointer transition ${
                inCompare ? 'border-amber-500' : 'border-zinc-800 hover:border-zinc-600'
              }`}
            >
              <div className="aspect-video bg-black relative">
                {a.kind === 'image' ? (
                  <img src={api.assetUrl(a.id)} alt={a.filename} className="h-full w-full object-cover" />
                ) : (
                  <video src={api.assetUrl(a.id)} muted className="h-full w-full object-cover" />
                )}
                <span className="absolute top-1.5 left-1.5 rounded bg-black/75 px-1.5 py-0.5 text-[10px] uppercase text-zinc-300">
                  {a.kind}
                </span>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    toggleCompare(a.id);
                  }}
                  className={`absolute top-1.5 right-1.5 rounded px-1.5 py-0.5 text-[10px] border cursor-pointer ${
                    inCompare ? 'bg-amber-500 text-zinc-950 border-amber-400' : 'bg-black/75 text-zinc-300 border-zinc-700'
                  }`}
                >
                  A/B
                </button>
                <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/85 to-transparent p-1.5 flex items-center justify-end gap-1 opacity-0 group-hover:opacity-100 transition">
                  {a.kind === 'image' && (
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onSendToVideo(a.id);
                      }}
                      className="inline-flex items-center gap-1 rounded bg-amber-500 px-2 py-1 text-[10px] font-semibold text-zinc-950 cursor-pointer"
                    >
                      <Film className="h-3 w-3" /> Use in Video
                    </button>
                  )}
                  {a.kind === 'video' && (
                    <button
                      type="button"
                      disabled={extractingId === a.id}
                      onClick={(e) => {
                        e.stopPropagation();
                        handleExtractFrames(a);
                      }}
                      className="inline-flex items-center gap-1 rounded bg-zinc-900/95 border border-zinc-700 px-2 py-1 text-[10px] text-zinc-100 hover:border-amber-500 cursor-pointer"
                    >
                      <Scissors className="h-3 w-3" /> {extractingId === a.id ? 'Extracting...' : 'Extract 6 Frames'}
                    </button>
                  )}
                </div>
              </div>
              <div className="p-2.5 flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <p className="text-xs text-zinc-200 truncate">{a.prompt || a.filename}</p>
                  <p className="text-[10px] text-zinc-500 font-mono">
                    {a.model_id} · {a.width}x{a.height}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    del(a.id);
                  }}
                  className="text-zinc-500 hover:text-rose-400 p-1 cursor-pointer"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          );
        })}
      </div>

      {selected && (
        <div
          className="fixed inset-0 bg-black/75 backdrop-blur-sm z-50 flex items-center justify-center p-4"
          onClick={() => setSelected(null)}
        >
          <div
            className="studio-panel max-w-3xl w-full p-5 space-y-4 max-h-[90vh] overflow-y-auto"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between gap-3">
              <h3 className="text-sm font-semibold text-zinc-100 truncate">{selected.filename}</h3>
              <button
                type="button"
                onClick={() => setSelected(null)}
                className="text-zinc-400 hover:text-white cursor-pointer"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            {selected.kind === 'image' ? (
              <img
                src={api.assetUrl(selected.id)}
                alt={selected.filename}
                className="w-full max-h-[50vh] object-contain bg-black rounded-lg"
              />
            ) : (
              <video src={api.assetUrl(selected.id)} controls loop className="w-full max-h-[50vh] bg-black rounded-lg" />
            )}

            <div className="flex flex-wrap items-center gap-2">
              {selected.kind === 'image' && (
                <button
                  type="button"
                  onClick={() => {
                    onSendToVideo(selected.id);
                    setSelected(null);
                  }}
                  className="btn-primary text-xs py-1.5 px-3"
                >
                  <Film className="h-3.5 w-3.5" /> Use in Video
                </button>
              )}
              {selected.kind === 'video' && (
                <button
                  type="button"
                  disabled={extractingId === selected.id}
                  onClick={() => handleExtractFrames(selected)}
                  className="btn-primary text-xs py-1.5 px-3"
                >
                  <Scissors className="h-3.5 w-3.5" />{' '}
                  {extractingId === selected.id ? 'Extracting...' : 'Extract 6 Frames'}
                </button>
              )}
              <button
                type="button"
                onClick={() => handleCopyParams(selected)}
                className="btn-ghost text-xs py-1.5 px-3"
              >
                <Copy className="h-3.5 w-3.5" /> Copy Params JSON
              </button>
            </div>

            <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-xs">
              <div className="rounded bg-zinc-900 p-2">
                <span className="text-zinc-500 block">Model</span>
                {selected.model_id}
              </div>
              <div className="rounded bg-zinc-900 p-2">
                <span className="text-zinc-500 block">Seed</span>
                {selected.seed ?? '—'}
              </div>
              <div className="rounded bg-zinc-900 p-2">
                <span className="text-zinc-500 block">Resolution</span>
                {selected.width}x{selected.height}
              </div>
              <div className="rounded bg-zinc-900 p-2">
                <span className="text-zinc-500 block">Size</span>
                {fmtBytes(selected.size_bytes)}
              </div>
            </div>
            {selected.prompt && <p className="text-xs text-zinc-300 bg-zinc-900 rounded p-2.5">{selected.prompt}</p>}
            <pre className="text-[11px] text-zinc-400 bg-zinc-950 rounded p-2.5 overflow-x-auto">
              {JSON.stringify({ params: selected.params, metrics: selected.metrics }, null, 2)}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}
