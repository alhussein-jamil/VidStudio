import { useState } from 'react';
import { Check, Film, Pencil, Plus, Sparkles, Star, Trash2, Upload, User, X } from 'lucide-react';
import { api } from '../api';
import type { Asset, Character, Job, Project } from '../types';

interface Props {
  projectId: string;
  currentProject: Project | null;
  characters: Character[];
  assets: Asset[];
  jobs: Job[];
  notify: (msg: string, tone?: 'info' | 'success' | 'error') => void;
  onRefresh: () => void;
}

const SHEET_MODES = [
  {
    label: 'Anime Sheet',
    suffix:
      'clean anime character design sheet, multiple angles front side back, cel-shaded lineart, neutral studio background, consistent proportions',
  },
  { label: 'Portrait', suffix: 'close-up cinematic portrait, neutral expression, soft studio key light' },
  {
    label: 'Turnaround',
    suffix: 'character turnaround sheet showing front, side, and back views on dark neutral studio backdrop',
  },
  { label: 'Expressions', suffix: 'expression sheet showing determined, smiling, surprised, and focused faces' },
  { label: 'Full Pose', suffix: 'full body action pose, dynamic silhouette, cinematic rim lighting' },
];

export function CharacterStudio({ projectId, currentProject, characters, assets, jobs, notify, onRefresh }: Props) {
  const [name, setName] = useState('');
  const [appearance, setAppearance] = useState('');
  const [outfit, setOutfit] = useState('');
  const [style, setStyle] = useState('');
  const [creating, setCreating] = useState(false);

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState({ name: '', appearance_prompt: '', outfit_prompt: '', style_prompt: '' });

  const [extractCharId, setExtractCharId] = useState<string | null>(null);
  const [selectedVideoId, setSelectedVideoId] = useState('');
  const [extracting, setExtracting] = useState(false);

  const videoAssets = assets.filter((a) => a.kind === 'video');

  const handleCreate = async () => {
    if (!name.trim()) return;
    setCreating(true);
    try {
      await api.post('/characters', {
        project_id: projectId,
        name: name.trim(),
        appearance_prompt: appearance,
        outfit_prompt: outfit,
        style_prompt: style,
      });
      setName('');
      setAppearance('');
      setOutfit('');
      setStyle('');
      notify(`Created character "${name.trim()}"`, 'success');
      onRefresh();
    } catch (e) {
      notify(`Failed to create character: ${String(e)}`, 'error');
    } finally {
      setCreating(false);
    }
  };

  const startEdit = (ch: Character) => {
    setEditingId(ch.id);
    setEditDraft({
      name: ch.name || '',
      appearance_prompt: ch.appearance_prompt || '',
      outfit_prompt: ch.outfit_prompt || '',
      style_prompt: ch.style_prompt || '',
    });
  };

  const saveEdit = async (id: string) => {
    if (!editDraft.name.trim()) return;
    try {
      await api.patch(`/characters/${id}`, {
        name: editDraft.name.trim(),
        appearance_prompt: editDraft.appearance_prompt,
        outfit_prompt: editDraft.outfit_prompt,
        style_prompt: editDraft.style_prompt,
      });
      setEditingId(null);
      notify(`Updated character "${editDraft.name.trim()}"`, 'success');
      onRefresh();
    } catch (e) {
      notify(`Failed to update character: ${String(e)}`, 'error');
    }
  };

  const handleGenSheet = async (ch: Character, label: string, suffix: string) => {
    const prompt = [
      currentProject?.style_prompt,
      ch.style_prompt,
      ch.appearance_prompt,
      ch.outfit_prompt,
      suffix,
    ]
      .filter(Boolean)
      .join(', ');
    try {
      await api.post('/generate/image', {
        project_id: projectId,
        model_id: 'flux2-klein-4b',
        preset: 'balanced',
        prompt,
        character_id: ch.id,
        ref_label: label.toLowerCase(),
        reference_asset_ids: ch.primary_asset_id ? [ch.primary_asset_id] : [],
        tags: ['character', ch.name.toLowerCase()],
      });
      notify(`Queued ${label} for ${ch.name}`, 'info');
      onRefresh();
    } catch (e) {
      notify(`Failed to queue ${label}: ${String(e)}`, 'error');
    }
  };

  const handleUploadPhotos = async (ch: Character, files: FileList | null) => {
    if (!files || files.length === 0) return;
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append('files', f));
    try {
      await api.upload(`/characters/${ch.id}/upload-photos`, fd);
      notify(`Uploaded ${files.length} photo${files.length === 1 ? '' : 's'} for ${ch.name}`, 'success');
      onRefresh();
    } catch (e) {
      notify(`Photo upload failed: ${String(e)}`, 'error');
    }
  };

  const handleSetPrimary = async (ch: Character, assetId: string) => {
    try {
      await api.post(`/characters/${ch.id}/primary/${assetId}`);
      notify(`Updated primary reference for ${ch.name}`, 'success');
      onRefresh();
    } catch (e) {
      notify(`Failed to set primary ref: ${String(e)}`, 'error');
    }
  };

  const handleDeleteRef = async (chId: string, refId: string) => {
    try {
      await api.del(`/characters/${chId}/refs/${refId}`);
      notify('Removed reference image', 'info');
      onRefresh();
    } catch (e) {
      notify(`Failed to remove reference: ${String(e)}`, 'error');
    }
  };

  const handleExtractFromExisting = async () => {
    if (!extractCharId || !selectedVideoId) return;
    setExtracting(true);
    try {
      await api.post(`/assets/${selectedVideoId}/extract-frames`, {
        character_id: extractCharId,
        count: 6,
      });
      notify('Extracted 6 reference frames from video', 'success');
      setExtractCharId(null);
      setSelectedVideoId('');
      onRefresh();
    } catch (e) {
      notify(`Frame extraction failed: ${String(e)}`, 'error');
    } finally {
      setExtracting(false);
    }
  };

  const handleUploadAndExtract = async (file: File | undefined) => {
    if (!extractCharId || !file) return;
    setExtracting(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('project_id', projectId);
      const uploaded = await api.upload<Asset>('/assets/upload', fd);
      await api.post(`/assets/${uploaded.id}/extract-frames`, {
        character_id: extractCharId,
        count: 6,
      });
      notify(`Uploaded video and extracted 6 frames`, 'success');
      setExtractCharId(null);
      setSelectedVideoId('');
      onRefresh();
    } catch (e) {
      notify(`Video upload/extraction failed: ${String(e)}`, 'error');
    } finally {
      setExtracting(false);
    }
  };

  const handleDelete = async (id: string, charName: string) => {
    try {
      await api.del(`/characters/${id}`);
      notify(`Deleted character "${charName}"`, 'info');
      onRefresh();
    } catch (e) {
      notify(`Failed to delete character: ${String(e)}`, 'error');
    }
  };

  return (
    <div className="space-y-5">
      <div className="studio-panel p-4 space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-zinc-100">Create Consistent Character</h2>
          {currentProject?.style_prompt && (
            <span className="text-[11px] text-amber-300/90 truncate max-w-md">
              Project style auto-prepended on sheet generation
            </span>
          )}
        </div>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
          <input
            className="studio-input"
            placeholder="Character name"
            value={name}
            onChange={(e) => setName(e.target.value)}
          />
          <input
            className="studio-input"
            placeholder="Appearance (face, hair, age)"
            value={appearance}
            onChange={(e) => setAppearance(e.target.value)}
          />
          <input
            className="studio-input"
            placeholder="Outfit & props"
            value={outfit}
            onChange={(e) => setOutfit(e.target.value)}
          />
          <input
            className="studio-input"
            placeholder="Style override (optional)"
            value={style}
            onChange={(e) => setStyle(e.target.value)}
          />
        </div>
        <button type="button" onClick={handleCreate} disabled={creating || !name.trim()} className="btn-primary">
          <Plus className="h-4 w-4" /> Add Character
        </button>
      </div>

      {characters.length === 0 ? (
        <div className="studio-panel p-10 text-center text-zinc-500 flex flex-col items-center gap-2">
          <User className="h-8 w-8 opacity-40" />
          <p className="text-sm">
            No characters yet. Create one above, upload photos, extract video frames, or generate sheets.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {characters.map((ch) => {
            const isEditing = editingId === ch.id;
            const activeJob = jobs.find(
              (j) =>
                (j.status === 'running' || j.status === 'queued') &&
                String((j.payload as Record<string, unknown>)?.character_id || '') === ch.id
            );

            return (
              <div key={ch.id} className="studio-panel p-4 space-y-3">
                {isEditing ? (
                  <div className="space-y-2.5">
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      <input
                        className="studio-input text-xs py-1.5"
                        value={editDraft.name}
                        onChange={(e) => setEditDraft((d) => ({ ...d, name: e.target.value }))}
                        placeholder="Character name"
                      />
                      <input
                        className="studio-input text-xs py-1.5"
                        value={editDraft.style_prompt}
                        onChange={(e) => setEditDraft((d) => ({ ...d, style_prompt: e.target.value }))}
                        placeholder="Style prompt"
                      />
                      <input
                        className="studio-input text-xs py-1.5"
                        value={editDraft.appearance_prompt}
                        onChange={(e) => setEditDraft((d) => ({ ...d, appearance_prompt: e.target.value }))}
                        placeholder="Appearance traits"
                      />
                      <input
                        className="studio-input text-xs py-1.5"
                        value={editDraft.outfit_prompt}
                        onChange={(e) => setEditDraft((d) => ({ ...d, outfit_prompt: e.target.value }))}
                        placeholder="Outfit & props"
                      />
                    </div>
                    <div className="flex items-center gap-2 justify-end">
                      <button type="button" onClick={() => setEditingId(null)} className="btn-ghost text-xs py-1 px-2.5">
                        Cancel
                      </button>
                      <button
                        type="button"
                        onClick={() => saveEdit(ch.id)}
                        className="btn-primary text-xs py-1 px-2.5"
                      >
                        <Check className="h-3.5 w-3.5" /> Save
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex items-center gap-3 min-w-0">
                      <div className="h-14 w-14 rounded-lg bg-zinc-900 border border-zinc-800 overflow-hidden shrink-0 flex items-center justify-center">
                        {ch.primary_asset_id ? (
                          <img
                            src={api.assetUrl(ch.primary_asset_id)}
                            alt={ch.name}
                            className="h-full w-full object-cover"
                          />
                        ) : (
                          <User className="h-6 w-6 text-zinc-600" />
                        )}
                      </div>
                      <div className="min-w-0">
                        <h3 className="text-sm font-semibold text-zinc-100 truncate">{ch.name}</h3>
                        <p className="text-xs text-zinc-400 line-clamp-1">
                          {ch.appearance_prompt || 'No appearance traits yet'}
                        </p>
                        <p className="text-[11px] text-zinc-500 line-clamp-1">
                          {ch.outfit_prompt || ch.style_prompt}
                        </p>
                      </div>
                    </div>
                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        type="button"
                        onClick={() => startEdit(ch)}
                        className="text-zinc-500 hover:text-amber-300 p-1 cursor-pointer"
                        title="Edit character"
                      >
                        <Pencil className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => handleDelete(ch.id, ch.name)}
                        className="text-zinc-500 hover:text-rose-400 p-1 cursor-pointer"
                        title="Delete character"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                  </div>
                )}

                {/* Upload photos & extract from video */}
                <div className="flex flex-wrap gap-1.5">
                  <label className="btn-ghost text-xs py-1 px-2.5 cursor-pointer">
                    <Upload className="h-3 w-3 text-sky-400" />
                    Upload Photos
                    <input
                      type="file"
                      accept="image/*"
                      multiple
                      className="hidden"
                      onChange={(e) => {
                        handleUploadPhotos(ch, e.target.files);
                        e.target.value = '';
                      }}
                    />
                  </label>
                  <button
                    type="button"
                    onClick={() => {
                      setExtractCharId(ch.id);
                      setSelectedVideoId(videoAssets[0]?.id || '');
                    }}
                    className="btn-ghost text-xs py-1 px-2.5"
                  >
                    <Film className="h-3 w-3 text-emerald-400" />
                    Extract from Video
                  </button>
                </div>

                {/* Sheet Generation */}
                <div className="flex flex-wrap gap-1.5">
                  {SHEET_MODES.map((mode) => (
                    <button
                      key={mode.label}
                      type="button"
                      onClick={() => handleGenSheet(ch, mode.label, mode.suffix)}
                      className="btn-ghost text-xs py-1 px-2.5"
                    >
                      <Sparkles className="h-3 w-3 text-amber-400" />
                      {mode.label}
                    </button>
                  ))}
                </div>

                {activeJob && (
                  <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 p-2.5 space-y-1.5">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-amber-200 font-medium">{activeJob.stage || activeJob.status}</span>
                      <span className="text-zinc-400 font-mono">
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

                {ch.refs && ch.refs.length > 0 && (
                  <div className="grid grid-cols-4 gap-2 pt-2 border-t border-zinc-800/80">
                    {ch.refs.map((r) => {
                      const isPrimary = ch.primary_asset_id === r.asset_id;
                      return (
                        <div
                          key={r.id}
                          onClick={() => handleSetPrimary(ch, r.asset_id)}
                          title="Click to set as primary reference"
                          className={`group relative aspect-square rounded overflow-hidden border bg-black cursor-pointer transition ${
                            isPrimary ? 'border-amber-400 ring-1 ring-amber-400/50' : 'border-zinc-800 hover:border-zinc-500'
                          }`}
                        >
                          <img src={api.assetUrl(r.asset_id)} alt={r.label} className="h-full w-full object-cover" />
                          {isPrimary && (
                            <span className="absolute top-1 left-1 rounded-full bg-amber-500 text-zinc-950 p-0.5">
                              <Star className="h-2.5 w-2.5 fill-current" />
                            </span>
                          )}
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleDeleteRef(ch.id, r.id);
                            }}
                            title="Delete reference"
                            className="absolute top-1 right-1 rounded-full bg-black/80 p-0.5 text-zinc-200 hover:text-rose-400 opacity-0 group-hover:opacity-100 transition cursor-pointer"
                          >
                            <X className="h-3 w-3" />
                          </button>
                          <span className="absolute bottom-0 inset-x-0 bg-black/70 text-[9px] text-center text-zinc-300 py-0.5 truncate px-1">
                            {r.label}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {/* Extract from Video Modal */}
      {extractCharId && (
        <div
          className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => !extracting && setExtractCharId(null)}
        >
          <div
            className="studio-panel max-w-md w-full p-5 space-y-4"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-zinc-100">Extract 6 Reference Frames</h3>
              <button
                type="button"
                onClick={() => !extracting && setExtractCharId(null)}
                className="text-zinc-400 hover:text-white cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {videoAssets.length > 0 && (
              <div className="space-y-2">
                <label className="text-xs text-zinc-400">Select existing video asset</label>
                <select
                  className="studio-input w-full text-xs"
                  value={selectedVideoId}
                  onChange={(e) => setSelectedVideoId(e.target.value)}
                >
                  <option value="">Choose a video...</option>
                  {videoAssets.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.filename} ({v.width}x{v.height})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={extracting || !selectedVideoId}
                  onClick={handleExtractFromExisting}
                  className="btn-primary w-full text-xs"
                >
                  {extracting ? 'Extracting...' : 'Extract 6 Frames'}
                </button>
              </div>
            )}

            <div className="border-t border-zinc-800/80 pt-3 space-y-2">
              <p className="text-xs text-zinc-400">Or upload a new video file</p>
              <label className={`btn-ghost w-full text-xs cursor-pointer ${extracting ? 'opacity-50 pointer-events-none' : ''}`}>
                <Upload className="h-3.5 w-3.5" />
                {extracting ? 'Uploading & extracting...' : 'Upload Video & Extract 6 Frames'}
                <input
                  type="file"
                  accept="video/*"
                  className="hidden"
                  onChange={(e) => {
                    handleUploadAndExtract(e.target.files?.[0]);
                    e.target.value = '';
                  }}
                />
              </label>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
