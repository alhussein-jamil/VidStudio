import { useEffect, useState } from 'react';
import { X } from 'lucide-react';
import { api } from '../api';
import type { Project, StylePreset } from '../types';

interface Props {
  open: boolean;
  mode: 'create' | 'edit';
  project?: Project | null;
  stylePresets: StylePreset[];
  onClose: () => void;
  onSaved: (project: Project) => void;
  notify: (msg: string, tone?: 'info' | 'success' | 'error') => void;
}

const ASPECT_RATIOS = ['16:9', '9:16', '1:1', '21:9'];
const FPS_OPTIONS = [16, 24, 30];

export function ProjectModal({ open, mode, project, stylePresets, onClose, onSaved, notify }: Props) {
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [aspectRatio, setAspectRatio] = useState('16:9');
  const [targetFps, setTargetFps] = useState(24);
  const [stylePreset, setStylePreset] = useState('');
  const [stylePrompt, setStylePrompt] = useState('');
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (!open) return;
    if (mode === 'edit' && project) {
      setName(project.name || '');
      setDescription(project.description || '');
      setAspectRatio(project.aspect_ratio || '16:9');
      setTargetFps(project.target_fps || 24);
      setStylePreset(project.style_preset || '');
      setStylePrompt(project.style_prompt || '');
    } else {
      setName('');
      setDescription('');
      setAspectRatio('16:9');
      setTargetFps(24);
      const firstPreset = stylePresets[0];
      setStylePreset(firstPreset?.id || '');
      setStylePrompt(firstPreset?.prompt || '');
    }
  }, [open, mode, project, stylePresets]);

  if (!open) return null;

  const handlePresetChange = (presetId: string) => {
    setStylePreset(presetId);
    const found = stylePresets.find((p) => p.id === presetId);
    if (found) {
      setStylePrompt(found.prompt);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setSaving(true);
    try {
      const payload = {
        name: name.trim(),
        description: description.trim(),
        aspect_ratio: aspectRatio,
        target_fps: targetFps,
        style_preset: stylePreset,
        style_prompt: stylePrompt.trim(),
      };
      const saved =
        mode === 'edit' && project
          ? await api.patch<Project>(`/projects/${project.id}`, payload)
          : await api.post<Project>('/projects', payload);
      notify(
        mode === 'edit' ? `Updated project "${saved.name}"` : `Created project "${saved.name}"`,
        'success'
      );
      onSaved(saved);
      onClose();
    } catch (err) {
      notify(`Failed to save project: ${String(err)}`, 'error');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
      onClick={onClose}
    >
      <form
        onSubmit={handleSubmit}
        onClick={(e) => e.stopPropagation()}
        className="studio-panel max-w-lg w-full p-5 space-y-4 max-h-[90vh] overflow-y-auto"
      >
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-zinc-100">
            {mode === 'edit' ? 'Project Settings' : 'New Project'}
          </h3>
          <button
            type="button"
            onClick={onClose}
            className="text-zinc-400 hover:text-zinc-100 cursor-pointer"
            aria-label="Close modal"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-1.5">
          <label className="text-xs text-zinc-400">Project Name</label>
          <input
            className="studio-input w-full"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g. Summer Music Video"
            required
          />
        </div>

        <div className="space-y-1.5">
          <label className="text-xs text-zinc-400">Description</label>
          <textarea
            className="studio-input w-full min-h-[60px] resize-y"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Optional project notes or creative brief"
          />
        </div>

        <div className="grid grid-cols-2 gap-3">
          <div className="space-y-1.5">
            <label className="text-xs text-zinc-400">Aspect Ratio</label>
            <select
              className="studio-input w-full"
              value={aspectRatio}
              onChange={(e) => setAspectRatio(e.target.value)}
            >
              {ASPECT_RATIOS.map((ar) => (
                <option key={ar} value={ar}>
                  {ar}
                </option>
              ))}
            </select>
          </div>
          <div className="space-y-1.5">
            <label className="text-xs text-zinc-400">Target FPS</label>
            <select
              className="studio-input w-full"
              value={targetFps}
              onChange={(e) => setTargetFps(Number(e.target.value))}
            >
              {FPS_OPTIONS.map((fps) => (
                <option key={fps} value={fps}>
                  {fps} fps
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="space-y-1.5">
          <label className="text-xs text-zinc-400">Style Preset</label>
          <select
            className="studio-input w-full"
            value={stylePreset}
            onChange={(e) => handlePresetChange(e.target.value)}
          >
            <option value="">Custom / None</option>
            {stylePresets.map((sp) => (
              <option key={sp.id} value={sp.id}>
                {sp.label}{sp.description ? ` — ${sp.description}` : ''}
              </option>
            ))}
          </select>
        </div>

        <div className="space-y-1.5">
          <label className="text-xs text-zinc-400">Style Prompt</label>
          <textarea
            className="studio-input w-full min-h-[76px] resize-y text-xs"
            value={stylePrompt}
            onChange={(e) => setStylePrompt(e.target.value)}
            placeholder="Visual style keywords prepended/applied when generating images, videos, or character sheets"
          />
        </div>

        <div className="flex items-center justify-end gap-2 pt-2 border-t border-zinc-800/80">
          <button type="button" onClick={onClose} className="btn-ghost text-xs">
            Cancel
          </button>
          <button type="submit" disabled={saving || !name.trim()} className="btn-primary text-xs">
            {saving ? 'Saving...' : mode === 'edit' ? 'Save Changes' : 'Create Project'}
          </button>
        </div>
      </form>
    </div>
  );
}
