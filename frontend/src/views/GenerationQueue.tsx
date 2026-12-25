import { ArrowDown, ArrowUp, Ban, CheckCircle2, Clock, Loader2, RotateCcw, XCircle } from 'lucide-react';
import { api } from '../api';
import type { Job } from '../types';

interface Props {
  jobs: Job[];
  onRefresh: () => void;
}

const STATUS_STYLE: Record<string, string> = {
  queued: 'bg-zinc-800 text-zinc-300 border-zinc-700',
  running: 'bg-amber-500/15 text-amber-200 border-amber-500/40',
  completed: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  failed: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  cancelled: 'bg-zinc-800/70 text-zinc-500 border-zinc-700',
  interrupted: 'bg-orange-500/15 text-orange-300 border-orange-500/30',
};

export function GenerationQueue({ jobs, onRefresh }: Props) {
  const cancel = async (id: string) => {
    await api.post(`/jobs/${id}/cancel`);
    onRefresh();
  };
  const retry = async (id: string) => {
    await api.post(`/jobs/${id}/retry`);
    onRefresh();
  };
  const bump = async (j: Job, delta: number) => {
    await api.patch(`/jobs/${j.id}/priority`, { priority: Math.max(0, Math.min(20, j.priority + delta)) });
    onRefresh();
  };

  return (
    <div className="space-y-4">
      <div className="studio-panel p-4 flex items-center justify-between">
        <div>
          <h2 className="text-sm font-semibold text-zinc-100">Generation Queue</h2>
          <p className="text-xs text-zinc-500">Persistent SQLite queue with crash recovery, priority control, and step-level cancellation.</p>
        </div>
        <button type="button" onClick={onRefresh} className="btn-ghost text-xs">
          Refresh
        </button>
      </div>

      {jobs.length === 0 ? (
        <div className="studio-panel p-10 text-center text-zinc-500 text-sm">No generation jobs yet.</div>
      ) : (
        <div className="space-y-2.5">
          {jobs.map((j) => (
            <div key={j.id} className="studio-panel p-3.5 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2.5 min-w-0">
                  {j.status === 'running' && <Loader2 className="h-4 w-4 text-amber-400 animate-spin shrink-0" />}
                  {j.status === 'completed' && <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0" />}
                  {j.status === 'failed' && <XCircle className="h-4 w-4 text-rose-400 shrink-0" />}
                  {j.status === 'queued' && <Clock className="h-4 w-4 text-zinc-400 shrink-0" />}
                  {j.status === 'cancelled' && <Ban className="h-4 w-4 text-zinc-500 shrink-0" />}
                  {j.status === 'interrupted' && <RotateCcw className="h-4 w-4 text-orange-400 shrink-0" />}
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="text-xs font-semibold text-zinc-100 uppercase">{j.job_type}</span>
                      <span className="text-xs text-zinc-400">{j.model_id}</span>
                      <span className={`text-[10px] rounded-full border px-2 py-0.5 ${STATUS_STYLE[j.status] || STATUS_STYLE.queued}`}>
                        {j.status}
                      </span>
                      <span className="text-[10px] text-zinc-500 font-mono">P{j.priority}</span>
                    </div>
                    <p className="text-xs text-zinc-400 truncate max-w-xl">
                      {String(j.payload?.prompt || j.stage || j.id)}
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-1.5">
                  {j.status === 'queued' && (
                    <>
                      <button type="button" onClick={() => bump(j, 1)} className="btn-ghost p-1.5" title="Increase priority">
                        <ArrowUp className="h-3.5 w-3.5" />
                      </button>
                      <button type="button" onClick={() => bump(j, -1)} className="btn-ghost p-1.5" title="Decrease priority">
                        <ArrowDown className="h-3.5 w-3.5" />
                      </button>
                    </>
                  )}
                  {(j.status === 'queued' || j.status === 'running') && (
                    <button type="button" onClick={() => cancel(j.id)} className="btn-ghost text-xs py-1 px-2 text-rose-300">
                      Cancel
                    </button>
                  )}
                  {(j.status === 'failed' || j.status === 'cancelled' || j.status === 'interrupted') && (
                    <button type="button" onClick={() => retry(j.id)} className="btn-ghost text-xs py-1 px-2 text-amber-300">
                      <RotateCcw className="h-3 w-3" /> Retry
                    </button>
                  )}
                </div>
              </div>

              {j.status === 'running' && (
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px] text-zinc-400">
                    <span>{j.stage}</span>
                    <span>
                      {j.current_step}/{j.total_steps} ({Math.round(j.progress * 100)}%)
                    </span>
                  </div>
                  <div className="h-1.5 bg-zinc-800 rounded-full overflow-hidden">
                    <div className="h-full bg-amber-500 transition-all" style={{ width: `${Math.max(3, j.progress * 100)}%` }} />
                  </div>
                </div>
              )}
              {j.error && <p className="text-xs text-rose-400 font-mono bg-rose-500/10 rounded p-2">{j.error}</p>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
