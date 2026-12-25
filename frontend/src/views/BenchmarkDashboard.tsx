import { useEffect, useState } from 'react';
import { BarChart3, CheckCircle2, Cpu, ShieldAlert, ShieldCheck } from 'lucide-react';
import { api } from '../api';
import type { BenchmarkRun, HardwareProfile, ModelSpec } from '../types';

export function BenchmarkDashboard() {
  const [hw, setHw] = useState<HardwareProfile | null>(null);
  const [runs, setRuns] = useState<BenchmarkRun[]>([]);
  const [models, setModels] = useState<ModelSpec[]>([]);
  const [recs, setRecs] = useState<Record<string, { model_id: string; preset: string; reason: string }>>({});
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .get<{
        hardware: HardwareProfile;
        runs: BenchmarkRun[];
        models: ModelSpec[];
        recommendations: Record<string, { model_id: string; preset: string; reason: string }>;
      }>('/benchmarks')
      .then((d) => {
        setHw(d.hardware);
        setRuns(d.runs || []);
        setModels(d.models || []);
        setRecs(d.recommendations || {});
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="studio-panel p-8 text-center text-xs text-zinc-400">
        Loading hardware profile, benchmark results, and license audit...
      </div>
    );
  }

  const maxLatency = Math.max(...runs.map((r) => r.gen_time_s || 0), 1);

  return (
    <div className="space-y-5">
      {hw && (
        <div className="studio-panel p-4 space-y-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-zinc-100">
            <Cpu className="h-4 w-4 text-amber-400" /> Verified Target Hardware Profile
          </div>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs">
            <div className="rounded-lg bg-zinc-900 border border-zinc-800 p-3">
              <span className="text-zinc-500 block">GPU</span>
              <span className="text-zinc-100 font-semibold">{hw.gpu_name}</span>
              <span className="text-zinc-400 block font-mono">{hw.gpu_vram_total_mib} MiB · CC {hw.gpu_compute_cap}</span>
            </div>
            <div className="rounded-lg bg-zinc-900 border border-zinc-800 p-3">
              <span className="text-zinc-500 block">CPU</span>
              <span className="text-zinc-100 font-semibold">{hw.cpu_cores_physical}C / {hw.cpu_cores_logical}T</span>
              <span className="text-zinc-400 block truncate">{hw.cpu_model}</span>
            </div>
            <div className="rounded-lg bg-zinc-900 border border-zinc-800 p-3">
              <span className="text-zinc-500 block">RAM & Storage</span>
              <span className="text-zinc-100 font-semibold">{hw.ram_total_gib} GiB RAM</span>
              <span className="text-zinc-400 block">{hw.disk_free_gib} GiB NVMe free</span>
            </div>
            <div className="rounded-lg bg-zinc-900 border border-zinc-800 p-3">
              <span className="text-zinc-500 block">Offload Strategy</span>
              <span className="text-amber-300 font-semibold font-mono">{hw.recommended_profile}</span>
              <span className="text-zinc-400 block">BF16={String(hw.supports_bf16)} · FP8={String(hw.supports_native_fp8)}</span>
            </div>
          </div>
        </div>
      )}

      {/* Measured Runs */}
      <div className="studio-panel p-4 space-y-3">
        <div className="flex items-center justify-between">
          <span className="text-sm font-semibold text-zinc-100 flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-sky-400" /> Measured Hardware Benchmarks
          </span>
          <span className="text-xs text-zinc-500">{runs.length} recorded run(s)</span>
        </div>
        {runs.length === 0 ? (
          <p className="text-xs text-zinc-500 py-6 text-center">No benchmark results recorded yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="text-zinc-500 border-b border-zinc-800">
                <tr>
                  <th className="py-2 pr-3">Benchmark</th>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">Task</th>
                  <th className="py-2 pr-3">Res / Frames</th>
                  <th className="py-2 pr-3">Latency</th>
                  <th className="py-2 pr-3">Peak VRAM</th>
                  <th className="py-2 pr-3">Peak RAM</th>
                  <th className="py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/60">
                {runs.map((r) => (
                  <tr key={r.id}>
                    <td className="py-2.5 pr-3 font-medium text-zinc-200">{r.id}</td>
                    <td className="py-2.5 pr-3 text-zinc-400 font-mono">{r.model_id}</td>
                    <td className="py-2.5 pr-3 uppercase text-zinc-400">{r.task}</td>
                    <td className="py-2.5 pr-3 font-mono text-zinc-300">
                      {r.width}x{r.height} {r.num_frames && r.num_frames > 1 ? `× ${r.num_frames}f` : ''}
                    </td>
                    <td className="py-2.5 pr-3 w-44">
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-zinc-200 w-12">{r.gen_time_s ?? '—'}s</span>
                        {r.gen_time_s && (
                          <div className="flex-1 h-1.5 rounded-full bg-zinc-800 overflow-hidden">
                            <div
                              className="h-full bg-sky-400"
                              style={{ width: `${Math.max(4, (r.gen_time_s / maxLatency) * 100)}%` }}
                            />
                          </div>
                        )}
                      </div>
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-amber-300">{r.peak_vram_mib ?? '—'} MiB</td>
                    <td className="py-2.5 pr-3 font-mono text-zinc-400">{r.peak_ram_mib ?? '—'} MiB</td>
                    <td className="py-2.5">
                      {r.status === 'ok' ? (
                        <span className="inline-flex items-center gap-1 text-emerald-400">
                          <CheckCircle2 className="h-3.5 w-3.5" /> OK
                        </span>
                      ) : (
                        <span className="text-rose-400" title={r.error}>
                          FAIL
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Recommendations */}
      <div className="studio-panel p-4 space-y-3">
        <h3 className="text-sm font-semibold text-zinc-100">Recommended Configurations by Task</h3>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5">
          {Object.entries(recs).map(([task, rec]) => (
            <div key={task} className="rounded-lg bg-zinc-900 border border-zinc-800 p-3 space-y-1">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-amber-300 font-mono">{task}</span>
                <span className="text-[10px] rounded bg-zinc-800 px-1.5 py-0.5 text-zinc-300">{rec.preset}</span>
              </div>
              <p className="text-xs text-zinc-100 font-medium">{rec.model_id}</p>
              <p className="text-[11px] text-zinc-500">{rec.reason}</p>
            </div>
          ))}
        </div>
      </div>

      {/* License & Hardware Feasibility Matrix */}
      <div className="studio-panel p-4 space-y-3">
        <h3 className="text-sm font-semibold text-zinc-100">Evaluated Model Matrix & License Audit</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-zinc-500 border-b border-zinc-800">
              <tr>
                <th className="py-2 pr-3">Model</th>
                <th className="py-2 pr-3">Size</th>
                <th className="py-2 pr-3">8 GB Fit</th>
                <th className="py-2 pr-3">License</th>
                <th className="py-2">Restrictions / Notes</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-zinc-800/60">
              {models.map((m) => (
                <tr key={m.id}>
                  <td className="py-2.5 pr-3 font-medium text-zinc-200">{m.name}</td>
                  <td className="py-2.5 pr-3 font-mono text-zinc-400">{m.params_b}B / {m.disk_gb} GB</td>
                  <td className="py-2.5 pr-3">
                    {m.supported_on_8gb ? (
                      <span className="text-emerald-400 font-medium">Yes</span>
                    ) : (
                      <span className="text-zinc-500">Too heavy</span>
                    )}
                  </td>
                  <td className="py-2.5 pr-3 font-mono text-zinc-300">{m.license_id}</td>
                  <td className="py-2.5 text-zinc-400">
                    <span className="inline-flex items-center gap-1.5">
                      {m.commercial_ok && m.territory_restrictions === 'None' ? (
                        <ShieldCheck className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                      ) : (
                        <ShieldAlert className="h-3.5 w-3.5 text-amber-400 shrink-0" />
                      )}
                      {m.territory_restrictions !== 'None' ? m.territory_restrictions : m.license_summary}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
