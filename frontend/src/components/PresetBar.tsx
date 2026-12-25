import { Gauge, Sparkles, Zap } from 'lucide-react';
import type { PresetConfig } from '../types';

interface Props {
  value: string;
  onChange: (name: string) => void;
  presets?: Record<string, PresetConfig>;
}

const ORDER = ['fast', 'balanced', 'quality'];

export function PresetBar({ value, onChange, presets }: Props) {
  const items = ORDER.map((k) => {
    const p = presets?.[k];
    return {
      key: k,
      label: p?.label || (k === 'fast' ? 'Fast Preview' : k === 'balanced' ? 'Balanced' : 'Maximum Quality'),
      desc: p?.description || '',
      Icon: k === 'fast' ? Zap : k === 'balanced' ? Gauge : Sparkles,
    };
  });

  return (
    <div className="grid grid-cols-3 gap-2">
      {items.map(({ key, label, desc, Icon }) => {
        const active = value === key;
        return (
          <button
            key={key}
            type="button"
            onClick={() => onChange(key)}
            title={desc}
            className={`flex flex-col items-start gap-0.5 rounded-lg border px-3 py-2 text-left transition cursor-pointer ${
              active
                ? 'border-amber-500/70 bg-amber-500/10 text-amber-200'
                : 'border-zinc-800 bg-zinc-900/60 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
            }`}
          >
            <span className="flex items-center gap-1.5 text-xs font-semibold">
              <Icon className="h-3.5 w-3.5" />
              {label}
            </span>
            {desc && <span className="text-[10px] leading-tight text-zinc-500 line-clamp-1">{desc}</span>}
          </button>
        );
      })}
    </div>
  );
}
