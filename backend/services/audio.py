"""Local audio analysis: BPM, beat timestamps, onset transitions, and waveform envelope."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def analyze_audio(file_path: Path, num_waveform_bins: int = 320) -> dict[str, Any]:
    """Analyze an audio file locally using librosa + soundfile."""
    import librosa

    y, sr = librosa.load(str(file_path), sr=22050, mono=True)
    duration_s = float(len(y) / sr) if sr > 0 else 0.0
    if len(y) == 0:
        return {
            "duration_s": 0.0,
            "sample_rate": int(sr),
            "bpm": 0.0,
            "beats": [],
            "transitions": [],
            "waveform": [],
        }

    # Tempo and beat tracking (normalize half-time octave errors for music tracks)
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr, start_bpm=120.0, units="frames")
    bpm = float(np.atleast_1d(tempo)[0]) if tempo is not None else 0.0
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    beats = [round(float(t), 3) for t in beat_times]
    if 0.0 < bpm < 75.0:
        bpm *= 2.0
        # Subdivide half-time beat intervals to match the doubled BPM grid
        expanded: list[float] = []
        for i, bt in enumerate(beats):
            expanded.append(bt)
            if i + 1 < len(beats):
                expanded.append(round((bt + beats[i + 1]) / 2.0, 3))
        beats = expanded

    # Onset / energy peaks for musical transitions (drops, chorus entries, hits)
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    rms = librosa.feature.rms(y=y)[0]
    rms_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr)

    transitions: list[float] = []
    if len(onset_env) > 8:
        onset_peaks = librosa.util.peak_pick(
            onset_env,
            pre_max=10,
            post_max=10,
            pre_avg=20,
            post_avg=20,
            delta=float(np.std(onset_env) * 1.15),
            wait=int(sr / 512 * 1.5),  # min 1.5s between major transitions
        )
        peak_times = librosa.frames_to_time(onset_peaks, sr=sr)
        transitions = [round(float(t), 3) for t in peak_times if 0.25 < t < duration_s - 0.25]

    # Downsampled waveform peak envelope (0..1) for fast canvas rendering
    waveform: list[float] = []
    bins = max(32, min(num_waveform_bins, len(y)))
    chunk = max(1, len(y) // bins)
    for i in range(bins):
        seg = y[i * chunk : (i + 1) * chunk]
        if len(seg) == 0:
            break
        waveform.append(round(float(np.max(np.abs(seg))), 4))

    max_w = max(waveform) if waveform else 1.0
    if max_w > 0:
        waveform = [round(v / max_w, 4) for v in waveform]

    # Energy curve (normalized) if needed by UI
    _ = rms_times
    return {
        "duration_s": round(duration_s, 3),
        "sample_rate": int(sr),
        "bpm": round(bpm, 2),
        "beats": beats,
        "transitions": transitions,
        "waveform": waveform,
    }


def synthesize_demo_beat(output_path: Path, duration_s: float = 8.0, bpm: float = 120.0) -> Path:
    """Create a crisp synthetic cinematic electronic beat track (WAV) for E2E testing."""
    import soundfile as sf

    sr = 44100
    n = int(sr * duration_s)
    t = np.linspace(0, duration_s, n, endpoint=False)
    mix = np.zeros(n, dtype=np.float32)

    beat_interval = 60.0 / bpm
    beat_idx = 0
    bt = 0.0
    while bt < duration_s:
        start = int(bt * sr)
        # Kick drum on every beat
        k_len = min(int(0.22 * sr), n - start)
        if k_len > 0:
            kt = np.linspace(0, k_len / sr, k_len, endpoint=False)
            freq = 120.0 * np.exp(-kt * 18.0) + 42.0
            phase = 2.0 * np.pi * np.cumsum(freq) / sr
            kick = np.sin(phase) * np.exp(-kt * 12.0) * 0.75
            mix[start : start + k_len] += kick.astype(np.float32)

        # Clap/snare on beats 2 and 4
        if beat_idx % 2 == 1:
            s_len = min(int(0.14 * sr), n - start)
            if s_len > 0:
                st = np.linspace(0, s_len / sr, s_len, endpoint=False)
                rng = np.random.default_rng(100 + beat_idx)
                noise = rng.standard_normal(s_len).astype(np.float32)
                snare = noise * np.exp(-st * 26.0) * 0.25
                mix[start : start + s_len] += snare

        # Bass pulse changing every bar
        b_len = min(int(beat_interval * 0.9 * sr), n - start)
        if b_len > 0:
            bt_arr = np.linspace(0, b_len / sr, b_len, endpoint=False)
            bass_freqs = [55.0, 55.0, 65.41, 49.0]
            bf = bass_freqs[(beat_idx // 4) % len(bass_freqs)]
            bass = np.tanh(np.sin(2.0 * np.pi * bf * bt_arr) * 1.8) * np.exp(-bt_arr * 2.5) * 0.22
            mix[start : start + b_len] += bass.astype(np.float32)

        beat_idx += 1
        bt += beat_interval

    # Subtle ambient pad
    pad = (np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 277.18 * t) + np.sin(2 * np.pi * 329.63 * t)) * 0.04
    mix += pad.astype(np.float32)

    peak = float(np.max(np.abs(mix)))
    if peak > 0:
        mix = mix / peak * 0.88

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), mix, sr)
    return output_path
