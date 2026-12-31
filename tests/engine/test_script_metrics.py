"""Script-reading & AI-assist metric tests (I-01 to I-03)."""

from __future__ import annotations

import numpy as np

from msm_engine.extractors.script_metrics import (
    compute_pre_onset_keyclick_flux,
    compute_return_sweep_periodicity,
    compute_rt_uniformity_cv,
)


def test_i01_sawtooth_vs_static_monitor_gaze() -> None:
    fps = 30.0
    n = int(fps * 12.0)  # 12 seconds
    t = np.arange(n, dtype=float) / fps
    # 0.35 Hz oral-reading sawtooth: gradual drift left-to-right, sharp reset back
    freq = 0.35
    phase = (t * freq) % 1.0
    # Smooth sawtooth with 92% forward drift and 8% rapid return sweep
    sawtooth = np.where(phase < 0.92, -0.5 + (phase / 0.92), 0.5 - ((phase - 0.92) / 0.08))
    rng = np.random.default_rng(1)
    sawtooth_noisy = sawtooth + rng.normal(0.0, 0.02, size=n)

    static_offset = np.full(n, 0.35) + rng.normal(0.0, 0.008, size=n)
    random_walk = np.cumsum(rng.normal(0.0, 0.02, size=n))

    score_saw = compute_return_sweep_periodicity(sawtooth_noisy, fps=fps)
    score_static = compute_return_sweep_periodicity(static_offset, fps=fps)
    score_walk = compute_return_sweep_periodicity(random_walk, fps=fps)

    assert score_saw > 0.45
    assert score_saw > score_static * 4.0 + 0.25
    assert score_saw > score_walk + 0.20


def test_i02_rt_uniformity_cv() -> None:
    uniform_llm = [3.4, 3.5, 3.3, 3.45]
    natural_human = [0.6, 2.1, 4.5, 1.0]

    cv_llm = compute_rt_uniformity_cv(uniform_llm)
    cv_human = compute_rt_uniformity_cv(natural_human)
    assert cv_llm is not None and cv_human is not None
    assert cv_llm < 0.05
    assert cv_human > 0.60
    assert compute_rt_uniformity_cv([3.4, 3.5]) is None  # < 3 turns


def test_i03_pre_onset_keyclick_flux() -> None:
    sr = 16000
    n = sr * 2  # 2 seconds
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(42)

    # Low-frequency hum (< 1 kHz) with gentle noise floor
    hum = 0.08 * np.sin(2.0 * np.pi * 220.0 * t) + rng.normal(0.0, 0.001, size=n).astype(np.float32)

    # Keyclick impulses: short 4.5 kHz damped clicks at 4 instants
    clicks = rng.normal(0.0, 0.0005, size=n).astype(np.float32)
    click_t = np.arange(int(0.012 * sr), dtype=np.float32) / sr
    click_wave = 0.35 * np.exp(-click_t * 350.0) * np.sin(2.0 * np.pi * 4500.0 * click_t)
    for sec in (0.3, 0.7, 1.1, 1.5):
        idx = int(sec * sr)
        clicks[idx : idx + click_wave.size] += click_wave

    bursts_clicks = compute_pre_onset_keyclick_flux(clicks, sample_rate=sr)
    bursts_hum = compute_pre_onset_keyclick_flux(hum, sample_rate=sr)
    assert bursts_clicks >= 3.0
    assert bursts_clicks > bursts_hum
