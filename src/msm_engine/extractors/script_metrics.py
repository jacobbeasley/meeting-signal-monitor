"""Script-reading & AI-assist signal extractors.

Implements:
- `compute_return_sweep_periodicity`: Sawtooth asymmetry (gradual left-to-right
  reading drift + rapid right-to-left return sweep) x autocorrelation peak in
  [0.20, 0.60] Hz. Static glances at a second monitor fail periodicity.
- `compute_rt_uniformity_cv`: Coefficient of variation CV(RT) across >= 3 turns
  (low CV captures uniform ~3-5 s LLM streaming delays).
- `compute_pre_onset_keyclick_flux`: 2-8 kHz spectral flux transient bursts
  during silent pre-onset windows.
- `compute_boundary_pause_ratio` & `compute_read_prosody_slope`.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np

from msm_engine.core.types import ScriptSample


def compute_return_sweep_periodicity(
    gaze_x_series: Sequence[float],
    fps: float = 30.0,
    band_hz: tuple[float, float] = (0.20, 0.60),
) -> float:
    """Score horizontal iris trajectory for periodic reading return-sweeps in [0, 1].

    Combines:
    1. Autocorrelation peak within the reading line-return frequency band (0.20-0.60 Hz).
    2. Sawtooth velocity asymmetry (many small positive steps, fewer large negative resets).
    """
    arr = np.asarray(gaze_x_series, dtype=float)
    if arr.size < int(fps * 3.0) or fps <= 0.0:
        return 0.0

    centered = arr - float(np.mean(arr))
    std = float(np.std(centered))
    if std < 1e-4:
        # Static gaze or constant monitor offset -> zero periodicity
        return 0.0

    norm = centered / std
    n = norm.size
    ac = np.correlate(norm, norm, mode="full")[n - 1 :]
    ac = ac / (ac[0] + 1e-12)

    min_lag = max(1, int(round(fps / band_hz[1])))
    max_lag = min(n - 1, int(round(fps / band_hz[0])))
    if min_lag >= max_lag:
        return 0.0

    ac_peak = float(np.max(ac[min_lag : max_lag + 1]))
    if ac_peak <= 0.0:
        return 0.0

    # Sawtooth asymmetry: in left-to-right reading, dx > 0 is gradual & frequent,
    # while dx < 0 contains sharp rapid return sweeps (large magnitude negative tail).
    dx = np.diff(norm)
    pos = dx[dx > 0.0]
    neg = -dx[dx < 0.0]
    if pos.size == 0 or neg.size == 0:
        return 0.0

    # Compare 95th-percentile reset speed vs median forward drift speed (or vice versa for RTL)
    p95_neg = float(np.percentile(neg, 95))
    med_pos = float(np.median(pos)) + 1e-6
    p95_pos = float(np.percentile(pos, 95))
    med_neg = float(np.median(neg)) + 1e-6

    ratio_ltr = p95_neg / med_pos
    ratio_rtl = p95_pos / med_neg
    asym_ratio = max(ratio_ltr, ratio_rtl)
    # Map ratio > 1.5 smoothly into [0, 1]
    asymmetry = float(np.clip((asym_ratio - 1.5) / 4.5, 0.0, 1.0))

    return float(np.clip(ac_peak * asymmetry, 0.0, 1.0))


def compute_rt_uniformity_cv(
    latencies_s: Sequence[float],
    *,
    min_turns: int = 3,
    min_mean_s: float = 1.5,
) -> float | None:
    """Return coefficient of variation sigma/mu across turns (lower = more uniform).

    Returns None if fewer than `min_turns` valid latencies exist or mean latency
    is below `min_mean_s` (fast natural replies are not LLM streaming delays).
    """
    vals = np.array([float(x) for x in latencies_s if x is not None and np.isfinite(x)], dtype=float)
    if vals.size < min_turns:
        return None
    mu = float(np.mean(vals))
    if mu < min_mean_s or mu <= 1e-9:
        return None
    sigma = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    return float(sigma / mu)


def compute_pre_onset_keyclick_flux(
    audio: np.ndarray,
    sample_rate: int = 16000,
    band_hz: tuple[float, float] = (2000.0, 8000.0),
) -> float:
    """Count/score high-frequency (2-8 kHz) impulsive spectral-flux bursts (keyclicks)."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    frame_len = max(128, int(0.016 * sample_rate))  # 16 ms frames for sharp transients
    hop = frame_len // 2
    if arr.size < frame_len * 4:
        return 0.0

    win = np.hanning(frame_len)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / sample_rate)
    hi_mask = (freqs >= band_hz[0]) & (freqs <= min(band_hz[1], sample_rate * 0.49))
    lo_mask = (freqs >= 80.0) & (freqs < 1000.0)

    hi_specs: list[np.ndarray] = []
    hi_energies: list[float] = []
    lo_energies: list[float] = []
    for start in range(0, arr.size - frame_len, hop):
        seg = arr[start : start + frame_len] * win
        mag = np.abs(np.fft.rfft(seg))
        hi_specs.append(mag[hi_mask])
        hi_energies.append(float(np.mean(mag[hi_mask] ** 2)))
        lo_energies.append(float(np.mean(mag[lo_mask] ** 2)) + 1e-12)

    if len(hi_specs) < 3:
        return 0.0

    flux = np.array(
        [
            float(np.sum(np.maximum(hi_specs[i] - hi_specs[i - 1], 0.0)))
            for i in range(1, len(hi_specs))
        ],
        dtype=float,
    )
    med = float(np.median(flux))
    mad = float(np.median(np.abs(flux - med))) + 1e-6
    thresh = med + 6.0 * 1.4826 * mad

    # Require burst to be genuinely high-frequency dominant (not low-freq hum/speech)
    bursts = 0
    for i, f_val in enumerate(flux, start=1):
        if f_val > thresh and hi_energies[i] > 0.35 * lo_energies[i] and hi_energies[i] > 1e-7:
            bursts += 1
    return float(bursts)


def compute_boundary_pause_ratio(
    pause_at_boundary_count: int, total_pause_count: int
) -> float | None:
    """Proportion of pauses occurring at syntactic/phrase boundaries."""
    if total_pause_count <= 0:
        return None
    return float(np.clip(pause_at_boundary_count / float(total_pause_count), 0.0, 1.0))


def compute_read_prosody_slope(f0_semitones_series: Sequence[float]) -> float | None:
    """Estimate normalized downward pitch declination characteristic of read delivery."""
    vals = np.array([float(x) for x in f0_semitones_series if np.isfinite(x)], dtype=float)
    if vals.size < 5:
        return None
    t = np.linspace(0.0, 1.0, vals.size)
    slope = float(np.polyfit(t, vals, 1)[0])
    # Negative slope (declination) -> positive read-prosody score
    return float(-slope)


class ScriptMetricExtractor:
    """Stateful rolling extractor combining iris gaze history, RTs, and audio clicks."""

    def __init__(
        self,
        *,
        fps: float = 30.0,
        window_s: float = 8.0,
        sweep_band_hz: tuple[float, float] = (0.20, 0.60),
        rt_uniformity_min_turns: int = 3,
    ) -> None:
        self.fps = fps
        self.sweep_band_hz = sweep_band_hz
        self.rt_uniformity_min_turns = rt_uniformity_min_turns
        self._gaze_x: deque[float] = deque(maxlen=max(30, int(fps * window_s)))
        self._f0_history: deque[float] = deque(maxlen=40)
        self._latencies_s: deque[float] = deque(maxlen=20)

    def push_gaze_x(self, gaze_x_norm: float | None) -> None:
        if gaze_x_norm is not None and np.isfinite(gaze_x_norm):
            self._gaze_x.append(float(gaze_x_norm))

    def push_f0(self, f0_st: float | None) -> None:
        if f0_st is not None and np.isfinite(f0_st):
            self._f0_history.append(float(f0_st))

    def push_latency(self, latency_s: float | None) -> None:
        if latency_s is not None and np.isfinite(latency_s):
            self._latencies_s.append(float(latency_s))

    def snapshot(
        self,
        *,
        timestamp_ms: int,
        pre_onset_keyclicks: float | None = None,
        boundary_pause_ratio: float | None = None,
    ) -> ScriptSample:
        sweep = compute_return_sweep_periodicity(
            list(self._gaze_x), fps=self.fps, band_hz=self.sweep_band_hz
        )
        rt_cv = compute_rt_uniformity_cv(
            list(self._latencies_s), min_turns=self.rt_uniformity_min_turns
        )
        prosody_slope = compute_read_prosody_slope(list(self._f0_history))
        return ScriptSample(
            timestamp_ms=timestamp_ms,
            return_sweep_periodicity=sweep,
            rt_uniformity_low_cv=rt_cv,
            boundary_pause_ratio=boundary_pause_ratio,
            read_prosody_slope=prosody_slope,
            pre_onset_keyclicks=pre_onset_keyclicks,
        )
