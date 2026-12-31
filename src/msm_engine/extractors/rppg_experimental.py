"""Experimental POS/CHROM remote photoplethysmography (rPPG) stub — OFF by default.

Webcam compression, auto-exposure, and lighting flicker severely degrade cardiac
SNR on video calls. This module remains strictly disabled unless explicitly opted
into via Settings and gates output whenever cardiac-band SNR falls below threshold.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RppgReading:
    bpm: float | None
    snr_db: float
    quality_ok: bool


class RppgExperimentalExtractor:
    """Plane-Orthogonal-to-Skin (POS) SNR-gated experimental heart-rate estimator."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        fps: float = 30.0,
        window_s: float = 10.0,
        min_snr_db: float = 3.0,
    ) -> None:
        self.enabled = enabled
        self.fps = fps
        self.min_snr_db = min_snr_db
        self._rgb_means: deque[np.ndarray] = deque(maxlen=max(60, int(fps * window_s)))

    def push_roi_rgb(self, rgb_roi: np.ndarray) -> RppgReading:
        if not self.enabled or rgb_roi.size == 0:
            return RppgReading(bpm=None, snr_db=-np.inf, quality_ok=False)

        mean_rgb = np.mean(rgb_roi.reshape(-1, 3), axis=0, dtype=float)
        self._rgb_means.append(mean_rgb)
        if len(self._rgb_means) < int(self.fps * 5.0):
            return RppgReading(bpm=None, snr_db=-np.inf, quality_ok=False)

        c = np.asarray(self._rgb_means, dtype=float)
        c_norm = c / (np.mean(c, axis=0, keepdims=True) + 1e-6)
        s1 = c_norm[:, 1] - c_norm[:, 2]
        s2 = c_norm[:, 1] + c_norm[:, 2] - 2.0 * c_norm[:, 0]
        alpha = float(np.std(s1) / (np.std(s2) + 1e-6))
        pulse = s1 + alpha * s2
        pulse = pulse - np.mean(pulse)

        spec = np.abs(np.fft.rfft(pulse * np.hanning(pulse.size))) ** 2
        freqs = np.fft.rfftfreq(pulse.size, d=1.0 / self.fps)
        band = (freqs >= 0.75) & (freqs <= 3.0)  # 45-180 BPM
        if not np.any(band):
            return RppgReading(bpm=None, snr_db=-np.inf, quality_ok=False)

        band_spec = spec[band]
        band_freqs = freqs[band]
        peak_idx = int(np.argmax(band_spec))
        peak_power = float(band_spec[peak_idx])
        noise_power = float(np.median(band_spec)) + 1e-12
        snr_db = float(10.0 * np.log10(peak_power / noise_power))
        if snr_db < self.min_snr_db:
            return RppgReading(bpm=None, snr_db=snr_db, quality_ok=False)

        return RppgReading(bpm=float(band_freqs[peak_idx] * 60.0), snr_db=snr_db, quality_ok=True)
