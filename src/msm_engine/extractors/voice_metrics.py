"""Vocal & acoustic extractor: VAD, Praat F0 (GeMAPS semitones), vocal tension, keyclicks.

Uses `parselmouth` (Praat autocorrelation F0) and `opensmile` (eGeMAPSv02) when
installed, with fast pure-NumPy/SciPy fallbacks so extraction never crashes on
minimal installations or short synthetic test buffers.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from msm_engine.capture.models import find_existing_silero_vad
from msm_engine.core.types import VoiceSample
from msm_engine.extractors.script_metrics import compute_pre_onset_keyclick_flux

GEMAPS_F0_REF_HZ = 27.5  # A0 reference per Eyben et al. (2016) GeMAPS


def hz_to_semitones_gemaps(f0_hz: float) -> float:
    """Convert fundamental frequency in Hz to semitones relative to 27.5 Hz."""
    if f0_hz <= 0.0:
        raise ValueError("f0_hz must be positive.")
    return 12.0 * math.log2(f0_hz / GEMAPS_F0_REF_HZ)


def _symmetric_3frame_smooth(values: np.ndarray) -> np.ndarray:
    """Symmetric 3-frame moving average strictly over voiced F0 samples."""
    if values.size < 3:
        return values.copy()
    out = values.copy()
    out[1:-1] = (values[:-2] + values[1:-1] + values[2:]) / 3.0
    return out


class VoiceMetricExtractor:
    """Extracts VAD probability, voiced Praat F0 (semitones), vocal tension, and keyclicks."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        vad_threshold: float = 0.50,
        min_voiced_frames: int = 5,
        use_opensmile: bool = False,  # Enable lazily when full eGeMAPSv02 is desired
        vad_model_path: str | Path | None = None,
        auto_discover_vad: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.vad_threshold = vad_threshold
        self.min_voiced_frames = min_voiced_frames
        self._smile: Any = None
        self._vad_session: Any = None
        self._vad_backend = "energy_spectral"

        resolved_vad = Path(vad_model_path) if vad_model_path is not None else (
            find_existing_silero_vad() if auto_discover_vad else None
        )
        if resolved_vad is not None and resolved_vad.is_file():
            try:
                import onnxruntime as ort

                self._vad_session = ort.InferenceSession(
                    str(resolved_vad), providers=["CPUExecutionProvider"]
                )
                self._vad_backend = "silero_onnx"
            except Exception:
                self._vad_session = None
                self._vad_backend = "energy_spectral"

        if use_opensmile:
            try:
                import opensmile

                self._smile = opensmile.Smile(
                    feature_set=opensmile.FeatureSet.eGeMAPSv02,
                    feature_level=opensmile.FeatureLevel.Functionals,
                )
            except Exception:
                self._smile = None

    @property
    def vad_backend(self) -> str:
        return self._vad_backend

    def _estimate_vad_prob_onnx(self, audio: np.ndarray) -> float | None:
        """Run ONNX Silero VAD over 512-sample chunks (16 kHz) and return max speech prob."""
        if self._vad_session is None or self.sample_rate != 16000 or audio.size < 512:
            return None
        try:
            input_names = {inp.name for inp in self._vad_session.get_inputs()}
            sr_arr = np.array(16000, dtype=np.int64)
            probs: list[float] = []

            if "state" in input_names:
                # Silero VAD v5 ONNX interface: input (1, 576) = [context(64), chunk(512)], state (2, 1, 128), sr ()
                state = np.zeros((2, 1, 128), dtype=np.float32)
                context = np.zeros((1, 64), dtype=np.float32)
                for start in range(0, audio.size - 511, 512):
                    chunk = audio[start : start + 512].astype(np.float32).reshape(1, 512)
                    x = np.concatenate([context, chunk], axis=1)
                    out, state = self._vad_session.run(
                        None, {"input": x, "state": state, "sr": sr_arr}
                    )
                    context = chunk[:, -64:]
                    probs.append(float(np.asarray(out).reshape(-1)[0]))
            elif "h" in input_names and "c" in input_names:
                # Silero VAD v4 ONNX interface: input, h, c, sr
                h = np.zeros((2, 1, 64), dtype=np.float32)
                c = np.zeros((2, 1, 64), dtype=np.float32)
                for start in range(0, audio.size - 511, 512):
                    chunk = audio[start : start + 512].astype(np.float32).reshape(1, 512)
                    out, h, c = self._vad_session.run(
                        None, {"input": chunk, "h": h, "c": c, "sr": sr_arr}
                    )
                    probs.append(float(np.asarray(out).reshape(-1)[0]))
            if probs:
                return float(np.clip(max(probs), 0.0, 1.0))
        except Exception:
            return None
        return None

    def _estimate_vad_prob(self, audio: np.ndarray) -> float:
        """Estimate speech presence probability in [0, 1] (ONNX Silero VAD or spectral fallback)."""
        if audio.size < 160:
            return 0.0
        onnx_prob = self._estimate_vad_prob_onnx(audio)
        if onnx_prob is not None:
            return onnx_prob
        rms = float(np.sqrt(np.mean(audio * audio)))
        if rms < 1e-4:
            return 0.0
        spec = np.abs(np.fft.rfft(audio * np.hanning(audio.size))) ** 2
        freqs = np.fft.rfftfreq(audio.size, d=1.0 / self.sample_rate)
        speech_band = float(np.sum(spec[(freqs >= 100.0) & (freqs <= 3500.0)]))
        total = float(np.sum(spec)) + 1e-12
        band_ratio = speech_band / total
        # Smooth logistic score combining energy and speech-band concentration
        energy_score = min(rms / 0.02, 1.0)
        return float(np.clip(energy_score * (0.3 + 0.7 * band_ratio), 0.0, 1.0))

    def _extract_f0_semitones(self, audio: np.ndarray) -> tuple[float | None, int]:
        """Extract voiced-only F0 (75-500 Hz) via Praat parselmouth with autocorrelation fallback."""
        if audio.size < int(0.06 * self.sample_rate):
            return None, 0
        try:
            import parselmouth  # type: ignore[import-untyped]

            snd = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=self.sample_rate)
            pitch = snd.to_pitch(time_step=0.01, pitch_floor=75.0, pitch_ceiling=500.0)
            vals = pitch.selected_array["frequency"]
            voiced = vals[vals > 0.0]
            if voiced.size < self.min_voiced_frames:
                return None, int(voiced.size)
            st = np.array([hz_to_semitones_gemaps(float(f)) for f in voiced], dtype=float)
            st_smooth = _symmetric_3frame_smooth(st)
            return float(np.median(st_smooth)), int(voiced.size)
        except Exception:
            # Pure autocorrelation fallback over 40 ms frames
            frame_len = int(0.04 * self.sample_rate)
            hop = int(0.01 * self.sample_rate)
            min_lag = int(self.sample_rate / 500.0)
            max_lag = int(self.sample_rate / 75.0)
            f0s: list[float] = []
            for start in range(0, audio.size - frame_len, hop):
                seg = audio[start : start + frame_len]
                seg = seg - np.mean(seg)
                energy = float(np.dot(seg, seg))
                if energy < 1e-5:
                    continue
                ac = np.correlate(seg, seg, mode="full")[frame_len - 1 :]
                window = ac[min_lag : min(max_lag, ac.size)]
                if window.size == 0:
                    continue
                peak_idx = int(np.argmax(window))
                if window[peak_idx] / (ac[0] + 1e-12) > 0.35:
                    f0s.append(self.sample_rate / float(min_lag + peak_idx))
            if len(f0s) < self.min_voiced_frames:
                return None, len(f0s)
            st = np.array([hz_to_semitones_gemaps(f) for f in f0s], dtype=float)
            return float(np.median(_symmetric_3frame_smooth(st))), len(f0s)

    def _extract_egemaps_vocal_quality(
        self, audio: np.ndarray
    ) -> tuple[float | None, float | None, float | None, float | None]:
        """Extract (vocal_tension, jitter_local, shimmer_db, hnr_db) via eGeMAPSv02 or FFT."""
        if audio.size < 256:
            return None, None, None, None
        if self._smile is not None:
            try:
                df = self._smile.process_signal(audio, self.sample_rate)
                def _col(name: str) -> float | None:
                    if name in df.columns:
                        v = float(df[name].iloc[0])
                        return v if math.isfinite(v) else None
                    return None

                tension = _col("hammarbergIndexV_sma3nz_amean")
                jitter = _col("jitterLocal_sma3nz_amean")
                shimmer = _col("shimmerLocaldB_sma3nz_amean")
                hnr = _col("HNRdBACF_sma3nz_amean")
                if tension is not None:
                    return tension, jitter, shimmer, hnr
            except Exception:
                pass
        # Fast Hammarberg proxy: log ratio of peak energy in [0-2 kHz] vs [2-5 kHz]
        spec = np.abs(np.fft.rfft(audio * np.hanning(audio.size))) ** 2 + 1e-12
        freqs = np.fft.rfftfreq(audio.size, d=1.0 / self.sample_rate)
        low_band = spec[(freqs >= 100.0) & (freqs < 2000.0)]
        high_band = spec[(freqs >= 2000.0) & (freqs <= 5000.0)]
        if low_band.size == 0 or high_band.size == 0:
            return None, None, None, None
        ratio_db = 10.0 * math.log10(float(np.max(high_band)) / float(np.max(low_band)))
        return float(ratio_db), None, None, None

    def process_window(self, audio: np.ndarray, *, timestamp_ms: int) -> VoiceSample:
        """Process a 16 kHz mono float32 window into a quality-gated VoiceSample."""
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size > 0 else 0.0
        speech_prob = self._estimate_vad_prob(arr)
        is_voiced = speech_prob >= self.vad_threshold

        clicks = compute_pre_onset_keyclick_flux(arr, self.sample_rate)

        if not is_voiced:
            return VoiceSample(
                timestamp_ms=timestamp_ms,
                speech_prob=speech_prob,
                is_voiced=False,
                voiced_frame_count=0,
                pitch_f0_st=None,
                vocal_tension=None,
                pre_onset_clicks=clicks,
                rms_energy=rms,
                quality_ok=False,
            )

        f0_st, n_voiced = self._extract_f0_semitones(arr)
        if n_voiced >= self.min_voiced_frames:
            tension, jitter, shimmer, hnr = self._extract_egemaps_vocal_quality(arr)
        else:
            tension = jitter = shimmer = hnr = None
        quality_ok = n_voiced >= self.min_voiced_frames and f0_st is not None

        return VoiceSample(
            timestamp_ms=timestamp_ms,
            speech_prob=speech_prob,
            is_voiced=True,
            voiced_frame_count=n_voiced,
            pitch_f0_st=f0_st,
            vocal_tension=tension,
            jitter_local=jitter,
            shimmer_db=shimmer,
            hnr_db=hnr,
            pre_onset_clicks=clicks,
            rms_energy=rms,
            quality_ok=quality_ok,
        )
