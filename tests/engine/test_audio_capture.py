"""Audio capture ring-buffer, device listing, and VoiceMetricExtractor tests."""

from __future__ import annotations

import numpy as np
import pytest

from msm_engine.capture.audio_source import AudioRingBuffer, list_audio_devices
from msm_engine.extractors.voice_metrics import VoiceMetricExtractor, hz_to_semitones_gemaps


def test_audio_ring_buffer_wraparound() -> None:
    ring = AudioRingBuffer(sample_rate=100, duration_s=1.0)
    ring.write(np.arange(60, dtype=np.float32))
    ring.write(np.arange(60, 140, dtype=np.float32))
    latest = ring.read_latest(0.5)
    assert latest.size == 50
    assert np.allclose(latest, np.arange(90, 140, dtype=np.float32))


def test_list_audio_devices_returns_list() -> None:
    devices = list_audio_devices()
    assert isinstance(devices, list)


def test_voice_metrics_f0_and_silence_gating() -> None:
    sr = 16000
    # Use deterministic spectral VAD for synthetic pure-harmonic tone verification
    ext = VoiceMetricExtractor(
        sample_rate=sr, vad_threshold=0.45, min_voiced_frames=5, auto_discover_vad=False
    )
    assert ext.vad_backend == "energy_spectral"

    # Pure silence -> gated out
    silence = np.zeros(sr, dtype=np.float32)
    s_quiet = ext.process_window(silence, timestamp_ms=1000)
    assert s_quiet.is_voiced is False
    assert s_quiet.quality_ok is False
    assert s_quiet.pitch_f0_st is None

    # Synthetic 180 Hz voiced vowel-like harmonic tone
    t = np.arange(sr, dtype=np.float32) / sr
    tone = (
        0.25 * np.sin(2.0 * np.pi * 180.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 360.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 540.0 * t)
    ).astype(np.float32)
    s_voiced = ext.process_window(tone, timestamp_ms=2000)
    assert s_voiced.is_voiced is True
    assert s_voiced.quality_ok is True
    assert s_voiced.pitch_f0_st == pytest.approx(hz_to_semitones_gemaps(180.0), abs=0.5)
    assert s_voiced.vocal_tension is not None


def test_silero_onnx_vad_backend_when_present() -> None:
    """When silero_vad.onnx is downloaded, verify ONNX Runtime inference runs cleanly."""
    ext = VoiceMetricExtractor(sample_rate=16000, auto_discover_vad=True)
    silence = np.zeros(16000, dtype=np.float32)
    res = ext.process_window(silence, timestamp_ms=500)
    assert res.is_voiced is False
    assert 0.0 <= res.speech_prob <= 1.0
