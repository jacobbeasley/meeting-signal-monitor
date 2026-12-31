"""Offline import pipeline, BH-FDR screening, and PELT changepoint tests (I-04)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from msm_engine.capture.diarizer import SpeakerSegment
from msm_engine.capture.file_source import (
    OfflineFileAnalyzer,
    load_audio_file,
    read_video_frame_at,
)
from msm_engine.scoring.changepoint import detect_regime_shifts


def _tone(sr: int, duration_s: float, f0_hz: float = 160.0) -> np.ndarray:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    return (
        0.25 * np.sin(2.0 * np.pi * f0_hz * t)
        + 0.12 * np.sin(2.0 * np.pi * 2.0 * f0_hz * t)
    ).astype(np.float32)


def test_i04_offline_diarized_turn_latencies_and_fdr(tmp_path: Path) -> None:
    sr = 16000
    # Build a synthetic 2-speaker interview WAV:
    # 4 baseline turns (short 0.5s latency, 160 Hz pitch) + 2 elevated turns (2.5s latency, 220 Hz)
    parts: list[np.ndarray] = []
    segs: list[SpeakerSegment] = []
    cursor_ms = 0

    def _add_silence(dur_s: float) -> None:
        nonlocal cursor_ms
        n = int(sr * dur_s)
        parts.append(np.zeros(n, dtype=np.float32))
        cursor_ms += int(round(dur_s * 1000))

    def _add_speech(speaker: str, dur_s: float, f0: float) -> None:
        nonlocal cursor_ms
        wave = _tone(sr, dur_s, f0_hz=f0)
        start = cursor_ms
        parts.append(wave)
        cursor_ms += int(round(dur_s * 1000))
        segs.append(SpeakerSegment(speaker=speaker, start_ms=start, end_ms=cursor_ms))

    latencies = [0.4, 0.5, 0.45, 0.55, 2.8, 3.1]
    pitches = [160.0, 162.0, 158.0, 161.0, 235.0, 245.0]
    for rt, f0 in zip(latencies, pitches, strict=True):
        _add_speech("INTERVIEWER", 1.2, 130.0)
        _add_silence(rt)
        _add_speech("CANDIDATE", 1.8 if rt < 1.0 else 0.7, f0)
        _add_silence(0.8)

    wav_path = tmp_path / "interview.wav"
    sf.write(str(wav_path), np.concatenate(parts), sr)

    analyzer = OfflineFileAnalyzer(prior_deception=0.25, target_lr=1.5, fdr_q=0.05, baseline_fraction=0.5)
    report = analyzer.analyze_file(wav_path, known_segments=segs)

    assert len(report.turn_probes) == 6
    for probe, expected_rt in zip(report.turn_probes, latencies, strict=True):
        assert probe.response_latency_s == pytest.approx(expected_rt, abs=0.02)

    # Elevated turns (indices 4 & 5) should score higher LLR than baseline turns
    base_llrs = [p.turn_llr or 0.0 for p in report.turn_probes[:4]]
    elev_llrs = [p.turn_llr or 0.0 for p in report.turn_probes[4:]]
    assert min(elev_llrs) > max(base_llrs)

    # Zero-token VAD fallback also runs cleanly without known_segments
    report_vad = analyzer.analyze_file(wav_path, known_segments=None)
    assert report_vad.diarization_backend == "vad_fallback"
    assert len(report_vad.segments) >= 6


def test_pelt_regime_shift_detection() -> None:
    rng = np.random.default_rng(7)
    seg1 = rng.normal(0.0, 0.2, size=(20, 2))
    seg2 = rng.normal(3.5, 0.2, size=(20, 2))
    shifts = detect_regime_shifts(np.vstack([seg1, seg2]), penalty=4.0, min_size=5)
    assert len(shifts) >= 1
    assert any(17 <= idx <= 23 for idx in shifts)


def test_pyav_mp4_audio_and_frame_roundtrip(tmp_path: Path) -> None:
    """Synthesize a real MP4 (video + audio) via PyAV and verify decode + frame seek."""
    import av

    mp4_path = tmp_path / "synthetic_clip.mp4"
    sr = 16000
    fps = 10
    duration_s = 1

    with av.open(str(mp4_path), mode="w") as container:
        v_stream = container.add_stream("mpeg4", rate=fps)
        v_stream.width = 160
        v_stream.height = 120
        v_stream.pix_fmt = "yuv420p"

        a_stream = container.add_stream("aac", rate=sr)
        a_stream.layout = "mono"

        for i in range(fps * duration_s):
            img = np.full((120, 160, 3), 40 + i * 15, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for packet in v_stream.encode(frame):
                container.mux(packet)
        for packet in v_stream.encode():
            container.mux(packet)

        t = np.arange(sr * duration_s, dtype=np.float32) / sr
        samples = (0.3 * np.sin(2.0 * np.pi * 200.0 * t)).astype(np.float32)
        chunk_size = 1024
        for start in range(0, samples.size, chunk_size):
            chunk = samples[start : start + chunk_size]
            if chunk.size < chunk_size:
                chunk = np.pad(chunk, (0, chunk_size - chunk.size))
            aframe = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
            aframe.sample_rate = sr
            for packet in a_stream.encode(aframe):
                container.mux(packet)
        for packet in a_stream.encode():
            container.mux(packet)

    decoded_audio, decoded_sr = load_audio_file(mp4_path, target_sr=16000)
    assert decoded_sr == 16000
    assert decoded_audio.size >= 8000

    rgb = read_video_frame_at(mp4_path, timestamp_ms=300)
    assert rgb is not None
    assert rgb.shape == (120, 160, 3)
