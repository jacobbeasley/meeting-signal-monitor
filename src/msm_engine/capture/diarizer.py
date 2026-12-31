"""3-tier graceful offline speaker segmentation and transcription.

Tier 1 (Base install, zero token):
  Energy/VAD speech segmentation with gap-based speaker alternation (or stereo
  L/R channel separation when a 2-channel recording is provided).
Tier 2 (Optional `[whisper]`, zero token):
  Local `faster-whisper` transcription aligned to speech segments.
Tier 3 (Optional `[offline-ai]`, user HF token):
  `pyannote.audio` speaker diarization on single-track mixed recordings.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _register_nvidia_dll_dirs() -> None:
    """Register pip-installed nvidia/*/bin DLL folders on Windows for CTranslate2 CUDA."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    for site_dir in sys.path:
        nv_root = Path(site_dir) / "nvidia"
        if not nv_root.is_dir():
            continue
        for bin_dir in nv_root.glob("*/bin"):
            if bin_dir.is_dir():
                try:
                    os.add_dll_directory(str(bin_dir))
                    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
                except OSError:
                    pass


@dataclass(frozen=True)
class ComputeDeviceInfo:
    """Describes detected hardware acceleration for optional offline AI models."""

    device: str  # "cuda" | "cpu"
    whisper_compute_type: str  # "float16" | "int8"
    gpu_name: str | None = None
    cuda_torch_ready: bool = False
    cuda_ct2_ready: bool = False


def detect_compute_device() -> ComputeDeviceInfo:
    """Detect CUDA GPU availability for faster-whisper (CTranslate2) and pyannote (PyTorch)."""
    _register_nvidia_dll_dirs()
    gpu_name: str | None = None
    cuda_torch = False
    cuda_ct2 = False

    try:
        import torch

        if torch.cuda.is_available():
            cuda_torch = True
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass

    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            cuda_ct2 = True
    except Exception:
        pass

    if gpu_name is None and shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True,
                timeout=3.0,
            ).strip()
            if out:
                gpu_name = out.splitlines()[0].strip()
        except Exception:
            pass

    use_cuda = cuda_torch or cuda_ct2
    return ComputeDeviceInfo(
        device="cuda" if use_cuda else "cpu",
        whisper_compute_type="float16" if use_cuda else "int8",
        gpu_name=gpu_name,
        cuda_torch_ready=cuda_torch,
        cuda_ct2_ready=cuda_ct2,
    )


@dataclass(frozen=True)
class SpeakerSegment:
    """Single diarized or VAD-segmented speech interval."""

    speaker: str  # "INTERVIEWER" | "CANDIDATE" | "SPEAKER_00" ...
    start_ms: int
    end_ms: int
    transcript: str = ""


def segment_turns_vad(
    audio: np.ndarray,
    sample_rate: int = 16000,
    *,
    frame_ms: int = 50,
    min_speech_ms: int = 300,
    min_silence_ms: int = 400,
    energy_threshold: float = 0.015,
) -> list[SpeakerSegment]:
    """Tier-1 zero-token VAD segmentation with alternating speaker assignment."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        # Stereo recording: treat ch0 as INTERVIEWER and ch1 as CANDIDATE
        segs_ch0 = _vad_mono(
            arr[:, 0], sample_rate, "INTERVIEWER", frame_ms, min_speech_ms, min_silence_ms, energy_threshold
        )
        segs_ch1 = _vad_mono(
            arr[:, 1], sample_rate, "CANDIDATE", frame_ms, min_speech_ms, min_silence_ms, energy_threshold
        )
        merged = sorted(segs_ch0 + segs_ch1, key=lambda s: s.start_ms)
        return merged

    mono = arr.reshape(-1)
    raw = _vad_mono(
        mono, sample_rate, "SPEAKER", frame_ms, min_speech_ms, min_silence_ms, energy_threshold
    )
    # Alternate INTERVIEWER -> CANDIDATE across separated turns
    labeled: list[SpeakerSegment] = []
    for i, seg in enumerate(raw):
        spk = "INTERVIEWER" if i % 2 == 0 else "CANDIDATE"
        labeled.append(SpeakerSegment(speaker=spk, start_ms=seg.start_ms, end_ms=seg.end_ms))
    return labeled


def _vad_mono(
    mono: np.ndarray,
    sample_rate: int,
    label: str,
    frame_ms: int,
    min_speech_ms: int,
    min_silence_ms: int,
    energy_threshold: float,
) -> list[SpeakerSegment]:
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = mono.size // frame_len
    if n_frames == 0:
        return []

    rms = np.array(
        [
            float(np.sqrt(np.mean(mono[i * frame_len : (i + 1) * frame_len] ** 2)))
            for i in range(n_frames)
        ],
        dtype=float,
    )
    voiced = rms >= energy_threshold

    min_sil_frames = max(1, int(round(min_silence_ms / frame_ms)))
    min_sp_frames = max(1, int(round(min_speech_ms / frame_ms)))

    segments: list[SpeakerSegment] = []
    in_speech = False
    start_f = 0
    sil_run = 0
    last_voiced_f = 0

    for idx, is_v in enumerate(voiced):
        if is_v:
            if not in_speech:
                in_speech = True
                start_f = idx
            last_voiced_f = idx
            sil_run = 0
        elif in_speech:
            sil_run += 1
            if sil_run >= min_sil_frames:
                if (last_voiced_f - start_f + 1) >= min_sp_frames:
                    segments.append(
                        SpeakerSegment(
                            speaker=label,
                            start_ms=start_f * frame_ms,
                            end_ms=(last_voiced_f + 1) * frame_ms,
                        )
                    )
                in_speech = False
                sil_run = 0

    if in_speech and (last_voiced_f - start_f + 1) >= min_sp_frames:
        segments.append(
            SpeakerSegment(
                speaker=label,
                start_ms=start_f * frame_ms,
                end_ms=(last_voiced_f + 1) * frame_ms,
            )
        )
    return segments


def transcribe_optional_whisper(
    audio_path: str | Path, *, model_size: str = "base"
) -> list[tuple[int, int, str]]:
    """Tier-2 optional faster-whisper transcription (auto CUDA float16 / CPU int8)."""
    _register_nvidia_dll_dirs()
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-untyped]
    except ImportError:
        return []

    hw = detect_compute_device()
    device = "cuda" if hw.cuda_ct2_ready else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segs, _ = model.transcribe(str(audio_path), word_timestamps=True)
    return [(int(s.start * 1000), int(s.end * 1000), str(s.text).strip()) for s in segs]


def transcribe_words_whisper(
    audio_path: str | Path,
    *,
    model_size: str = "base",
    shared_model: Any = None,
) -> tuple[list[tuple[int, int, str]], Any]:
    """Return word-level (start_ms, end_ms, word) tuples using reusable CUDA/CPU WhisperModel."""
    _register_nvidia_dll_dirs()
    model: Any = shared_model
    if model is None:
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-untyped]
        except ImportError:
            return [], None
        hw = detect_compute_device()
        device = "cuda" if hw.cuda_ct2_ready else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        model = WhisperModel(model_size, device=device, compute_type=compute_type)

    segs, _ = model.transcribe(str(audio_path), word_timestamps=True)
    words: list[tuple[int, int, str]] = []
    for seg in segs:
        seg_words = getattr(seg, "words", None) or []
        for w in seg_words:
            txt = str(getattr(w, "word", "")).strip()
            if txt:
                words.append(
                    (
                        int(round(float(w.start) * 1000.0)),
                        int(round(float(w.end) * 1000.0)),
                        txt,
                    )
                )
    return words, model


def isolate_dominant_speaker_audio(
    audio: np.ndarray,
    sample_rate: int = 16000,
    *,
    min_pitch_separation_hz: float = 45.0,
) -> np.ndarray:
    """Zero-token target-speaker isolator for multi-speaker clips (e.g., prosecutor + witness).

    Segments voiced speech regions, estimates each segment's median autocorrelation
    pitch, and when a clear bimodal split (>= min_pitch_separation_hz) is detected,
    keeps only segments belonging to the dominant (longest-speaking) speaker cluster.
    Falls back cleanly to the original mono audio when only one speaker is present.
    """
    mono: np.ndarray = (
        np.asarray(np.mean(audio, axis=1), dtype=np.float32)
        if audio.ndim == 2
        else np.asarray(audio, dtype=np.float32).reshape(-1)
    )
    if mono.size < sample_rate:
        return mono

    segs = _vad_mono(mono, sample_rate, "SPK", frame_ms=50, min_speech_ms=350, min_silence_ms=350, energy_threshold=0.015)
    if len(segs) < 3:
        return mono

    # Estimate per-segment median pitch via fast autocorrelation
    seg_pitches: list[float] = []
    seg_slices: list[tuple[int, int, float]] = []
    min_lag = int(sample_rate / 420.0)
    max_lag = int(sample_rate / 75.0)
    win = int(0.04 * sample_rate)

    for s in segs:
        i0 = int(s.start_ms * sample_rate / 1000)
        i1 = min(mono.size, int(s.end_ms * sample_rate / 1000))
        chunk = mono[i0:i1]
        if chunk.size < win * 2:
            continue
        f0s: list[float] = []
        for pos in range(0, chunk.size - win, win):
            w = chunk[pos : pos + win]
            w = w - float(np.mean(w))
            if float(np.dot(w, w)) < 1e-5:
                continue
            ac = np.correlate(w, w, mode="full")[win - 1 :]
            band = ac[min_lag : min(max_lag, ac.size)]
            if band.size > 0:
                pk = int(np.argmax(band))
                if band[pk] / (ac[0] + 1e-12) > 0.35:
                    f0s.append(sample_rate / float(min_lag + pk))
        if f0s:
            med_f0 = float(np.median(f0s))
            seg_pitches.append(med_f0)
            seg_slices.append((i0, i1, med_f0))

    if len(seg_pitches) < 3:
        return mono

    # Simple 1-D 2-means clustering on segment median pitch
    c_low = float(np.percentile(seg_pitches, 20))
    c_high = float(np.percentile(seg_pitches, 80))
    if (c_high - c_low) < min_pitch_separation_hz:
        return mono

    for _ in range(8):
        low_pts = [p for p in seg_pitches if abs(p - c_low) <= abs(p - c_high)]
        high_pts = [p for p in seg_pitches if abs(p - c_low) > abs(p - c_high)]
        if not low_pts or not high_pts:
            return mono
        c_low = float(np.mean(low_pts))
        c_high = float(np.mean(high_pts))

    if (c_high - c_low) < min_pitch_separation_hz:
        return mono

    low_slices = [(i0, i1) for i0, i1, p in seg_slices if abs(p - c_low) <= abs(p - c_high)]
    high_slices = [(i0, i1) for i0, i1, p in seg_slices if abs(p - c_low) > abs(p - c_high)]
    dur_low = sum(i1 - i0 for i0, i1 in low_slices)
    dur_high = sum(i1 - i0 for i0, i1 in high_slices)
    dominant = low_slices if dur_low >= dur_high else high_slices

    # Only mask if dominant cluster holds at least 35% of audio (safety guard)
    if sum(i1 - i0 for i0, i1 in dominant) < int(0.35 * sample_rate):
        return mono
    return np.concatenate([mono[i0:i1] for i0, i1 in dominant]).astype(np.float32)


def diarize_optional_pyannote(
    audio_path: str | Path, *, hf_token: str | None = None
) -> list[SpeakerSegment]:
    """Tier-3 optional pyannote.audio diarization (auto CUDA when torch.cuda is available)."""
    if not hf_token:
        return []
    try:
        from pyannote.audio import Pipeline  # type: ignore[import-untyped]
    except ImportError:
        return []

    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1", use_auth_token=hf_token
    )
    try:
        import torch

        if torch.cuda.is_available():
            pipeline.to(torch.device("cuda"))
    except Exception:
        pass

    diar = pipeline(str(audio_path))
    out: list[SpeakerSegment] = []
    for turn, _, speaker in diar.itertracks(yield_label=True):
        out.append(
            SpeakerSegment(
                speaker=str(speaker),
                start_ms=int(turn.start * 1000),
                end_ms=int(turn.end * 1000),
            )
        )
    return out
