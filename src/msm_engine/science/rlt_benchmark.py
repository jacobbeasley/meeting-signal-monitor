"""Real-Life Trial (RLT) Multimodal Deception Benchmark & Cross-Validation Harness.

Automatically downloads and caches the open University of Michigan LIT Lab
Real-Life Deception Detection Dataset (Perez-Rosas et al., ICMI 2015: 121 real
courtroom trial clips — 61 deceptive, 60 truthful) into `data/rlt/` (gitignored).

Extracts real audiovisual features via:
- PyAV audio decode -> ONNX Silero VAD + Praat F0 (GeMAPS semitones) + vocal tension
- PyAV video decode (~4 FPS) -> MediaPipe Tasks 478-landmark FaceLandmarker (EAR blinks, head RMS)

Evaluates strictly out-of-sample via 5-fold stratified cross-validation (fitting
RobustBaseline and Ledoit-Wolf R_LW strictly on training-fold truthful clips).
"""

from __future__ import annotations

import json
import math
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msm_engine.capture.diarizer import (
    isolate_dominant_speaker_audio,
    transcribe_words_whisper,
)
from msm_engine.capture.file_source import load_audio_file
from msm_engine.capture.models import find_existing_face_landmarker
from msm_engine.capture.video_source import downscale_rgb
from msm_engine.core.types import FramePacket
from msm_engine.extractors.face_metrics import FaceMetricExtractor
from msm_engine.extractors.voice_metrics import VoiceMetricExtractor
from msm_engine.science.mu3d_benchmark import compute_roc_auc
from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    ChainedBayesianCalculator,
    CueSpec,
    RobustBaseline,
    TurnObservation,
    fit_platt_calibration,
    sigmoid,
)
from msm_engine.scoring.linguistic_metrics import compute_linguistic_metrics
from msm_engine.scoring.statement_analyzer import compute_word_disfluency_metrics

RLT_DATASET_URL = (
    "https://web.eecs.umich.edu/~mihalcea/downloads/RealLifeDeceptionDetection.2016.zip"
)
RLT_ZIP_NAME = "RealLifeDeceptionDetection.2016.zip"
DEFAULT_RLT_DIR = Path("data/rlt")

# Extended multimodal candidate cues for empirical 5-fold CV benchmarking
EXTENDED_RLT_CUES: tuple[CueSpec, ...] = DEFAULT_DECEPTION_CUES + (
    CueSpec(
        name="facial_tension",
        raw_d=0.30,
        reliability_rho=0.85,
        context_kappa=0.80,
        direction=1,
        mad_floor=0.02,
        citation="MediaPipe 52 ARKit blendshapes (browDown/mouthPress/jawForward/eyeSquint)",
        is_empirical=False,
    ),
    CueSpec(
        name="gaze_aversion_proxy",
        raw_d=0.20,
        reliability_rho=0.80,
        context_kappa=0.70,
        direction=1,
        mad_floor=0.02,
        citation="MediaPipe non-directional gaze excursion blendshapes",
        is_empirical=False,
    ),
    CueSpec(
        name="jitter_local",
        raw_d=0.25,
        reliability_rho=0.75,
        context_kappa=0.85,
        direction=1,
        mad_floor=0.005,
        citation="Eyben et al. (2016) eGeMAPSv02 jitterLocal",
        is_empirical=True,
    ),
    CueSpec(
        name="shimmer_db",
        raw_d=0.25,
        reliability_rho=0.75,
        context_kappa=0.85,
        direction=1,
        mad_floor=0.05,
        citation="Eyben et al. (2016) eGeMAPSv02 shimmerLocaldB",
        is_empirical=True,
    ),
    CueSpec(
        name="hnr_db",
        raw_d=-0.25,
        reliability_rho=0.75,
        context_kappa=0.85,
        direction=-1,
        mad_floor=0.30,
        citation="Eyben et al. (2016) eGeMAPSv02 HNRdBACF",
        is_empirical=True,
    ),
    CueSpec(
        name="speech_rate_wps",
        raw_d=-0.25,
        reliability_rho=0.90,
        context_kappa=0.80,
        direction=-1,
        mad_floor=0.25,
        citation="Whisper word-timestamp articulation rate (words/sec)",
        is_empirical=False,
    ),
    CueSpec(
        name="mid_clause_pause_ratio",
        raw_d=0.30,
        reliability_rho=0.90,
        context_kappa=0.80,
        direction=1,
        mad_floor=0.03,
        citation="Whisper word-timestamp inter-word pause ratio (>=250ms)",
        is_empirical=False,
    ),
    CueSpec(
        name="filler_density",
        raw_d=0.25,
        reliability_rho=0.90,
        context_kappa=0.80,
        direction=1,
        mad_floor=0.02,
        citation="Whisper lexical disfluency / hedge token density",
        is_empirical=False,
    ),
    # v2.2 Verbal / Linguistic CBCA & Reality-Monitoring cues (Hauch et al., 2015)
    CueSpec(
        name="first_person_ratio",
        raw_d=-0.25,
        reliability_rho=0.95,
        context_kappa=0.85,
        direction=-1,
        mad_floor=0.02,
        citation="Hauch et al. (2015); DePaulo et al. (2003) — pronoun distancing",
        is_empirical=True,
    ),
    CueSpec(
        name="detail_specificity",
        raw_d=-0.30,
        reliability_rho=0.90,
        context_kappa=0.85,
        direction=-1,
        mad_floor=0.02,
        citation="Hauch et al. (2015) — Reality Monitoring concrete detail density",
        is_empirical=True,
    ),
    CueSpec(
        name="lexical_diversity",
        raw_d=-0.25,
        reliability_rho=0.95,
        context_kappa=0.85,
        direction=-1,
        mad_floor=0.03,
        citation="Hauch et al. (2015) — MATTR lexical diversity",
        is_empirical=True,
    ),
    CueSpec(
        name="cognitive_complexity",
        raw_d=-0.20,
        reliability_rho=0.90,
        context_kappa=0.80,
        direction=-1,
        mad_floor=0.01,
        citation="Hauch et al. (2015) — exclusive & causation markers",
        is_empirical=True,
    ),
    # v2.2 Temporal trajectory feature (onset-to-offset pitch rise)
    CueSpec(
        name="pitch_f0_slope",
        raw_d=0.20,
        reliability_rho=0.80,
        context_kappa=0.80,
        direction=1,
        mad_floor=0.10,
        citation="Within-utterance voiced F0 linear trajectory slope",
        is_empirical=False,
    ),
)


@dataclass(frozen=True)
class RltClipMeta:
    clip_id: str
    is_deceptive: bool
    path: Path


@dataclass(frozen=True)
class RltClipFeatures:
    meta: RltClipMeta
    features: dict[str, float | None]
    face_tracked_ratio: float = 0.0


@dataclass(frozen=True)
class RltMetrics:
    n_clips: int
    n_deceptive: int
    n_truthful: int
    roc_auc: float
    accuracy: float
    balanced_accuracy: float
    sensitivity: float
    specificity: float
    ppv: float | None
    brier_score: float
    empirical_cue_d: dict[str, float]
    # 3-way abstention metrics (P(D|E) in (0.40, 0.60) = Uncertain / Insufficient Signal)
    decided_count: int = 0
    abstained_count: int = 0
    decided_accuracy: float = 0.0
    decided_tp: int = 0
    decided_fn: int = 0
    decided_fp: int = 0
    decided_tn: int = 0


@dataclass(frozen=True)
class RltBenchmarkReport:
    untuned_metrics: RltMetrics
    cv_tuned_metrics: RltMetrics
    face_tracked_clips: int
    audio_extracted_clips: int


def ensure_rlt_dataset(rlt_dir: Path = DEFAULT_RLT_DIR, *, timeout: float = 120.0) -> Path:
    """Ensure the Real-Life Trial dataset is downloaded and extracted under `rlt_dir`."""
    extracted = rlt_dir / "extracted"
    if extracted.is_dir() and any(extracted.rglob("*.mp4")):
        return extracted

    rlt_dir.mkdir(parents=True, exist_ok=True)
    zip_path = rlt_dir / RLT_ZIP_NAME
    if not zip_path.is_file() or zip_path.stat().st_size < 10_000_000:
        tmp = zip_path.with_suffix(".zip.part")
        req = urllib.request.Request(
            RLT_DATASET_URL, headers={"User-Agent": "MeetingSignalMonitor/2.0"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(zip_path)

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extracted)
    return extracted


def discover_rlt_clips(rlt_dir: Path = DEFAULT_RLT_DIR) -> list[RltClipMeta]:
    """Discover all labeled `.mp4` clips under `rlt_dir`."""
    extracted = rlt_dir / "extracted"
    search_root = extracted if extracted.is_dir() else rlt_dir
    if not search_root.is_dir():
        return []

    clips: list[RltClipMeta] = []
    for p in sorted(search_root.rglob("*.mp4")):
        if "__macosx" in [part.lower() for part in p.parts] or p.name.startswith("._"):
            continue
        parts_lower = [part.lower() for part in p.parts]
        name_lower = p.stem.lower()
        if any("deceptive" in pt for pt in parts_lower) or "lie" in name_lower:
            is_dec = True
        elif any("truthful" in pt for pt in parts_lower) or "truth" in name_lower:
            is_dec = False
        else:
            continue
        clips.append(RltClipMeta(clip_id=p.stem, is_deceptive=is_dec, path=p))
    return clips


def _extract_video_features(
    video_path: Path,
    *,
    face_model_path: Path | None,
    face_extractor: FaceMetricExtractor | None = None,
    sample_fps: float = 4.0,
) -> tuple[float | None, float | None, float | None, float | None, float]:
    """Extract (blink_suppression, head_motion_rms, facial_tension, gaze_aversion, tracked_ratio)."""
    owns_ext = face_extractor is None
    if face_extractor is None:
        if face_model_path is None or not face_model_path.is_file():
            return None, None, None, None, 0.0
        face_ext = FaceMetricExtractor(
            model_path=face_model_path, auto_discover_model=False, running_mode="IMAGE"
        )
    else:
        face_ext = face_extractor
        face_ext.reset_state()

    try:
        import av

        blinks: list[float] = []
        motions: list[float] = []
        tensions: list[float] = []
        aversions: list[float] = []
        total_sampled = 0
        tracked = 0
        min_step_ms = int(round(1000.0 / max(sample_fps, 0.5)))
        last_ts_ms = -min_step_ms

        try:
            with av.open(str(video_path)) as container:
                v_streams = [s for s in container.streams if s.type == "video"]
                if not v_streams:
                    return None, None, None, None, 0.0
                stream = v_streams[0]
                tb = float(stream.time_base) if stream.time_base is not None else 1.0 / 30.0
                for idx, frame in enumerate(container.decode(video=0)):
                    ts_ms = (
                        int(round(frame.pts * tb * 1000.0))
                        if frame.pts is not None
                        else int(idx * 33)
                    )
                    if ts_ms <= last_ts_ms or (ts_ms - last_ts_ms) < min_step_ms:
                        continue
                    last_ts_ms = ts_ms
                    total_sampled += 1
                    rgb = downscale_rgb(frame.to_ndarray(format="rgb24"), max_width=480)
                    pkt = FramePacket(
                        timestamp_ms=ts_ms,
                        rgb_frame=rgb,
                        source_name=video_path.name,
                        width=int(rgb.shape[1]),
                        height=int(rgb.shape[0]),
                    )
                    sample = face_ext.process_frame(pkt)
                    if sample.quality_ok:
                        tracked += 1
                        if sample.blink_rate_bpm is not None:
                            blinks.append(sample.blink_rate_bpm)
                        if sample.head_motion_rms is not None:
                            motions.append(sample.head_motion_rms)
                        if sample.facial_tension is not None:
                            tensions.append(sample.facial_tension)
                        if sample.gaze_aversion_proxy is not None:
                            aversions.append(sample.gaze_aversion_proxy)
        finally:
            if owns_ext:
                face_ext.close()

        ratio = tracked / float(max(total_sampled, 1))
        blink_val = -float(np.median(blinks)) if blinks else None
        motion_val = float(np.median(motions)) if motions else None
        tension_val = float(np.median(tensions)) if tensions else None
        aversion_val = float(np.median(aversions)) if aversions else None
        return blink_val, motion_val, tension_val, aversion_val, ratio
    except Exception:
        return None, None, None, None, 0.0


def extract_rlt_clip_features(
    meta: RltClipMeta,
    *,
    face_model_path: Path | None = None,
    face_extractor: FaceMetricExtractor | None = None,
    voice_extractor: VoiceMetricExtractor | None = None,
    smile_extractor: VoiceMetricExtractor | None = None,
    whisper_model: object | None = None,
    cached_video: tuple[float | None, float | None, float | None, float | None, float] | None = None,
    enable_video: bool = True,
    enable_whisper: bool = True,
) -> tuple[RltClipFeatures, object | None]:
    """Extract full multimodal (isolated-speaker Praat + eGeMAPS + MediaPipe + Whisper CBCA) features."""
    audio, sr = load_audio_file(meta.path, target_sr=16000)
    raw_mono: np.ndarray = (
        np.asarray(np.mean(audio, axis=1), dtype=np.float32)
        if audio.ndim == 2
        else np.asarray(audio, dtype=np.float32)
    )
    # Upgrade 2: isolate dominant speaker audio before vocal DSP
    mono = isolate_dominant_speaker_audio(raw_mono, sample_rate=sr)
    voice = voice_extractor or VoiceMetricExtractor(
        sample_rate=sr, auto_discover_vad=True, use_opensmile=False
    )

    win_len = sr
    hop = sr // 2
    f0s: list[float] = []
    tensions: list[float] = []
    voiced_windows = 0
    total_windows = 0

    for start in range(0, max(1, mono.size - win_len + 1), hop):
        seg = mono[start : start + win_len]
        total_windows += 1
        vs = voice.process_window(seg, timestamp_ms=int(start * 1000 / sr))
        if vs.is_voiced:
            voiced_windows += 1
        if vs.pitch_f0_st is not None:
            f0s.append(vs.pitch_f0_st)
        if vs.vocal_tension is not None:
            tensions.append(vs.vocal_tension)

    # Upgrade 3: within-clip F0 temporal trajectory slope
    pitch_slope: float | None = None
    if len(f0s) >= 4:
        t_axis = np.linspace(0.0, 1.0, len(f0s))
        pitch_slope = float(np.polyfit(t_axis, np.asarray(f0s, dtype=float), 1)[0])

    # Run openSMILE eGeMAPSv02 ONCE per isolated-speaker clip
    smile_tension: float | None = None
    jitter_val: float | None = None
    shimmer_val: float | None = None
    hnr_val: float | None = None
    if smile_extractor is not None and mono.size >= sr // 2:
        smile_tension, jitter_val, shimmer_val, hnr_val = (
            smile_extractor._extract_egemaps_vocal_quality(mono)
        )

    dur_s = float(raw_mono.size) / float(max(sr, 1))
    voiced_ratio = voiced_windows / float(max(total_windows, 1))

    onset_s = 0.0
    frame_len = int(0.05 * sr)
    for idx in range(0, raw_mono.size - frame_len, frame_len):
        if float(np.sqrt(np.mean(raw_mono[idx : idx + frame_len] ** 2))) >= 0.015:
            onset_s = idx / float(sr)
            break

    blink_val: float | None = None
    motion_val: float | None = None
    facial_tension: float | None = None
    gaze_aversion: float | None = None
    tracked_ratio = 0.0
    if cached_video is not None:
        blink_val, motion_val, facial_tension, gaze_aversion, tracked_ratio = cached_video
    elif enable_video:
        resolved_face = face_model_path or find_existing_face_landmarker()
        blink_val, motion_val, facial_tension, gaze_aversion, tracked_ratio = (
            _extract_video_features(
                meta.path,
                face_model_path=resolved_face,
                face_extractor=face_extractor,
                sample_fps=4.0,
            )
        )

    speech_rate: float | None = None
    pause_ratio: float | None = None
    filler_dens: float | None = None
    fp_ratio: float | None = None
    detail_spec: float | None = None
    lex_div: float | None = None
    cog_comp: float | None = None
    updated_whisper = whisper_model
    if enable_whisper:
        words, updated_whisper = transcribe_words_whisper(
            meta.path, model_size="base", shared_model=whisper_model
        )
        disf = compute_word_disfluency_metrics(words)
        speech_rate = disf.speech_rate_wps
        pause_ratio = disf.mid_clause_pause_ratio
        filler_dens = disf.filler_density
        transcript = " ".join(w[2] for w in words)
        ling = compute_linguistic_metrics(transcript)
        fp_ratio = ling.first_person_ratio
        detail_spec = ling.detail_specificity
        lex_div = ling.lexical_diversity
        cog_comp = ling.cognitive_complexity

    clip_feats = RltClipFeatures(
        meta=meta,
        features={
            "rt_latency": onset_s,
            "blink_rebound": blink_val,
            "head_rigidity": motion_val,
            "pitch_f0_st": float(np.median(f0s)) if f0s else None,
            "pitch_f0_slope": pitch_slope,
            "vocal_tension": (
                smile_tension
                if smile_tension is not None
                else (float(np.median(tensions)) if tensions else None)
            ),
            "msg_duration_s": dur_s * max(voiced_ratio, 0.1),
            "facial_tension": facial_tension,
            "gaze_aversion_proxy": gaze_aversion,
            "jitter_local": jitter_val,
            "shimmer_db": shimmer_val,
            "hnr_db": hnr_val,
            "speech_rate_wps": speech_rate,
            "mid_clause_pause_ratio": pause_ratio,
            "filler_density": filler_dens,
            "first_person_ratio": fp_ratio,
            "detail_specificity": detail_spec,
            "lexical_diversity": lex_div,
            "cognitive_complexity": cog_comp,
        },
        face_tracked_ratio=tracked_ratio,
    )
    return clip_feats, updated_whisper


def load_or_extract_rlt_features(
    rlt_dir: Path = DEFAULT_RLT_DIR,
    *,
    enable_video: bool = True,
    use_cache: bool = True,
) -> list[RltClipFeatures]:
    """Extract features for all discovered RLT clips, caching numeric telemetry in `data/rlt/`."""
    clips = discover_rlt_clips(rlt_dir)
    cache_path = rlt_dir / "features_cache.json"
    cached: dict[str, dict[str, object]] = {}
    if use_cache and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}

    face_model = find_existing_face_landmarker() if enable_video else None
    shared_face_ext: FaceMetricExtractor | None = None
    shared_voice_ext: VoiceMetricExtractor | None = None
    shared_smile_ext: VoiceMetricExtractor | None = None
    shared_whisper: object | None = None
    results: list[RltClipFeatures] = []
    dirty = False

    try:
        for meta in clips:
            v_flag = int(enable_video and face_model is not None)
            key = f"{meta.clip_id}:v4={v_flag}"
            if key in cached:
                entry = cached[key]
                feats_raw = entry.get("features", {})
                if isinstance(feats_raw, dict):
                    results.append(
                        RltClipFeatures(
                            meta=meta,
                            features={
                                str(k): (float(v) if v is not None else None)
                                for k, v in feats_raw.items()
                            },
                            face_tracked_ratio=float(entry.get("face_tracked_ratio", 0.0)),  # type: ignore[arg-type]
                        )
                    )
                    continue

            # Reuse already-extracted v3 MediaPipe blendshape video features when present!
            v3_key = f"{meta.clip_id}:v3={v_flag}"
            cached_vid: tuple[float | None, float | None, float | None, float | None, float] | None = None
            if v3_key in cached:
                v3_entry = cached[v3_key]
                v3_f = v3_entry.get("features", {})
                if isinstance(v3_f, dict):
                    def _opt_f(d: dict[str, object], k: str) -> float | None:
                        val = d.get(k)
                        return float(val) if isinstance(val, (int, float)) else None

                    cached_vid = (
                        _opt_f(v3_f, "blink_rebound"),
                        _opt_f(v3_f, "head_rigidity"),
                        _opt_f(v3_f, "facial_tension"),
                        _opt_f(v3_f, "gaze_aversion_proxy"),
                        float(v3_entry.get("face_tracked_ratio", 0.0)),  # type: ignore[arg-type]
                    )

            if cached_vid is None and enable_video and face_model is not None and shared_face_ext is None:
                shared_face_ext = FaceMetricExtractor(
                    model_path=face_model, auto_discover_model=False, running_mode="IMAGE"
                )
            if shared_voice_ext is None:
                shared_voice_ext = VoiceMetricExtractor(
                    sample_rate=16000, auto_discover_vad=True, use_opensmile=False
                )
            if shared_smile_ext is None:
                shared_smile_ext = VoiceMetricExtractor(
                    sample_rate=16000, auto_discover_vad=False, use_opensmile=True
                )

            cf, shared_whisper = extract_rlt_clip_features(
                meta,
                face_model_path=face_model,
                face_extractor=shared_face_ext,
                voice_extractor=shared_voice_ext,
                smile_extractor=shared_smile_ext,
                whisper_model=shared_whisper,
                cached_video=cached_vid,
                enable_video=enable_video,
                enable_whisper=True,
            )
            results.append(cf)
            cached[key] = {
                "features": cf.features,
                "face_tracked_ratio": cf.face_tracked_ratio,
            }
            dirty = True
    finally:
        if shared_face_ext is not None:
            shared_face_ext.close()

    if use_cache and dirty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
    return results


def _stratified_folds(clips: Sequence[RltClipFeatures], n_folds: int = 5) -> list[list[int]]:
    dec_idx = [i for i, c in enumerate(clips) if c.meta.is_deceptive]
    tru_idx = [i for i, c in enumerate(clips) if not c.meta.is_deceptive]
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for pos, idx in enumerate(dec_idx):
        folds[pos % n_folds].append(idx)
    for pos, idx in enumerate(tru_idx):
        folds[pos % n_folds].append(idx)
    return folds


def _compute_metrics(
    y_true: Sequence[bool],
    posteriors: Sequence[float],
    alerts: Sequence[bool],
    cue_z_pos: dict[str, list[float]],
    cue_z_neg: dict[str, list[float]],
    cue_names: Sequence[str],
) -> RltMetrics:
    auc = compute_roc_auc(y_true, posteriors)
    tp = sum(1 for y, a in zip(y_true, alerts, strict=True) if y and a)
    fn = sum(1 for y, a in zip(y_true, alerts, strict=True) if y and not a)
    fp = sum(1 for y, a in zip(y_true, alerts, strict=True) if not y and a)
    tn = sum(1 for y, a in zip(y_true, alerts, strict=True) if not y and not a)

    n = len(y_true)
    sens = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / float(tn + fp) if (tn + fp) > 0 else 0.0
    acc = (tp + tn) / float(n) if n > 0 else 0.0
    ppv = tp / float(tp + fp) if (tp + fp) > 0 else None
    brier = (
        float(np.mean([(p - (1.0 if y else 0.0)) ** 2 for y, p in zip(y_true, posteriors, strict=True)]))
        if n > 0
        else 0.25
    )

    emp_d: dict[str, float] = {}
    for name in cue_names:
        pv = np.asarray(cue_z_pos[name], dtype=float)
        nv = np.asarray(cue_z_neg[name], dtype=float)
        if pv.size >= 2 and nv.size >= 2:
            pooled = math.sqrt(0.5 * (float(np.var(pv, ddof=1)) + float(np.var(nv, ddof=1))))
            emp_d[name] = float((np.mean(pv) - np.mean(nv)) / max(pooled, 1e-6))
        else:
            emp_d[name] = 0.0

    # 3-way abstention metrics: P(D|E) in (0.40, 0.60) = Uncertain / Insufficient Signal
    d_tp = sum(1 for y, p in zip(y_true, posteriors, strict=True) if y and p >= 0.60)
    d_fn = sum(1 for y, p in zip(y_true, posteriors, strict=True) if y and p <= 0.40)
    d_fp = sum(1 for y, p in zip(y_true, posteriors, strict=True) if not y and p >= 0.60)
    d_tn = sum(1 for y, p in zip(y_true, posteriors, strict=True) if not y and p <= 0.40)
    decided = d_tp + d_fn + d_fp + d_tn
    abstained = n - decided
    decided_acc = (d_tp + d_tn) / float(decided) if decided > 0 else 0.0

    return RltMetrics(
        n_clips=n,
        n_deceptive=tp + fn,
        n_truthful=tn + fp,
        roc_auc=auc,
        accuracy=acc,
        balanced_accuracy=0.5 * (sens + spec),
        sensitivity=sens,
        specificity=spec,
        ppv=ppv,
        brier_score=brier,
        empirical_cue_d=emp_d,
        decided_count=decided,
        abstained_count=abstained,
        decided_accuracy=decided_acc,
        decided_tp=d_tp,
        decided_fn=d_fn,
        decided_fp=d_fp,
        decided_tn=d_tn,
    )


def evaluate_rlt_corpus(
    clips: Sequence[RltClipFeatures],
    *,
    cue_specs: Sequence[CueSpec] = DEFAULT_DECEPTION_CUES,
    n_folds: int = 5,
    prior: float = 0.50,
    target_lr: float = 1.0,
    empirical_fit: bool = False,
) -> RltMetrics:
    """Strictly leak-free 5-fold stratified CV evaluation on Real-Life Trial clips."""
    folds = _stratified_folds(clips, n_folds=n_folds)
    active_base = [s for s in cue_specs if s.enabled and s.attenuated_delta > 0.0]
    cue_names = [s.name for s in active_base]

    y_true: list[bool] = []
    posteriors: list[float] = []
    alerts: list[bool] = []
    cue_z_pos: dict[str, list[float]] = {n: [] for n in cue_names}
    cue_z_neg: dict[str, list[float]] = {n: [] for n in cue_names}

    for val_indices in folds:
        val_set = set(val_indices)
        train_clips = [c for i, c in enumerate(clips) if i not in val_set]
        val_clips = [clips[i] for i in val_indices]

        train_truth = [c for c in train_clips if not c.meta.is_deceptive]
        train_dec = [c for c in train_clips if c.meta.is_deceptive]
        if not train_truth:
            continue

        # Fit RobustBaseline strictly on training fold
        raw_truth = {s.name: [c.features.get(s.name) for c in train_truth] for s in active_base}
        valid_specs = [s for s in active_base if any(v is not None for v in raw_truth[s.name])]
        if not valid_specs:
            continue

        def _make_hybrid_baseline(
            tr_all: Sequence[RltClipFeatures], specs_list: Sequence[CueSpec]
        ) -> RobustBaseline:
            """Truthful medians + pooled MAD/Ledoit-Wolf correlation (2x sample size for scale/R)."""
            tr_t_sub = [c for c in tr_all if not c.meta.is_deceptive]
            rb_t = RobustBaseline.fit(
                {s.name: [c.features.get(s.name) for c in tr_t_sub] for s in specs_list},
                specs_list,
                min_samples_for_lw=12,
            )
            rb_p = RobustBaseline.fit(
                {s.name: [c.features.get(s.name) for c in tr_all] for s in specs_list},
                specs_list,
                min_samples_for_lw=12,
            )
            return RobustBaseline(
                cue_names=rb_t.cue_names,
                medians=rb_t.medians,
                scaled_mads=rb_p.scaled_mads,
                directions=rb_t.directions,
                corr_matrix=rb_p.corr_matrix,
                sample_count=rb_p.sample_count,
                shrinkage_alpha=rb_p.shrinkage_alpha,
                used_identity_fallback=rb_p.used_identity_fallback,
            )

        rb_full_diag = RobustBaseline.fit(
            {s.name: [c.features.get(s.name) for c in train_clips] for s in valid_specs},
            valid_specs,
            min_samples_for_lw=12,
        )
        z_clip_val: float | None = 3.0 if empirical_fit else None
        platt_a, platt_b = 1.0, 0.0

        if empirical_fit and train_dec:
            # Select cues with |emp_d| >= 0.15 strictly on training fold
            tuned_specs: list[CueSpec] = []
            for s in valid_specs:
                z_t = [
                    z
                    for c in train_truth
                    if (z := rb_full_diag.orient_and_standardize(c.features, z_clip=3.0).get(s.name))
                    is not None
                ]
                z_d = [
                    z
                    for c in train_dec
                    if (z := rb_full_diag.orient_and_standardize(c.features, z_clip=3.0).get(s.name))
                    is not None
                ]
                if len(z_t) >= 3 and len(z_d) >= 3:
                    pooled = math.sqrt(
                        0.5 * (float(np.var(z_d, ddof=1)) + float(np.var(z_t, ddof=1)))
                    )
                    emp_d = float((np.mean(z_d) - np.mean(z_t)) / max(pooled, 1e-6))
                    if abs(emp_d) >= 0.15:
                        tuned_specs.append(
                            CueSpec(
                                name=s.name,
                                raw_d=abs(emp_d) * 0.85,
                                reliability_rho=1.0,
                                context_kappa=1.0,
                                direction=s.direction if emp_d >= 0 else -s.direction,
                                mad_floor=s.mad_floor,
                                enabled=True,
                            )
                        )
            use_specs = tuned_specs if tuned_specs else valid_specs
            rb = _make_hybrid_baseline(train_clips, use_specs)
            calc = ChainedBayesianCalculator(
                use_specs,
                rb.corr_matrix,
                default_prior=prior,
                default_target_lr=target_lr,
                ridge_lambda=1.0,
            )

            # Nested inner 4-fold out-of-fold Platt scaling (eliminates in-sample optimism)
            inner_k = min(4, len(train_dec), len(train_truth))
            oof_logits: list[float] = []
            oof_labels: list[bool] = []
            if inner_k >= 2:
                for infold in range(inner_k):
                    in_val = [c for idx, c in enumerate(train_clips) if idx % inner_k == infold]
                    in_tr = [c for idx, c in enumerate(train_clips) if idx % inner_k != infold]
                    if not any(c.meta.is_deceptive for c in in_tr) or not any(
                        not c.meta.is_deceptive for c in in_tr
                    ):
                        continue
                    in_rb = _make_hybrid_baseline(in_tr, use_specs)
                    in_calc = ChainedBayesianCalculator(
                        use_specs,
                        in_rb.corr_matrix,
                        default_prior=prior,
                        default_target_lr=target_lr,
                        ridge_lambda=1.0,
                    )
                    for vc in in_val:
                        vz = in_rb.orient_and_standardize(vc.features, z_clip=z_clip_val)
                        vres = in_calc.score_chain(
                            [TurnObservation(vc.meta.clip_id, vz)],
                            prior=prior,
                            target_lr=target_lr,
                        )
                        oof_logits.append(vres.total_logit)
                        oof_labels.append(vc.meta.is_deceptive)
            if oof_logits:
                platt_a, platt_b = fit_platt_calibration(oof_logits, oof_labels)
        else:
            rb = RobustBaseline.fit(raw_truth, valid_specs, min_samples_for_lw=12)
            calc = ChainedBayesianCalculator(
                valid_specs, rb.corr_matrix, default_prior=prior, default_target_lr=target_lr
            )

        for clip in val_clips:
            z_map = rb.orient_and_standardize(clip.features, z_clip=z_clip_val)
            z_diag = rb_full_diag.orient_and_standardize(clip.features, z_clip=z_clip_val)
            res = calc.score_chain(
                [TurnObservation(clip.meta.clip_id, z_map)],
                prior=prior,
                target_lr=target_lr,
            )
            cal_prob = sigmoid(platt_a * res.total_logit + platt_b)
            y_true.append(clip.meta.is_deceptive)
            posteriors.append(cal_prob)
            alerts.append(cal_prob >= res.decision_matrix.threshold_prob)
            for n in cue_names:
                zv = z_diag.get(n)
                if zv is not None and math.isfinite(zv):
                    (cue_z_pos[n] if clip.meta.is_deceptive else cue_z_neg[n]).append(zv)

    return _compute_metrics(y_true, posteriors, alerts, cue_z_pos, cue_z_neg, cue_names)


def run_rlt_benchmark(
    rlt_dir: Path = DEFAULT_RLT_DIR, *, enable_video: bool = True
) -> RltBenchmarkReport:
    """Download (if missing), extract enriched features, and run 5-fold CV untuned vs. tuned."""
    ensure_rlt_dataset(rlt_dir)
    clips = load_or_extract_rlt_features(rlt_dir, enable_video=enable_video, use_cache=True)
    untuned = evaluate_rlt_corpus(clips, cue_specs=DEFAULT_DECEPTION_CUES, empirical_fit=False)
    cv_tuned = evaluate_rlt_corpus(clips, cue_specs=EXTENDED_RLT_CUES, empirical_fit=True)
    return RltBenchmarkReport(
        untuned_metrics=untuned,
        cv_tuned_metrics=cv_tuned,
        face_tracked_clips=sum(1 for c in clips if c.face_tracked_ratio > 0.1),
        audio_extracted_clips=sum(1 for c in clips if c.features.get("pitch_f0_st") is not None),
    )
