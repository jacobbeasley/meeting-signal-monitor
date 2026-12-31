"""Offline recording analyzer: PyAV/soundfile demux, diarization, BH-FDR & PELT.

Reads user-selected audio/video files strictly read-only and outputs numeric
telemetry, BH-FDR screened turn probes, and PELT structural regime shifts.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from msm_engine.capture.audio_source import _to_mono_16k
from msm_engine.capture.diarizer import (
    SpeakerSegment,
    diarize_optional_pyannote,
    segment_turns_vad,
    transcribe_optional_whisper,
    transcribe_words_whisper,
)
from msm_engine.capture.models import find_existing_face_landmarker
from msm_engine.capture.video_source import downscale_rgb
from msm_engine.core.config import LocalLlmConfig
from msm_engine.core.types import FramePacket, TurnProbeRecord
from msm_engine.extractors.face_metrics import FaceMetricExtractor
from msm_engine.extractors.voice_metrics import VoiceMetricExtractor
from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    EXTENDED_SIGNAL_CUES,
    ChainedBayesianCalculator,
    RobustBaseline,
    TurnObservation,
    benjamini_hochberg_fdr,
    make_equicorrelated_matrix,
)
from msm_engine.scoring.changepoint import detect_regime_shifts
from msm_engine.scoring.linguistic_metrics import (
    ConsistencyFlag,
    check_cross_turn_consistency,
    compute_linguistic_metrics,
)
from msm_engine.scoring.local_llm import (
    llm_classify_statement,
    llm_detect_semantic_contradictions,
)
from msm_engine.scoring.statement_analyzer import (
    StatementGrade,
    StatementSpan,
    compute_word_disfluency_metrics,
    grade_statements,
    split_and_classify_statements,
)


@dataclass(frozen=True)
class OfflineAuditReport:
    """Complete offline audit result for Import Tab rendering and CLI export."""

    source_path: str
    duration_ms: int
    sample_rate: int
    diarization_backend: str
    whisper_available: bool
    baseline_window_ms: tuple[int, int]
    segments: tuple[SpeakerSegment, ...]
    turn_probes: tuple[TurnProbeRecord, ...]
    fdr_q: float
    fdr_flagged_count: int
    regime_shift_ms: tuple[int, ...]
    timeline_ts_ms: tuple[int, ...] = field(default_factory=tuple)
    timeline_posterior_d: tuple[float, ...] = field(default_factory=tuple)
    timeline_posterior_r: tuple[float, ...] = field(default_factory=tuple)
    waveform_preview: tuple[float, ...] = field(default_factory=tuple)
    statements: tuple[StatementGrade, ...] = field(default_factory=tuple)
    consistency_flags: tuple[ConsistencyFlag, ...] = field(default_factory=tuple)
    statement_spans: tuple[StatementSpan, ...] = field(default_factory=tuple)
    statement_raw_features: tuple[dict[str, float | None], ...] = field(default_factory=tuple)
    prior_deception: float = 0.25
    target_lr: float = 1.5


def load_audio_file(path: str | Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Decode audio from WAV/FLAC/OGG (soundfile) or MP4/MKV/MOV/WEBM/M4A (PyAV)."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Recording not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in {".wav", ".flac", ".ogg"}:
        data, sr = sf.read(str(file_path), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 2:
            # Resample each channel if needed, preserving stereo for 2-track split
            if sr != target_sr:
                ch0 = _to_mono_16k(arr[:, 0], sr, target_sr)
                ch1 = _to_mono_16k(arr[:, 1], sr, target_sr)
                n = min(ch0.size, ch1.size)
                return np.stack([ch0[:n], ch1[:n]], axis=1), target_sr
            return arr, target_sr
        return _to_mono_16k(arr, sr, target_sr), target_sr

    # Video/compressed audio container via PyAV
    import av

    chunks: list[np.ndarray] = []
    src_sr = target_sr
    with av.open(str(file_path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in {file_path}")
        stream = audio_streams[0]
        src_sr = int(getattr(stream, "rate", None) or target_sr)
        for frame in container.decode(audio=0):
            nd = frame.to_ndarray()
            if nd.ndim == 2:
                # PyAV planar format is (channels, samples)
                nd = np.mean(nd.astype(np.float32), axis=0)
            else:
                nd = nd.astype(np.float32)
            # Normalize integer PCM if needed
            max_abs = float(np.max(np.abs(nd))) if nd.size else 0.0
            if max_abs > 1.5:
                nd = nd / 32768.0
            chunks.append(nd)

    if not chunks:
        return np.zeros(0, dtype=np.float32), target_sr
    full = np.concatenate(chunks)
    return _to_mono_16k(full, src_sr, target_sr), target_sr


@lru_cache(maxsize=2)
def _cached_mono_audio(path_str: str, target_sr: int) -> tuple[np.ndarray, int]:
    audio, sr = load_audio_file(path_str, target_sr=target_sr)
    mono: np.ndarray = (
        np.asarray(np.mean(audio, axis=1), dtype=np.float32)
        if audio.ndim == 2
        else np.asarray(audio, dtype=np.float32)
    )
    return mono, sr


def extract_audio_clip(
    path: str | Path,
    start_ms: int,
    end_ms: int,
    *,
    target_sr: int = 16000,
) -> tuple[np.ndarray, int]:
    """Slice a mono float32 audio clip [start_ms, end_ms] for synced UI playback."""
    mono, sr = _cached_mono_audio(str(Path(path).resolve()), target_sr)
    if mono.size == 0:
        return np.zeros(0, dtype=np.float32), sr
    s_idx = max(0, int(round(start_ms * sr / 1000.0)))
    e_idx = min(mono.size, max(s_idx, int(round(end_ms * sr / 1000.0))))
    return mono[s_idx:e_idx].copy(), sr


def read_video_frame_at(path: str | Path, timestamp_ms: int) -> np.ndarray | None:
    """Seek and decode a single RGB video frame near `timestamp_ms` for the offline scrubber."""
    file_path = Path(path)
    if not file_path.is_file() or file_path.suffix.lower() in {".wav", ".flac", ".ogg", ".m4a"}:
        return None
    try:
        import av

        with av.open(str(file_path)) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                return None
            stream = v_streams[0]
            if stream.time_base is not None:
                target_pts = int((timestamp_ms / 1000.0) / float(stream.time_base))
                container.seek(max(0, target_pts), stream=stream, backward=True)
            for frame in container.decode(video=0):
                return frame.to_ndarray(format="rgb24")
    except Exception:
        return None
    return None


def read_video_clip_frames(
    path: str | Path,
    start_ms: int,
    end_ms: int,
    *,
    target_fps: float = 18.0,
    max_width: int = 480,
    max_frames: int = 240,
) -> list[tuple[int, np.ndarray]]:
    """Pre-buffer RGB frames for `[start_ms, end_ms]` for smooth offline clip playback."""
    file_path = Path(path)
    if not file_path.is_file() or file_path.suffix.lower() in {".wav", ".flac", ".ogg", ".m4a"}:
        return []
    min_step_ms = max(20.0, 1000.0 / max(target_fps, 1.0))
    frames: list[tuple[int, np.ndarray]] = []
    try:
        import av

        with av.open(str(file_path)) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                return []
            stream = v_streams[0]
            tb = float(stream.time_base) if stream.time_base is not None else 1.0 / 30.0
            if stream.time_base is not None and start_ms > 0:
                seek_pts = int(max(0.0, (start_ms - 500) / 1000.0) / tb)
                container.seek(max(0, seek_pts), stream=stream, backward=True)
            last_kept_ms = -1e9
            for idx, frame in enumerate(container.decode(video=0)):
                ts_ms = (
                    int(round(frame.pts * tb * 1000.0))
                    if frame.pts is not None
                    else int(idx * 33)
                )
                if ts_ms < start_ms - 100:
                    continue
                if ts_ms > end_ms + 100:
                    break
                if (ts_ms - last_kept_ms) < min_step_ms:
                    continue
                last_kept_ms = float(ts_ms)
                rgb = downscale_rgb(frame.to_ndarray(format="rgb24"), max_width=max_width)
                frames.append((ts_ms, rgb))
                if len(frames) >= max_frames:
                    break
    except Exception:
        return frames
    return frames


def rescore_report_with_baseline_window(
    report: OfflineAuditReport,
    baseline_start_ms: int,
    baseline_end_ms: int,
    *,
    moderate_threshold_prob: float = 0.60,
    strong_threshold_prob: float = 0.75,
) -> OfflineAuditReport:
    """Re-fit RobustBaseline on user-selected `[baseline_start_ms, baseline_end_ms]` & re-grade statements."""
    if not report.statement_spans or len(report.statement_spans) != len(
        report.statement_raw_features
    ):
        return report

    b0 = max(0, min(baseline_start_ms, baseline_end_ms))
    b1 = max(b0 + 100, max(baseline_start_ms, baseline_end_ms))
    in_window = [
        feat
        for sp, feat in zip(report.statement_spans, report.statement_raw_features, strict=True)
        if sp.end_ms >= b0 and sp.start_ms <= b1
    ]
    if not in_window:
        in_window = list(report.statement_raw_features[: max(1, len(report.statement_raw_features) // 4)])

    active_cues = list(EXTENDED_SIGNAL_CUES)
    sb_dict = {s.name: [f.get(s.name) for f in in_window] for s in active_cues}
    sb_valid = [s for s in active_cues if any(v is not None for v in sb_dict[s.name])]
    if sb_valid:
        fitted_bl = RobustBaseline.fit(sb_dict, sb_valid, min_samples_for_lw=12)
        stmt_baseline: RobustBaseline | None = fitted_bl
        stmt_calc = ChainedBayesianCalculator(
            sb_valid,
            fitted_bl.corr_matrix,
            default_prior=report.prior_deception,
            default_target_lr=report.target_lr,
            ridge_lambda=0.35,
        )
    else:
        stmt_baseline = None
        stmt_calc = ChainedBayesianCalculator(
            DEFAULT_DECEPTION_CUES,
            make_equicorrelated_matrix([c.name for c in DEFAULT_DECEPTION_CUES], 0.30),
            default_prior=report.prior_deception,
            default_target_lr=report.target_lr,
        )

    regraded = grade_statements(
        report.statement_spans,
        report.statement_raw_features,
        baseline=stmt_baseline,
        calculator=stmt_calc,
        prior=report.prior_deception,
        target_lr=report.target_lr,
        fdr_q=report.fdr_q,
        moderate_threshold_prob=moderate_threshold_prob,
        strong_threshold_prob=strong_threshold_prob,
    )
    return OfflineAuditReport(
        source_path=report.source_path,
        duration_ms=report.duration_ms,
        sample_rate=report.sample_rate,
        diarization_backend=report.diarization_backend,
        whisper_available=report.whisper_available,
        baseline_window_ms=(b0, b1),
        segments=report.segments,
        turn_probes=report.turn_probes,
        fdr_q=report.fdr_q,
        fdr_flagged_count=report.fdr_flagged_count,
        regime_shift_ms=report.regime_shift_ms,
        timeline_ts_ms=report.timeline_ts_ms,
        timeline_posterior_d=report.timeline_posterior_d,
        timeline_posterior_r=report.timeline_posterior_r,
        waveform_preview=report.waveform_preview,
        statements=tuple(regraded),
        consistency_flags=report.consistency_flags,
        statement_spans=report.statement_spans,
        statement_raw_features=report.statement_raw_features,
        prior_deception=report.prior_deception,
        target_lr=report.target_lr,
    )


class OfflineFileAnalyzer:
    """End-to-end offline recording analyzer with BH-FDR & PELT regime-shift screening."""

    def __init__(
        self,
        *,
        prior_deception: float = 0.25,
        target_lr: float = 1.5,
        fdr_q: float = 0.05,
        baseline_fraction: float = 0.25,
        moderate_threshold_prob: float = 0.60,
        strong_threshold_prob: float = 0.75,
        local_llm: LocalLlmConfig | None = None,
    ) -> None:
        self.prior_deception = prior_deception
        self.target_lr = target_lr
        self.fdr_q = fdr_q
        self.baseline_fraction = baseline_fraction
        self.moderate_threshold_prob = moderate_threshold_prob
        self.strong_threshold_prob = strong_threshold_prob
        self.local_llm = local_llm or LocalLlmConfig(enabled=False)
        self._voice = VoiceMetricExtractor(sample_rate=16000, use_opensmile=True)

    def _extract_turn_video_cues(
        self, path: Path, turn_pairs: Sequence[tuple[SpeakerSegment, SpeakerSegment]]
    ) -> list[tuple[float | None, float | None, float | None]]:
        """Sample video frames across turns -> `(blink_suppression, head_motion, facial_tension)`."""
        empty: list[tuple[float | None, float | None, float | None]] = [
            (None, None, None) for _ in turn_pairs
        ]
        if not turn_pairs or path.suffix.lower() in {".wav", ".flac", ".ogg", ".m4a"}:
            return empty
        model_path = find_existing_face_landmarker()
        if model_path is None:
            return empty
        try:
            import av

            face_ext = FaceMetricExtractor(
                model_path=model_path, auto_discover_model=False, running_mode="IMAGE"
            )
            turn_blinks: list[list[float]] = [[] for _ in turn_pairs]
            turn_motions: list[list[float]] = [[] for _ in turn_pairs]
            turn_tensions: list[list[float]] = [[] for _ in turn_pairs]
            last_ts_ms = -250
            try:
                with av.open(str(path)) as container:
                    v_streams = [s for s in container.streams if s.type == "video"]
                    if not v_streams:
                        return empty
                    stream = v_streams[0]
                    tb = float(stream.time_base) if stream.time_base is not None else 1.0 / 30.0
                    for idx, frame in enumerate(container.decode(video=0)):
                        ts_ms = (
                            int(round(frame.pts * tb * 1000.0))
                            if frame.pts is not None
                            else int(idx * 33)
                        )
                        if ts_ms - last_ts_ms < 250:
                            continue
                        last_ts_ms = ts_ms
                        matched_idx = -1
                        for t_i, (_, a_seg) in enumerate(turn_pairs):
                            if a_seg.start_ms <= ts_ms <= a_seg.end_ms:
                                matched_idx = t_i
                                break
                        if matched_idx < 0:
                            continue
                        rgb = downscale_rgb(frame.to_ndarray(format="rgb24"), max_width=480)
                        pkt = FramePacket(
                            timestamp_ms=ts_ms,
                            rgb_frame=rgb,
                            source_name=path.name,
                            width=int(rgb.shape[1]),
                            height=int(rgb.shape[0]),
                        )
                        fs = face_ext.process_frame(pkt)
                        if fs.quality_ok:
                            if fs.blink_rate_bpm is not None:
                                turn_blinks[matched_idx].append(fs.blink_rate_bpm)
                            if fs.head_motion_rms is not None:
                                turn_motions[matched_idx].append(fs.head_motion_rms)
                            if fs.facial_tension is not None:
                                turn_tensions[matched_idx].append(fs.facial_tension)
            finally:
                face_ext.close()

            return [
                (
                    -float(np.median(bl)) if bl else None,
                    float(np.median(mo)) if mo else None,
                    float(np.median(tn)) if tn else None,
                )
                for bl, mo, tn in zip(turn_blinks, turn_motions, turn_tensions, strict=True)
            ]
        except Exception:
            return empty

    def analyze_file(
        self,
        path: str | Path,
        *,
        known_segments: Sequence[SpeakerSegment] | None = None,
        hf_token: str | None = None,
        enable_whisper: bool = False,
        enable_video: bool = True,
        candidate_speaker: str = "CANDIDATE",
    ) -> OfflineAuditReport:
        audio, sr = load_audio_file(path, target_sr=16000)
        mono: np.ndarray = (
            np.asarray(np.mean(audio, axis=1), dtype=np.float32)
            if audio.ndim == 2
            else np.asarray(audio, dtype=np.float32)
        )
        duration_ms = int(round(1000.0 * mono.size / max(sr, 1)))

        # 3-tier speaker segmentation
        backend = "provided"
        if known_segments is not None:
            segments = list(known_segments)
        else:
            pyannote_segs = diarize_optional_pyannote(path, hf_token=hf_token)
            if pyannote_segs:
                segments = pyannote_segs
                backend = "pyannote"
            else:
                segments = segment_turns_vad(audio, sample_rate=sr)
                backend = "vad_fallback"

        # Optional Tier-2 Whisper alignment + word timestamps for disfluency cues
        whisper_lines = transcribe_optional_whisper(path) if enable_whisper else []
        whisper_words: list[tuple[int, int, str]] = []
        if enable_whisper and whisper_lines:
            try:
                whisper_words, _ = transcribe_words_whisper(path)
            except Exception:
                whisper_words = []
        if whisper_lines:
            enriched: list[SpeakerSegment] = []
            for seg in segments:
                texts = [
                    txt
                    for w_s, w_e, txt in whisper_lines
                    if w_e >= seg.start_ms and w_s <= seg.end_ms
                ]
                enriched.append(
                    SpeakerSegment(
                        speaker=seg.speaker,
                        start_ms=seg.start_ms,
                        end_ms=seg.end_ms,
                        transcript=" ".join(texts),
                    )
                )
            segments = enriched

        # Extract Q -> A turn pairs (interviewer segment followed by candidate segment)
        turn_pairs: list[tuple[SpeakerSegment, SpeakerSegment]] = []
        for i in range(len(segments) - 1):
            if segments[i].speaker != candidate_speaker and segments[i + 1].speaker == candidate_speaker:
                turn_pairs.append((segments[i], segments[i + 1]))

        # Extract per-turn raw audiovisual features
        active_cues = list(DEFAULT_DECEPTION_CUES)
        video_turn_cues = (
            self._extract_turn_video_cues(Path(path), turn_pairs)
            if enable_video
            else [(None, None, None) for _ in turn_pairs]
        )
        raw_per_turn: list[dict[str, float | None]] = []
        pre_clicks_list: list[float] = []

        for (q_seg, a_seg), (vid_blink, vid_motion, vid_tension) in zip(
            turn_pairs, video_turn_cues, strict=True
        ):
            rt_s = max(0.0, (a_seg.start_ms - q_seg.end_ms) / 1000.0)
            dur_s = max(0.0, (a_seg.end_ms - a_seg.start_ms) / 1000.0)

            s_idx = int(a_seg.start_ms * sr / 1000)
            e_idx = min(mono.size, int(a_seg.end_ms * sr / 1000))
            v_sample = self._voice.process_window(mono[s_idx:e_idx], timestamp_ms=a_seg.start_ms)

            gap_s = int(q_seg.end_ms * sr / 1000)
            gap_e = min(mono.size, max(gap_s, s_idx))
            gap_sample = self._voice.process_window(mono[gap_s:gap_e], timestamp_ms=q_seg.end_ms)
            pre_clicks = gap_sample.pre_onset_clicks or 0.0
            pre_clicks_list.append(pre_clicks)

            raw_per_turn.append(
                {
                    "rt_latency": rt_s,
                    "blink_rebound": vid_blink,
                    "head_rigidity": vid_motion,
                    "pitch_f0_st": v_sample.pitch_f0_st,
                    "vocal_tension": v_sample.vocal_tension,
                    "msg_duration_s": dur_s,
                    "facial_tension": vid_tension,
                    "hnr_db": v_sample.hnr_db,
                    "shimmer_db": v_sample.shimmer_db,
                }
            )

        # Slice neutral intro turns for baseline calibration
        n_turns = len(turn_pairs)
        n_base = max(1, int(round(n_turns * self.baseline_fraction))) if n_turns > 0 else 0
        base_end_ms = turn_pairs[n_base - 1][1].end_ms if n_base > 0 else 0

        baseline: RobustBaseline | None = None
        if n_base > 0:
            base_dict: dict[str, list[float | None]] = {
                s.name: [raw_per_turn[i].get(s.name) for i in range(n_base)] for s in active_cues
            }
            valid_cues = [s for s in active_cues if any(v is not None for v in base_dict[s.name])]
            if valid_cues:
                baseline = RobustBaseline.fit(base_dict, valid_cues, min_samples_for_lw=12)
                calc = ChainedBayesianCalculator(
                    valid_cues,
                    baseline.corr_matrix,
                    default_prior=self.prior_deception,
                    default_target_lr=self.target_lr,
                )
            else:
                calc = ChainedBayesianCalculator(
                    active_cues,
                    make_equicorrelated_matrix([s.name for s in active_cues], 0.30),
                    default_prior=self.prior_deception,
                    default_target_lr=self.target_lr,
                )
        else:
            calc = ChainedBayesianCalculator(
                active_cues,
                make_equicorrelated_matrix([s.name for s in active_cues], 0.30),
                default_prior=self.prior_deception,
                default_target_lr=self.target_lr,
            )

        # Score each turn and compute null p-values for BH-FDR
        p_values: list[float] = []
        raw_probes: list[TurnProbeRecord] = []
        timeline_ts: list[int] = []
        timeline_pd: list[float] = []
        timeline_pr: list[float] = []
        z_rows: list[list[float]] = []

        for idx, ((q_seg, a_seg), raw) in enumerate(zip(turn_pairs, raw_per_turn, strict=True)):
            z = baseline.orient_and_standardize(raw) if baseline is not None else {k: None for k in raw}
            obs = TurnObservation(turn_id=f"turn-{idx + 1}", oriented_z=z, timestamp_ms=a_seg.start_ms)
            res = calc.score_chain([obs], prior=self.prior_deception, target_lr=self.target_lr)
            p_val = ChainedBayesianCalculator.llr_to_null_p_value(res.total_llr, res.d_prime_multi)
            p_values.append(p_val)
            timeline_ts.append(a_seg.start_ms)
            timeline_pd.append(res.posterior_d)
            timeline_pr.append(0.30)
            z_rows.append([float(v) if v is not None else 0.0 for v in z.values()])

            raw_probes.append(
                TurnProbeRecord(
                    turn_index=idx + 1,
                    question_end_ms=q_seg.end_ms,
                    answer_start_ms=a_seg.start_ms,
                    answer_end_ms=a_seg.end_ms,
                    response_latency_s=raw["rt_latency"],
                    msg_duration_s=raw["msg_duration_s"],
                    pre_onset_clicks=pre_clicks_list[idx],
                    turn_llr=res.total_llr,
                    chain_posterior_d=res.posterior_d,
                    tail_p_value=p_val,
                    bh_fdr_pass=False,
                )
            )

        fdr_mask = benjamini_hochberg_fdr(p_values, q=self.fdr_q) if p_values else []
        final_probes = tuple(
            TurnProbeRecord(
                turn_index=p.turn_index,
                question_end_ms=p.question_end_ms,
                answer_start_ms=p.answer_start_ms,
                answer_end_ms=p.answer_end_ms,
                response_latency_s=p.response_latency_s,
                msg_duration_s=p.msg_duration_s,
                pre_onset_clicks=p.pre_onset_clicks,
                boundary_pause_ratio=p.boundary_pause_ratio,
                turn_llr=p.turn_llr,
                chain_posterior_d=p.chain_posterior_d,
                tail_p_value=p.tail_p_value,
                bh_fdr_pass=bool(passed),
            )
            for p, passed in zip(raw_probes, fdr_mask, strict=True)
        )

        # PELT structural regime-shift detection
        shift_indices = detect_regime_shifts(np.asarray(z_rows, dtype=float)) if z_rows else []
        shift_ms = tuple(timeline_ts[i] for i in shift_indices if i < len(timeline_ts))

        # Downsampled waveform envelope (~400 points) for fast UI timeline rendering
        n_bins = min(400, max(1, mono.size // 400))
        if mono.size >= n_bins and n_bins > 0:
            chunks_wf = np.array_split(np.abs(mono), n_bins)
            waveform_preview = tuple(float(np.max(c)) if c.size else 0.0 for c in chunks_wf)
        else:
            waveform_preview = ()

        # Statement-level Fact vs. Opinion segmentation & per-statement audiovisual grading
        statement_grades: list[StatementGrade] = []
        raw_stmt_segs: list[tuple[int, int, str]] = (
            whisper_lines
            if whisper_lines
            else [
                (
                    seg.start_ms,
                    seg.end_ms,
                    seg.transcript or f"Spoken segment ({seg.start_ms / 1000:.1f}s-{seg.end_ms / 1000:.1f}s).",
                )
                for seg in segments
            ]
        )
        spans = split_and_classify_statements(raw_stmt_segs, speaker=candidate_speaker)
        if spans and self.local_llm.enabled:
            refined_spans: list[StatementSpan] = []
            for sp in spans:
                llm_res = llm_classify_statement(sp.text, self.local_llm)
                if llm_res is not None:
                    new_type, new_reason = llm_res
                    refined_spans.append(
                        StatementSpan(
                            statement_id=sp.statement_id,
                            start_ms=sp.start_ms,
                            end_ms=sp.end_ms,
                            speaker=sp.speaker,
                            text=sp.text,
                            statement_type=new_type,
                            classification_reason=new_reason,
                        )
                    )
                else:
                    refined_spans.append(sp)
            spans = refined_spans

        stmt_raw_feats: list[dict[str, float | None]] = []
        if spans:
            stmt_pairs = [
                (
                    SpeakerSegment("PREV", max(0, sp.start_ms - 500), sp.start_ms),
                    SpeakerSegment(sp.speaker, sp.start_ms, sp.end_ms, sp.text),
                )
                for sp in spans
            ]
            stmt_vid = (
                self._extract_turn_video_cues(Path(path), stmt_pairs)
                if enable_video
                else [(None, None, None) for _ in spans]
            )
            for sp, (v_bl, v_mo, v_tn) in zip(spans, stmt_vid, strict=True):
                s_i = int(sp.start_ms * sr / 1000)
                e_i = min(mono.size, max(s_i + 160, int(sp.end_ms * sr / 1000)))
                vs = self._voice.process_window(mono[s_i:e_i], timestamp_ms=sp.start_ms)
                sp_words = [
                    w for w in whisper_words if w[1] >= sp.start_ms and w[0] <= sp.end_ms
                ]
                disf = compute_word_disfluency_metrics(sp_words)
                ling = compute_linguistic_metrics(sp.text)
                stmt_raw_feats.append(
                    {
                        "rt_latency": None,
                        "blink_rebound": v_bl,
                        "head_rigidity": v_mo,
                        "pitch_f0_st": vs.pitch_f0_st,
                        "vocal_tension": vs.vocal_tension,
                        "msg_duration_s": max(0.1, (sp.end_ms - sp.start_ms) / 1000.0),
                        "facial_tension": v_tn,
                        "hnr_db": vs.hnr_db,
                        "shimmer_db": vs.shimmer_db,
                        "speech_rate_wps": disf.speech_rate_wps,
                        "filler_density": disf.filler_density,
                        "first_person_ratio": ling.first_person_ratio,
                        "detail_specificity": ling.detail_specificity,
                        "lexical_diversity": ling.lexical_diversity,
                        "cognitive_complexity": ling.cognitive_complexity,
                    }
                )
            # Fit extended baseline on the opening statements for full multimodal + CBCA grading
            ext_cues = list(EXTENDED_SIGNAL_CUES)
            n_sb = max(1, int(round(len(stmt_raw_feats) * self.baseline_fraction)))
            sb_dict = {
                s.name: [stmt_raw_feats[i].get(s.name) for i in range(n_sb)] for s in ext_cues
            }
            sb_valid = [s for s in ext_cues if any(v is not None for v in sb_dict[s.name])]
            if sb_valid:
                fitted_stmt_bl = RobustBaseline.fit(sb_dict, sb_valid, min_samples_for_lw=12)
                stmt_baseline: RobustBaseline | None = fitted_stmt_bl
                stmt_calc = ChainedBayesianCalculator(
                    sb_valid,
                    fitted_stmt_bl.corr_matrix,
                    default_prior=self.prior_deception,
                    default_target_lr=self.target_lr,
                    ridge_lambda=0.35,
                )
                if base_end_ms == 0 and n_sb > 0:
                    base_end_ms = spans[n_sb - 1].end_ms
            else:
                stmt_baseline = baseline
                stmt_calc = calc
            statement_grades = grade_statements(
                spans,
                stmt_raw_feats,
                baseline=stmt_baseline,
                calculator=stmt_calc,
                prior=self.prior_deception,
                target_lr=self.target_lr,
                fdr_q=self.fdr_q,
                moderate_threshold_prob=self.moderate_threshold_prob,
                strong_threshold_prob=self.strong_threshold_prob,
            )

        rule_flags = check_cross_turn_consistency(statement_grades)
        llm_flags = (
            llm_detect_semantic_contradictions(statement_grades, self.local_llm)
            if self.local_llm.enabled
            else []
        )
        seen_pairs = {(f.stmt_a_id, f.stmt_b_id) for f in rule_flags}
        merged_flags = list(rule_flags) + [
            lf for lf in llm_flags if (lf.stmt_a_id, lf.stmt_b_id) not in seen_pairs
        ]
        consistency_flags = tuple(merged_flags)

        return OfflineAuditReport(
            source_path=str(path),
            duration_ms=duration_ms,
            sample_rate=sr,
            diarization_backend=backend,
            whisper_available=bool(whisper_lines),
            baseline_window_ms=(0, base_end_ms),
            segments=tuple(segments),
            turn_probes=final_probes,
            fdr_q=self.fdr_q,
            fdr_flagged_count=sum(1 for p in final_probes if p.bh_fdr_pass),
            regime_shift_ms=shift_ms,
            timeline_ts_ms=tuple(timeline_ts),
            timeline_posterior_d=tuple(timeline_pd),
            timeline_posterior_r=tuple(timeline_pr),
            waveform_preview=waveform_preview,
            statements=tuple(statement_grades),
            consistency_flags=consistency_flags,
            statement_spans=tuple(spans),
            statement_raw_features=tuple(stmt_raw_feats),
            prior_deception=self.prior_deception,
            target_lr=self.target_lr,
        )
