"""Shared immutable dataclasses and enums for msm_engine <-> msm_ui communication."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from msm_engine.scoring.bayesian_model import EvaluationResult


class SessionMode(StrEnum):
    LIVE = "live"
    IMPORT = "import"


class EngineState(StrEnum):
    IDLE = "idle"
    CALIBRATING = "calibrating"
    MONITORING = "monitoring"
    PAUSED = "paused"
    AUDITING = "auditing"


@dataclass(frozen=True)
class RoiRect:
    """Screen capture region-of-interest in physical screen pixels."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("ROI width and height must be positive.")


@dataclass(frozen=True)
class FramePacket:
    """In-memory RGB video frame (never written to disk unless --save-debug)."""

    timestamp_ms: int
    rgb_frame: np.ndarray  # H x W x 3 uint8
    source_name: str
    width: int
    height: int


@dataclass(frozen=True)
class AudioChunk:
    """In-memory mono float32 audio chunk."""

    timestamp_ms: int
    samples: np.ndarray  # 1-D float32
    sample_rate: int
    source_name: str


@dataclass(frozen=True)
class FaceSample:
    """Extracted per-frame facial, head-pose, blink, iris, and blendshape telemetry."""

    timestamp_ms: int
    confidence: float
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    ear: float | None = None
    blink_rate_bpm: float | None = None
    blink_rebound: float | None = None
    head_motion_rms: float | None = None
    gaze_x_norm: float | None = None
    facial_tension: float | None = None
    gaze_aversion_proxy: float | None = None
    head_rot_vel_dps: float | None = None
    lip_press_peak: float | None = None
    duchenne_ratio: float | None = None
    iris_left_xy: tuple[float, float] | None = None
    iris_right_xy: tuple[float, float] | None = None
    face_bbox_norm: tuple[float, float, float, float] | None = None
    quality_ok: bool = False


@dataclass(frozen=True)
class VoiceSample:
    """Extracted per-window acoustic, VAD, F0, eGeMAPS vocal quality, and keyclick telemetry."""

    timestamp_ms: int
    speech_prob: float
    is_voiced: bool
    voiced_frame_count: int = 0
    pitch_f0_st: float | None = None
    vocal_tension: float | None = None
    jitter_local: float | None = None
    shimmer_db: float | None = None
    hnr_db: float | None = None
    pre_onset_clicks: float | None = None
    rms_energy: float = 0.0
    quality_ok: bool = False


@dataclass(frozen=True)
class ScriptSample:
    """Extracted script-reading / AI-assist telemetry."""

    timestamp_ms: int
    return_sweep_periodicity: float | None = None
    rt_uniformity_low_cv: float | None = None
    boundary_pause_ratio: float | None = None
    read_prosody_slope: float | None = None
    pre_onset_keyclicks: float | None = None


@dataclass(frozen=True)
class TurnProbeRecord:
    """Single question-to-answer turn probe record for DB storage and offline audit."""

    turn_index: int
    question_end_ms: int
    answer_start_ms: int | None = None
    answer_end_ms: int | None = None
    response_latency_s: float | None = None
    msg_duration_s: float | None = None
    pre_onset_clicks: float | None = None
    boundary_pause_ratio: float | None = None
    turn_llr: float | None = None
    chain_posterior_d: float | None = None
    tail_p_value: float | None = None
    bh_fdr_pass: bool | None = None


@dataclass(frozen=True)
class TelemetrySnapshot:
    """Immutable cross-thread telemetry packet emitted to UI and DB writer."""

    session_id: str
    timestamp_ms: int
    state: EngineState
    confidence: float
    tracking_ok: bool
    calibration_progress: float  # [0.0, 1.0]
    blink_rate_bpm: float | None = None
    blink_delta: float | None = None
    head_motion_rms: float | None = None
    gaze_x_norm: float | None = None
    f0_semitones: float | None = None
    vocal_tension: float | None = None
    sweep_periodicity: float | None = None
    posterior_d: float = 0.25
    posterior_r: float = 0.30
    integrity_union: float = 0.475
    oriented_z: dict[str, float | None] = field(default_factory=dict)
    evaluation: EvaluationResult | None = None
    recommendation_label: str = "Baseline Nominal"
    top_drivers_text: str = ""
    baseline_drift_detected: bool = False
    baseline_drift_z: float = 0.0
    complex_question_active: bool = False
    face_overlay: tuple[
        tuple[float, float] | None,
        tuple[float, float] | None,
        tuple[float, float, float, float] | None,
    ] | None = None


@dataclass(frozen=True)
class EngineEvent:
    """Discrete auditable event emitted by the engine."""

    session_id: str
    timestamp_ms: int
    event_type: str  # CALIBRATED | PROBE_MARKED | PROBE_ALERT | SCRIPT_PATTERN | REGIME_SHIFT
    severity: str  # info | probe | script | shift
    score_value: float | None = None
    summary: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
