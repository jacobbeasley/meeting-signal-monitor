"""Headless EngineController facade for Meeting Signal Monitor.

Provides the sole public contract between `msm_engine` and any UI/CLI/API
consumer. Has zero Qt/UI dependencies and is safe to drive from live capture
threads, offline batch pipelines, or unit tests.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from pathlib import Path
from threading import RLock

from msm_engine.core.bus import EventBus
from msm_engine.core.config import MsmConfig, load_config
from msm_engine.core.types import (
    EngineEvent,
    EngineState,
    FaceSample,
    ScriptSample,
    SessionMode,
    TelemetrySnapshot,
    TurnProbeRecord,
    VoiceSample,
)
from msm_engine.scoring.bayesian_model import (
    DEFAULT_SCRIPT_CUES,
    EXTENDED_SIGNAL_CUES,
    MODE_PRESETS,
    BaselineDriftMonitor,
    ChainedBayesianCalculator,
    CueSpec,
    RobustBaseline,
    TurnObservation,
    format_top_drivers,
    make_equicorrelated_matrix,
)
from msm_engine.scoring.hysteresis import HysteresisGate
from msm_engine.scoring.statement_analyzer import StatementGrade
from msm_engine.storage.report_exporter import export_session_dossier_markdown
from msm_engine.storage.session_db import SessionDatabase, SessionDbWriter, SessionSummary

TOPIC_TELEMETRY = "telemetry"
TOPIC_EVENT = "event"
TOPIC_PREVIEW_FRAME = "preview_frame"
TOPIC_STATEMENT = "statement"


class EngineController:
    """Thread-safe headless orchestrator for calibration, scoring, probes, and storage."""

    def __init__(
        self,
        config: MsmConfig | None = None,
        db: SessionDatabase | None = None,
        deception_cues: tuple[CueSpec, ...] = EXTENDED_SIGNAL_CUES,
        script_cues: tuple[CueSpec, ...] = DEFAULT_SCRIPT_CUES,
    ) -> None:
        self.config = config or load_config()
        self.db = db or SessionDatabase(self.config.storage.db_path)
        self.db_writer = SessionDbWriter(
            self.db, flush_interval_s=self.config.storage.flush_interval_s
        )
        self.bus = EventBus()
        self._lock = RLock()

        self._deception_cues = deception_cues
        self._script_cues = script_cues

        self._state = EngineState.IDLE
        self._session_id: str | None = None
        self._preset_name = self.config.app.mode
        self._prior_d = self.config.bayesian.default_prior_deception
        self._prior_r = self.config.bayesian.default_prior_script
        self._target_lr = self.config.bayesian.target_lr_probe
        self._moderate_threshold = self.config.bayesian.moderate_signal_threshold
        self._strong_threshold = self.config.bayesian.strong_signal_threshold
        self._uncertainty_margin = self.config.bayesian.uncertainty_llr_margin

        self._deception_baseline: RobustBaseline | None = None
        self._script_baseline: RobustBaseline | None = None

        d_names = [s.name for s in self._deception_cues]
        s_names = [s.name for s in self._script_cues]
        self._calc_d = ChainedBayesianCalculator(
            self._deception_cues,
            make_equicorrelated_matrix(d_names, 0.30),
            default_prior=self._prior_d,
            default_target_lr=self._target_lr,
        )
        self._calc_r = ChainedBayesianCalculator(
            self._script_cues,
            make_equicorrelated_matrix(s_names, 0.20),
            default_prior=self._prior_r,
            default_target_lr=self._target_lr,
        )
        self._hysteresis = HysteresisGate(
            required_windows=self.config.bayesian.hysteresis_windows,
            cooldown_s=self.config.bayesian.refractory_cooldown_s,
        )
        self._drift_monitor = BaselineDriftMonitor()
        self._drift_emitted = False
        self._complex_question_active = False

        # Calibration buffers
        self._cal_start_ms: int = 0
        self._cal_duration_ms: int = 60_000
        self._cal_samples_d: dict[str, list[float | None]] = {}
        self._cal_samples_r: dict[str, list[float | None]] = {}

        # Chained probes
        self._turn_counter = 0
        self._active_chain: list[TurnObservation] = []
        self._pending_probe_ms: int | None = None
        self._last_snapshot: TelemetrySnapshot | None = None

    # ------------------------------------------------------------------
    # Public state & subscriptions
    # ------------------------------------------------------------------

    @property
    def state(self) -> EngineState:
        with self._lock:
            return self._state

    def set_ui_sensitivity(
        self, *, moderate_threshold: float, strong_threshold: float
    ) -> None:
        """Adjust 2-tier UI alert thresholds without altering raw posterior probabilities."""
        if not (0.0 < moderate_threshold < strong_threshold < 1.0):
            raise ValueError(
                "Thresholds must satisfy 0 < moderate_threshold < strong_threshold < 1."
            )
        with self._lock:
            self._moderate_threshold = moderate_threshold
            self._strong_threshold = strong_threshold

    def get_ui_sensitivity(self) -> tuple[float, float]:
        """Return current `(moderate_threshold, strong_threshold)` pair."""
        with self._lock:
            return self._moderate_threshold, self._strong_threshold

    def set_complex_question(self, active: bool) -> None:
        """Mark active turn as a complex/technical question to soften cognitive-load sensitivity."""
        with self._lock:
            self._complex_question_active = bool(active)

    @property
    def session_id(self) -> str | None:
        with self._lock:
            return self._session_id

    @property
    def deception_baseline(self) -> RobustBaseline | None:
        with self._lock:
            return self._deception_baseline

    @property
    def script_baseline(self) -> RobustBaseline | None:
        with self._lock:
            return self._script_baseline

    @property
    def last_snapshot(self) -> TelemetrySnapshot | None:
        with self._lock:
            return self._last_snapshot

    @property
    def deception_calculator(self) -> ChainedBayesianCalculator:
        with self._lock:
            return self._calc_d

    @property
    def script_calculator(self) -> ChainedBayesianCalculator:
        with self._lock:
            return self._calc_r

    def subscribe_telemetry(
        self, callback: Callable[[TelemetrySnapshot], None]
    ) -> Callable[[], None]:
        return self.bus.subscribe(TOPIC_TELEMETRY, callback)  # type: ignore[arg-type]

    def subscribe_events(self, callback: Callable[[EngineEvent], None]) -> Callable[[], None]:
        return self.bus.subscribe(TOPIC_EVENT, callback)  # type: ignore[arg-type]

    def subscribe_statements(
        self, callback: Callable[[StatementGrade], None]
    ) -> Callable[[], None]:
        return self.bus.subscribe(TOPIC_STATEMENT, callback)  # type: ignore[arg-type]

    def publish_statement(self, grade: StatementGrade) -> None:
        """Publish a newly graded live statement to UI/API subscribers."""
        self.bus.publish(TOPIC_STATEMENT, grade)

    # ------------------------------------------------------------------
    # Session & calibration lifecycle
    # ------------------------------------------------------------------

    def start_session(
        self,
        *,
        mode: SessionMode = SessionMode.LIVE,
        preset_name: str | None = None,
        source_video: str | None = None,
        source_audio: str | None = None,
        notes: str | None = None,
    ) -> str:
        with self._lock:
            if self._session_id is not None:
                self.stop_session()

            preset_key = preset_name or self.config.app.mode
            preset = MODE_PRESETS.get(preset_key)
            if preset is not None and preset_key != "script_read":
                self._prior_d = preset.prior
                if preset.target_lr is not None:
                    self._target_lr = preset.target_lr
            self._preset_name = preset_key

            sid = f"msm-{uuid.uuid4().hex[:12]}"
            self._session_id = sid
            self._turn_counter = 0
            self._active_chain.clear()
            self._pending_probe_ms = None
            self._hysteresis.reset()

            self.db.create_session(
                session_id=sid,
                mode=mode.value,
                preset_name=preset_key,
                prior_deception=self._prior_d,
                prior_script=self._prior_r,
                source_video=source_video,
                source_audio=source_audio,
                notes=notes,
            )
            self.db_writer.start()
            self._state = EngineState.MONITORING
            self._drift_monitor.reset()
            self._drift_emitted = False
            return sid

    def stop_session(self) -> None:
        with self._lock:
            sid = self._session_id
            if sid is None:
                return
            self.db_writer.stop()
            self.db.end_session(sid)
            self._session_id = None
            self._state = EngineState.IDLE

    def pause(self) -> None:
        with self._lock:
            if self._state in (EngineState.MONITORING, EngineState.CALIBRATING):
                self._state = EngineState.PAUSED

    def resume(self) -> None:
        with self._lock:
            if self._state == EngineState.PAUSED:
                self._state = EngineState.MONITORING
            self._drift_monitor.reset()
            self._drift_emitted = False

    def start_calibration(self, duration_s: float = 60.0, now_ms: int | None = None) -> None:
        with self._lock:
            if self._session_id is None:
                self.start_session()
            self._cal_start_ms = now_ms if now_ms is not None else int(time.time() * 1000)
            self._cal_duration_ms = max(int(duration_s * 1000.0), 1_000)
            self._cal_samples_d = {s.name: [] for s in self._deception_cues}
            self._cal_samples_r = {s.name: [] for s in self._script_cues}
            self._hysteresis.reset()
            self._state = EngineState.CALIBRATING

    def finish_calibration(self, now_ms: int | None = None) -> RobustBaseline | None:
        """Fit robust baselines from collected calibration samples and switch to MONITORING."""
        with self._lock:
            end_ms = now_ms if now_ms is not None else int(time.time() * 1000)
            min_lw = self.config.quality_gates.min_calibration_samples_lw

            # Only fit deception baseline on cues that have at least 1 finite sample
            valid_d_specs = [
                s
                for s in self._deception_cues
                if any(v is not None for v in self._cal_samples_d.get(s.name, ()))
            ]
            if valid_d_specs:
                rb_d = RobustBaseline.fit(
                    self._cal_samples_d, valid_d_specs, min_samples_for_lw=min_lw
                )
                self._deception_baseline = rb_d
                self._calc_d = ChainedBayesianCalculator(
                    valid_d_specs,
                    rb_d.corr_matrix,
                    default_prior=self._prior_d,
                    default_target_lr=self._target_lr,
                    ridge_lambda=0.35,
                )
                if self._session_id is not None:
                    self.db.save_baseline(
                        session_id=self._session_id,
                        branch="deception",
                        window_start_ms=self._cal_start_ms,
                        window_end_ms=end_ms,
                        baseline=rb_d,
                    )

            valid_r_specs = [
                s
                for s in self._script_cues
                if any(v is not None for v in self._cal_samples_r.get(s.name, ()))
            ]
            if valid_r_specs:
                rb_r = RobustBaseline.fit(
                    self._cal_samples_r, valid_r_specs, min_samples_for_lw=min_lw
                )
                self._script_baseline = rb_r
                self._calc_r = ChainedBayesianCalculator(
                    valid_r_specs,
                    rb_r.corr_matrix,
                    default_prior=self._prior_r,
                    default_target_lr=self._target_lr,
                )
                if self._session_id is not None:
                    self.db.save_baseline(
                        session_id=self._session_id,
                        branch="script",
                        window_start_ms=self._cal_start_ms,
                        window_end_ms=end_ms,
                        baseline=rb_r,
                    )

            self._state = EngineState.MONITORING
            self._drift_monitor.reset()
            self._drift_emitted = False
            if self._session_id is not None:
                ev = EngineEvent(
                    session_id=self._session_id,
                    timestamp_ms=end_ms,
                    event_type="CALIBRATED",
                    severity="info",
                    summary="Within-speaker robust baseline calibrated",
                    payload={
                        "deception_cues": list(self._deception_baseline.cue_names)
                        if self._deception_baseline
                        else [],
                        "used_identity_fallback": (
                            self._deception_baseline.used_identity_fallback
                            if self._deception_baseline
                            else True
                        ),
                    },
                )
                self.db_writer.enqueue_event(ev)
                self.bus.publish(TOPIC_EVENT, ev)
            return self._deception_baseline

    def save_baseline_profile(self, profile_name: str) -> Path:
        """Explicit opt-in persistence of the current speaker baseline profile."""
        with self._lock:
            if self._deception_baseline is None:
                raise RuntimeError("No calibrated baseline available to save.")
            safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in profile_name).strip("_")
            if not safe_name:
                safe_name = "speaker_profile"
            out = Path(self.config.storage.profiles_dir) / f"{safe_name}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(self._deception_baseline.to_json(), encoding="utf-8")
            return out

    def load_baseline_profile(self, profile_path: str | Path) -> RobustBaseline:
        """Load a previously saved speaker baseline profile JSON."""
        with self._lock:
            rb = RobustBaseline.from_json(Path(profile_path).read_text(encoding="utf-8"))
            self._deception_baseline = rb
            spec_map = {s.name: s for s in self._deception_cues}
            matched_specs = [spec_map[n] for n in rb.cue_names if n in spec_map]
            if matched_specs:
                self._calc_d = ChainedBayesianCalculator(
                    matched_specs,
                    rb.corr_matrix,
                    default_prior=self._prior_d,
                    default_target_lr=self._target_lr,
                    ridge_lambda=0.35,
                )
            return rb

    # ------------------------------------------------------------------
    # Probe marking & scoring ingestion
    # ------------------------------------------------------------------

    def mark_probe(self, timestamp_ms: int | None = None) -> EngineEvent | None:
        """Stamp end of interviewer question (`[Q]` hotkey) to start latency/chain tracking."""
        with self._lock:
            if self._session_id is None:
                return None
            ts = timestamp_ms if timestamp_ms is not None else int(time.time() * 1000)
            self._pending_probe_ms = ts
            self._turn_counter += 1
            ev = EngineEvent(
                session_id=self._session_id,
                timestamp_ms=ts,
                event_type="PROBE_MARKED",
                severity="info",
                summary=f"Probe Q{self._turn_counter} marked",
                payload={"turn_index": self._turn_counter},
            )
            self.db_writer.enqueue_event(ev)
            self.bus.publish(TOPIC_EVENT, ev)
            return ev

    def reset_probe_chain(self) -> None:
        with self._lock:
            self._active_chain.clear()
            self._pending_probe_ms = None

    def ingest_samples(
        self,
        *,
        timestamp_ms: int,
        face: FaceSample | None = None,
        voice: VoiceSample | None = None,
        script: ScriptSample | None = None,
        rt_latency_s: float | None = None,
        msg_duration_s: float | None = None,
        chain_turn: bool = False,
    ) -> TelemetrySnapshot | None:
        """Ingest one synchronized window of extractor outputs and publish telemetry."""
        with self._lock:
            if self._session_id is None or self._state in (EngineState.IDLE, EngineState.PAUSED):
                return None

            raw_d: dict[str, float | None] = {
                "rt_latency": rt_latency_s,
                "blink_rebound": face.blink_rebound if (face and face.quality_ok) else None,
                "head_rigidity": face.head_motion_rms if (face and face.quality_ok) else None,
                "pitch_f0_st": voice.pitch_f0_st if (voice and voice.quality_ok) else None,
                "vocal_tension": voice.vocal_tension if (voice and voice.quality_ok) else None,
                "msg_duration_s": msg_duration_s,
                "facial_tension": face.facial_tension if (face and face.quality_ok) else None,
                "hnr_db": voice.hnr_db if (voice and voice.quality_ok) else None,
                "shimmer_db": voice.shimmer_db if (voice and voice.quality_ok) else None,
            }
            raw_r: dict[str, float | None] = {
                "return_sweep_periodicity": script.return_sweep_periodicity if script else None,
                "rt_uniformity_low_cv": script.rt_uniformity_low_cv if script else None,
                "boundary_pause_ratio": script.boundary_pause_ratio if script else None,
                "read_prosody_slope": script.read_prosody_slope if script else None,
                "pre_onset_keyclicks": (
                    script.pre_onset_keyclicks
                    if script and script.pre_onset_keyclicks is not None
                    else (voice.pre_onset_clicks if voice else None)
                ),
            }

            confidence = face.confidence if face is not None else 0.0
            tracking_ok = bool(face.quality_ok) if face is not None else False

            # Calibration accumulation
            if self._state == EngineState.CALIBRATING:
                for k, v in raw_d.items():
                    self._cal_samples_d.setdefault(k, []).append(v)
                for k, v in raw_r.items():
                    self._cal_samples_r.setdefault(k, []).append(v)
                elapsed = max(timestamp_ms - self._cal_start_ms, 0)
                progress = min(elapsed / float(self._cal_duration_ms), 1.0)
                if progress >= 1.0:
                    self.finish_calibration(now_ms=timestamp_ms)
                snap = TelemetrySnapshot(
                    session_id=self._session_id,
                    timestamp_ms=timestamp_ms,
                    state=self._state,
                    confidence=confidence,
                    tracking_ok=tracking_ok,
                    calibration_progress=progress,
                    blink_rate_bpm=face.blink_rate_bpm if face else None,
                    blink_delta=face.blink_rebound if face else None,
                    head_motion_rms=face.head_motion_rms if face else None,
                    gaze_x_norm=face.gaze_x_norm if face else None,
                    f0_semitones=voice.pitch_f0_st if voice else None,
                    vocal_tension=voice.vocal_tension if voice else None,
                    sweep_periodicity=script.return_sweep_periodicity if script else None,
                    posterior_d=self._prior_d,
                    posterior_r=self._prior_r,
                    integrity_union=self._prior_r + (1.0 - self._prior_r) * self._prior_d,
                    recommendation_label="Baseline Nominal",
                )
                self._last_snapshot = snap
                self.bus.publish(TOPIC_TELEMETRY, snap)
                return snap

            # Standardize via calibrated baseline with Z-score winsorization (z_clip=3.0)
            if self._deception_baseline is not None:
                z_d = self._deception_baseline.orient_and_standardize(raw_d, z_clip=3.0)
                if self._complex_question_active:
                    # Attenuate cognitive-load Z-scores gently during complex technical questions
                    z_d = {
                        k: (v * 0.65 if (v is not None and v > 0.0) else v)
                        for k, v in z_d.items()
                    }
            else:
                z_d = {k: None for k in raw_d}

            drift_detected, drift_z = self._drift_monitor.update(z_d)
            if drift_detected and not self._drift_emitted:
                self._drift_emitted = True
                ev_drift = EngineEvent(
                    session_id=self._session_id,
                    timestamp_ms=timestamp_ms,
                    event_type="BASELINE_DRIFT",
                    severity="shift",
                    score_value=drift_z,
                    summary=f"Speaker baseline drifted (mean |Z|={drift_z:.2f}) — quick recalibration suggested",
                    payload={"mean_abs_ema_z": drift_z},
                )
                self.db_writer.enqueue_event(ev_drift)
                self.bus.publish(TOPIC_EVENT, ev_drift)

            if self._script_baseline is not None:
                z_r = self._script_baseline.orient_and_standardize(raw_r, z_clip=3.0)
            else:
                z_r = {k: None for k in raw_r}

            obs_r = TurnObservation(
                turn_id=f"r-{timestamp_ms}", oriented_z=z_r, timestamp_ms=timestamp_ms
            )
            res_r = self._calc_r.score_chain(
                [obs_r], prior=self._prior_r, threshold_prob=0.50
            )

            obs_d = TurnObservation(
                turn_id=f"d-{timestamp_ms}", oriented_z=z_d, timestamp_ms=timestamp_ms
            )
            if chain_turn:
                self._active_chain.append(obs_d)
                observations = list(self._active_chain)
            else:
                observations = list(self._active_chain) + [obs_d]

            res_d = self._calc_d.score_chain(
                observations,
                prior=self._prior_d,
                target_lr=self._target_lr,
                posterior_script=res_r.posterior_d,
                script_coupling_lambda=self.config.bayesian.script_coupling_lambda,
                uncertainty_llr_margin=self._uncertainty_margin,
                moderate_threshold_prob=self._moderate_threshold,
                strong_threshold_prob=self._strong_threshold,
            )

            # Hysteresis & refractory alert check (uses less-sensitive moderate threshold)
            probe_elevated = res_d.posterior_d >= self._moderate_threshold
            script_elevated = res_r.posterior_d >= 0.50
            gate_dec = self._hysteresis.update(
                timestamp_ms=timestamp_ms,
                probe_elevated=probe_elevated,
                script_elevated=script_elevated,
            )

            if gate_dec.emit_probe_alert:
                ev_p = EngineEvent(
                    session_id=self._session_id,
                    timestamp_ms=timestamp_ms,
                    event_type="PROBE_ALERT",
                    severity="probe",
                    score_value=res_d.posterior_d,
                    summary=f"{res_d.recommendation_label} (P={res_d.posterior_d:.0%})",
                    payload={
                        "cue_contributions": res_d.cue_contributions,
                        "total_llr": res_d.total_llr,
                    },
                )
                self.db_writer.enqueue_event(ev_p)
                self.bus.publish(TOPIC_EVENT, ev_p)

            if gate_dec.emit_script_alert:
                ev_s = EngineEvent(
                    session_id=self._session_id,
                    timestamp_ms=timestamp_ms,
                    event_type="SCRIPT_PATTERN",
                    severity="script",
                    score_value=res_r.posterior_d,
                    summary=f"High Script-Read Pattern (P={res_r.posterior_d:.0%})",
                    payload={"cue_contributions": res_r.cue_contributions},
                )
                self.db_writer.enqueue_event(ev_s)
                self.bus.publish(TOPIC_EVENT, ev_s)

            if chain_turn and self._pending_probe_ms is not None:
                last_llr = res_d.per_turn_llr[-1] if res_d.per_turn_llr else 0.0
                last_dp = res_d.per_turn_d_prime[-1] if res_d.per_turn_d_prime else 0.0
                probe_rec = TurnProbeRecord(
                    turn_index=self._turn_counter,
                    question_end_ms=self._pending_probe_ms,
                    answer_start_ms=(
                        int(self._pending_probe_ms + rt_latency_s * 1000.0)
                        if rt_latency_s is not None
                        else None
                    ),
                    answer_end_ms=timestamp_ms,
                    response_latency_s=rt_latency_s,
                    msg_duration_s=msg_duration_s,
                    pre_onset_clicks=raw_r.get("pre_onset_keyclicks"),
                    boundary_pause_ratio=raw_r.get("boundary_pause_ratio"),
                    turn_llr=last_llr,
                    chain_posterior_d=res_d.posterior_d,
                    tail_p_value=ChainedBayesianCalculator.llr_to_null_p_value(last_llr, last_dp),
                    bh_fdr_pass=None,
                )
                self.db_writer.enqueue_probe(self._session_id, probe_rec)
                self._pending_probe_ms = None

            overlay = (
                (face.iris_left_xy, face.iris_right_xy, face.face_bbox_norm)
                if (face is not None and face.quality_ok)
                else None
            )
            snap = TelemetrySnapshot(
                session_id=self._session_id,
                timestamp_ms=timestamp_ms,
                state=self._state,
                confidence=confidence,
                tracking_ok=tracking_ok,
                calibration_progress=1.0 if self._deception_baseline is not None else 0.0,
                blink_rate_bpm=face.blink_rate_bpm if face else None,
                blink_delta=face.blink_rebound if face else None,
                head_motion_rms=face.head_motion_rms if face else None,
                gaze_x_norm=face.gaze_x_norm if face else None,
                f0_semitones=voice.pitch_f0_st if voice else None,
                vocal_tension=voice.vocal_tension if voice else None,
                sweep_periodicity=script.return_sweep_periodicity if script else None,
                posterior_d=res_d.posterior_d,
                posterior_r=res_r.posterior_d,
                integrity_union=res_d.integrity_union,
                oriented_z=z_d,
                evaluation=res_d,
                recommendation_label=res_d.recommendation_label,
                top_drivers_text=format_top_drivers(res_d.cue_contributions),
                baseline_drift_detected=drift_detected,
                baseline_drift_z=drift_z,
                complex_question_active=self._complex_question_active,
                face_overlay=overlay,
            )
            self._last_snapshot = snap
            self.db_writer.enqueue_telemetry(snap)
            self.bus.publish(TOPIC_TELEMETRY, snap)
            return snap

    # ------------------------------------------------------------------
    # Storage query facades (so msm_ui never touches sqlite3 directly)
    # ------------------------------------------------------------------

    def list_sessions(self) -> list[SessionSummary]:
        return self.db.list_sessions()

    def delete_session(self, session_id: str) -> None:
        self.db.delete_session(session_id)

    def export_session_csv(self, session_id: str, output_path: str | Path) -> Path:
        return self.db.export_session_csv(session_id, output_path)

    def export_session_json(self, session_id: str, output_path: str | Path) -> Path:
        return self.db.export_session_json(session_id, output_path)

    def export_session_markdown(self, session_id: str, output_path: str | Path) -> Path:
        return export_session_dossier_markdown(self.db.export_session_dict(session_id), output_path)
