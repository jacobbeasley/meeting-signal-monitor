"""Thread-safe Qt signal bridge and background live-capture worker."""

from __future__ import annotations

import math
import time
from threading import Event, Thread

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from msm_engine.capture.interviewer_vad import InterviewerMicWatcher
from msm_engine.capture.live_statements import (
    LiveStatementBuffer,
    LiveStatementClip,
    LiveStatementTranscriber,
)
from msm_engine.capture.protocols import AudioSource, VideoSource
from msm_engine.controller import EngineController
from msm_engine.core.types import (
    EngineEvent,
    FaceSample,
    FramePacket,
    ScriptSample,
    TelemetrySnapshot,
    VoiceSample,
)
from msm_engine.extractors.face_metrics import FaceMetricExtractor
from msm_engine.extractors.latency_tracker import LatencyTracker
from msm_engine.extractors.rppg_experimental import RppgExperimentalExtractor
from msm_engine.extractors.script_metrics import ScriptMetricExtractor
from msm_engine.extractors.voice_metrics import VoiceMetricExtractor
from msm_engine.scoring.statement_analyzer import StatementGrade


class EngineQtBridge(QObject):
    """Adapts headless EngineController callbacks to 30 Hz throttled Qt signals."""

    telemetry_received = pyqtSignal(object)  # TelemetrySnapshot
    event_received = pyqtSignal(object)  # EngineEvent
    preview_frame_received = pyqtSignal(object)  # FramePacket
    statement_received = pyqtSignal(object)  # StatementGrade

    def __init__(self, controller: EngineController, max_hz: float = 30.0) -> None:
        super().__init__()
        self.controller = controller
        self._min_interval_s = 1.0 / max(max_hz, 1.0)
        self._last_telem_t = 0.0
        self._unsub_telem = controller.subscribe_telemetry(self._on_telemetry)
        self._unsub_ev = controller.subscribe_events(self._on_event)
        self._unsub_stmt = controller.subscribe_statements(self._on_statement)

    def _on_telemetry(self, snap: TelemetrySnapshot) -> None:
        now = time.perf_counter()
        if now - self._last_telem_t < self._min_interval_s:
            return
        self._last_telem_t = now
        self.telemetry_received.emit(snap)

    def _on_event(self, ev: EngineEvent) -> None:
        self.event_received.emit(ev)

    def _on_statement(self, grade: StatementGrade) -> None:
        self.statement_received.emit(grade)

    def emit_preview_frame(self, pkt: FramePacket) -> None:
        self.preview_frame_received.emit(pkt)

    def close(self) -> None:
        self._unsub_telem()
        self._unsub_ev()
        self._unsub_stmt()


class LivePipelineWorker:
    """Background worker driving VideoSource + AudioSource -> Extractors -> EngineController."""

    def __init__(
        self,
        controller: EngineController,
        bridge: EngineQtBridge,
        *,
        video_source: VideoSource | None = None,
        audio_source: AudioSource | None = None,
        interviewer_mic_source: AudioSource | None = None,
        demo_mode: bool = False,
        rppg_enabled: bool = False,
        live_whisper_enabled: bool = False,
    ) -> None:
        self.controller = controller
        self.bridge = bridge
        self._video = video_source
        self._audio = audio_source
        self._interviewer_mic_source = interviewer_mic_source
        self._mic_watcher: InterviewerMicWatcher | None = None
        self._demo_mode = demo_mode
        self._stop = Event()
        self._thread: Thread | None = None

        self._fps_target = max(1, controller.config.app.fps_target)
        self._audio_hop_s = max(0.05, controller.config.app.audio_hop_ms / 1000.0)
        self._audio_win_s = max(0.5, controller.config.app.audio_ring_seconds)

        self._face_ext = FaceMetricExtractor()
        self._voice_ext = VoiceMetricExtractor(sample_rate=controller.config.app.audio_sample_rate)
        self._script_ext = ScriptMetricExtractor(fps=float(self._fps_target))
        self._latency = LatencyTracker()
        self._rppg_ext = RppgExperimentalExtractor(
            enabled=rppg_enabled, fps=float(self._fps_target)
        )
        self.statement_buffer = LiveStatementBuffer(max_items=15)
        self._transcriber = LiveStatementTranscriber(
            on_statement=self._on_live_statement,
            get_baseline=lambda: self.controller.deception_baseline,
            get_calculator=lambda: self.controller.deception_calculator,
            get_thresholds=self.controller.get_ui_sensitivity,
            enabled=live_whisper_enabled,
        )
        if interviewer_mic_source is not None:
            self._mic_watcher = InterviewerMicWatcher(
                audio_source=interviewer_mic_source,
                on_question_end=self._on_auto_question_end,
            )

    def _on_auto_question_end(self, ts_ms: int) -> None:
        """Hands-free interviewer VAD callback stamping `question_end_ms` automatically."""
        self._latency.mark_question_end(ts_ms)
        self.controller.mark_probe(ts_ms)

    def get_live_statement_clip(self, statement_id: str) -> LiveStatementClip | None:
        """Fetch an in-memory live statement audio clip for zero-disk RAM replay."""
        return self.statement_buffer.get(statement_id)

    def _on_live_statement(self, clip: LiveStatementClip) -> None:
        self.statement_buffer.push(clip)
        self.controller.publish_statement(clip.grade)

    def set_rppg_enabled(self, enabled: bool) -> None:
        self._rppg_ext.enabled = bool(enabled)

    def set_live_whisper_enabled(self, enabled: bool) -> None:
        self._transcriber.enabled = bool(enabled)

    def mark_probe(self) -> None:
        ts = int(time.time() * 1000)
        self._latency.mark_question_end(ts)
        self.controller.mark_probe(ts)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        if self._video is not None:
            self._video.start()
        if self._audio is not None:
            self._audio.start()
        if self._mic_watcher is not None:
            self._mic_watcher.start()
        self._transcriber.start()
        self._thread = Thread(target=self._run, name="LivePipelineWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._transcriber.stop()
        if self._mic_watcher is not None:
            self._mic_watcher.stop()
        if self._video is not None:
            self._video.stop()
        if self._audio is not None:
            self._audio.stop()
        self._face_ext.close()

    def _run(self) -> None:
        step = 0
        video_period_s = 1.0 / float(self._fps_target)
        last_audio_t = 0.0
        cached_voice: VoiceSample | None = None

        while not self._stop.is_set():
            loop_t0 = time.perf_counter()
            ts = int(time.time() * 1000)
            if self._demo_mode:
                self._run_demo_tick(ts, step)
                step += 1
                self._stop.wait(timeout=self._audio_hop_s)
                continue

            face_sample: FaceSample | None = None
            if self._video is not None:
                pkt = self._video.read_frame(timeout=video_period_s)
                if pkt is not None:
                    self.bridge.emit_preview_frame(pkt)
                    face_sample = self._face_ext.process_frame(pkt)
                    self._script_ext.push_gaze_x(face_sample.gaze_x_norm)
                    if self._rppg_ext.enabled:
                        self._rppg_ext.push_roi_rgb(pkt.rgb_frame)

            # Run audio DSP on independent audio_hop_ms (250 ms) cadence over ring buffer
            rt_s: float | None = None
            dur_s: float | None = None
            chain_turn = False
            audio_due = (loop_t0 - last_audio_t) >= self._audio_hop_s

            if self._audio is not None and audio_due:
                last_audio_t = loop_t0
                win = self._audio.read_window(self._audio_win_s)
                if win.size > 0:
                    cached_voice = self._voice_ext.process_window(win, timestamp_ms=ts)
                    self._script_ext.push_f0(cached_voice.pitch_f0_st)
                    done = self._latency.update(
                        timestamp_ms=ts,
                        is_voiced=cached_voice.is_voiced,
                        click_bursts=cached_voice.pre_onset_clicks or 0.0,
                    )
                    if done is not None:
                        rt_s = done.response_latency_s
                        dur_s = done.msg_duration_s
                        self._script_ext.push_latency(rt_s)
                        chain_turn = True
                        self._transcriber.submit_utterance(
                            start_ms=done.answer_start_ms,
                            end_ms=done.answer_end_ms,
                            audio=win,
                            sample_rate=self._audio.sample_rate,
                            raw_features={
                                "rt_latency": rt_s,
                                "blink_rebound": face_sample.blink_rebound if face_sample else None,
                                "head_rigidity": face_sample.head_motion_rms if face_sample else None,
                                "facial_tension": face_sample.facial_tension if face_sample else None,
                                "pitch_f0_st": cached_voice.pitch_f0_st,
                                "vocal_tension": cached_voice.vocal_tension,
                                "hnr_db": cached_voice.hnr_db,
                                "shimmer_db": cached_voice.shimmer_db,
                                "msg_duration_s": dur_s,
                            },
                        )

            if face_sample is not None or audio_due:
                script_sample = self._script_ext.snapshot(
                    timestamp_ms=ts,
                    pre_onset_keyclicks=cached_voice.pre_onset_clicks if cached_voice else None,
                )
                self.controller.ingest_samples(
                    timestamp_ms=ts,
                    face=face_sample,
                    voice=cached_voice,
                    script=script_sample,
                    rt_latency_s=rt_s,
                    msg_duration_s=dur_s,
                    chain_turn=chain_turn,
                )

            sleep_s = video_period_s - (time.perf_counter() - loop_t0)
            if sleep_s > 0.0:
                self._stop.wait(timeout=sleep_s)

    def _run_demo_tick(self, ts: int, step: int) -> None:
        """Generates smooth, realistic live telemetry for interactive demos & UI verification."""
        phase = step * 0.25
        elevated = (step % 40) >= 26
        face = FaceSample(
            timestamp_ms=ts,
            confidence=0.97,
            yaw_deg=3.0 * math.sin(phase * 0.4),
            pitch_deg=1.5 * math.cos(phase * 0.3),
            ear=0.29,
            blink_rate_bpm=14.0 + (4.5 if elevated else 0.5 * math.sin(phase)),
            blink_rebound=3.8 if elevated else 0.4 + 0.3 * math.sin(phase),
            head_motion_rms=0.08 if elevated else 0.42 + 0.05 * math.cos(phase),
            gaze_x_norm=0.4 * ((phase * 0.35) % 1.0) - 0.2,
            facial_tension=0.45 if elevated else 0.12 + 0.02 * math.sin(phase),
            iris_left_xy=(0.43 + 0.02 * math.sin(phase), 0.44),
            iris_right_xy=(0.57 + 0.02 * math.sin(phase), 0.44),
            face_bbox_norm=(0.30, 0.18, 0.40, 0.64),
            quality_ok=True,
        )
        voice = VoiceSample(
            timestamp_ms=ts,
            speech_prob=0.92,
            is_voiced=True,
            voiced_frame_count=12,
            pitch_f0_st=28.5 if elevated else 25.2 + 0.2 * math.sin(phase * 0.7),
            vocal_tension=0.72 if elevated else 0.22 + 0.03 * math.cos(phase),
            pre_onset_clicks=3.0 if elevated else 0.0,
            rms_energy=0.06,
            quality_ok=True,
        )
        script = ScriptSample(
            timestamp_ms=ts,
            return_sweep_periodicity=0.74 if elevated else 0.08 + 0.02 * abs(math.sin(phase)),
            rt_uniformity_low_cv=0.06 if elevated else 0.45,
            boundary_pause_ratio=0.82 if elevated else 0.35,
            read_prosody_slope=1.4 if elevated else 0.2,
            pre_onset_keyclicks=3.0 if elevated else 0.0,
        )
        # Emit a clean synthetic preview frame
        frame = np.full((180, 320, 3), 24, dtype=np.uint8)
        self.bridge.emit_preview_frame(
            FramePacket(
                timestamp_ms=ts,
                rgb_frame=frame,
                source_name="demo:simulated",
                width=320,
                height=180,
            )
        )
        self.controller.ingest_samples(
            timestamp_ms=ts,
            face=face,
            voice=voice,
            script=script,
            rt_latency_s=2.8 if elevated else 0.85,
            msg_duration_s=1.8 if elevated else 4.9,
        )
