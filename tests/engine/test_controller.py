"""End-to-end headless tests for EngineController lifecycle, calibration, and probes."""

from __future__ import annotations

from pathlib import Path

from msm_engine.controller import EngineController
from msm_engine.core.config import MsmConfig, StorageConfig
from msm_engine.core.types import (
    EngineEvent,
    EngineState,
    FaceSample,
    ScriptSample,
    TelemetrySnapshot,
    VoiceSample,
)
from msm_engine.storage.session_db import SessionDatabase


def test_controller_calibration_monitoring_and_profile_roundtrip(tmp_path: Path) -> None:
    cfg = MsmConfig(
        storage=StorageConfig(
            db_path=str(tmp_path / "sessions.sqlite"),
            export_dir=str(tmp_path / "exports"),
            debug_dir=str(tmp_path / "debug_captures"),
            profiles_dir=str(tmp_path / "profiles"),
            flush_interval_s=0.05,
        )
    )
    ctrl = EngineController(config=cfg, db=SessionDatabase(cfg.storage.db_path))

    snaps: list[TelemetrySnapshot] = []
    events: list[EngineEvent] = []
    ctrl.subscribe_telemetry(snaps.append)
    ctrl.subscribe_events(events.append)

    sid = ctrl.start_session(source_video="webcam:0", source_audio="WASAPI Loopback")
    ctrl.start_calibration(duration_s=5.0, now_ms=0)
    assert ctrl.state == EngineState.CALIBRATING

    # Feed 15 neutral calibration samples
    for i in range(15):
        ts = i * 400
        ctrl.ingest_samples(
            timestamp_ms=ts,
            face=FaceSample(
                timestamp_ms=ts,
                confidence=0.95,
                blink_rebound=1.0 + 0.05 * (i % 3),
                head_motion_rms=0.5 + 0.02 * (i % 4),
                quality_ok=True,
            ),
            voice=VoiceSample(
                timestamp_ms=ts,
                speech_prob=0.9,
                is_voiced=True,
                pitch_f0_st=25.0 + 0.1 * (i % 5),
                vocal_tension=0.2 + 0.01 * (i % 3),
                quality_ok=True,
            ),
            script=ScriptSample(timestamp_ms=ts, return_sweep_periodicity=0.05),
            rt_latency_s=0.8 + 0.05 * (i % 3),
            msg_duration_s=5.0 + 0.2 * (i % 3),
        )

    assert ctrl.state == EngineState.MONITORING
    assert ctrl.deception_baseline is not None
    assert any(e.event_type == "CALIBRATED" for e in events)

    # Mark probe and ingest 3 elevated windows -> triggers hysteresis PROBE_ALERT
    ctrl.mark_probe(timestamp_ms=7_000)
    for j in range(3):
        ts = 8_000 + j * 500
        ctrl.ingest_samples(
            timestamp_ms=ts,
            face=FaceSample(
                timestamp_ms=ts,
                confidence=0.96,
                blink_rebound=4.5,
                head_motion_rms=0.05,
                quality_ok=True,
            ),
            voice=VoiceSample(
                timestamp_ms=ts,
                speech_prob=0.95,
                is_voiced=True,
                pitch_f0_st=29.0,
                vocal_tension=0.8,
                quality_ok=True,
            ),
            rt_latency_s=3.2,
            msg_duration_s=1.2,
            chain_turn=(j == 2),
        )

    assert any(e.event_type == "PROBE_MARKED" for e in events)
    assert any(e.event_type == "PROBE_ALERT" for e in events)

    # Explicit opt-in profile save & load
    prof_path = ctrl.save_baseline_profile("test_speaker")
    assert prof_path.is_file()
    loaded = ctrl.load_baseline_profile(prof_path)
    assert loaded.cue_names == ctrl.deception_baseline.cue_names

    ctrl.stop_session()
    assert ctrl.state == EngineState.IDLE
    sessions = ctrl.list_sessions()
    assert len(sessions) == 1 and sessions[0].session_id == sid
    assert sessions[0].probe_count == 1
