"""Tests for partial-modality calibration, recalibration reset, and profile transfer."""

from __future__ import annotations

from pathlib import Path

from msm_engine.controller import EngineController
from msm_engine.core.config import MsmConfig, StorageConfig
from msm_engine.core.types import EngineState, FaceSample, VoiceSample
from msm_engine.storage.session_db import SessionDatabase


def _make_controller(tmp_path: Path, db_name: str = "cal.sqlite") -> EngineController:
    cfg = MsmConfig(
        storage=StorageConfig(
            db_path=str(tmp_path / db_name),
            export_dir=str(tmp_path / "exports"),
            debug_dir=str(tmp_path / "debug_captures"),
            profiles_dir=str(tmp_path / "profiles"),
            flush_interval_s=0.05,
        )
    )
    return EngineController(config=cfg, db=SessionDatabase(cfg.storage.db_path))


def test_audio_only_calibration_and_scoring(tmp_path: Path) -> None:
    ctrl = _make_controller(tmp_path, "audio_only.sqlite")
    ctrl.start_session(source_video="none", source_audio="WASAPI Loopback")
    ctrl.start_calibration(duration_s=3.0, now_ms=0)

    for i in range(15):
        ts = i * 250
        ctrl.ingest_samples(
            timestamp_ms=ts,
            face=None,
            voice=VoiceSample(
                timestamp_ms=ts,
                speech_prob=0.9,
                is_voiced=True,
                pitch_f0_st=26.0 + 0.1 * (i % 4),
                vocal_tension=0.3 + 0.02 * (i % 3),
                quality_ok=True,
            ),
        )

    assert ctrl.state == EngineState.MONITORING
    assert ctrl.deception_baseline is not None
    assert set(ctrl.deception_baseline.cue_names) == {"pitch_f0_st", "vocal_tension"}

    snap = ctrl.ingest_samples(
        timestamp_ms=5_000,
        face=None,
        voice=VoiceSample(
            timestamp_ms=5_000,
            speech_prob=0.95,
            is_voiced=True,
            pitch_f0_st=28.0,
            vocal_tension=0.7,
            quality_ok=True,
        ),
    )
    assert snap is not None
    assert snap.evaluation is not None
    assert snap.posterior_d > 0.25
    ctrl.stop_session()


def test_video_only_calibration_and_profile_transfer(tmp_path: Path) -> None:
    ctrl1 = _make_controller(tmp_path, "vid1.sqlite")
    ctrl1.start_session(source_video="webcam:0", source_audio="none")
    ctrl1.start_calibration(duration_s=2.0, now_ms=0)

    for i in range(12):
        ts = i * 200
        ctrl1.ingest_samples(
            timestamp_ms=ts,
            face=FaceSample(
                timestamp_ms=ts,
                confidence=0.94,
                blink_rebound=0.5 + 0.1 * (i % 3),
                head_motion_rms=0.4 + 0.03 * (i % 4),
                quality_ok=True,
            ),
            voice=None,
        )

    assert ctrl1.state == EngineState.MONITORING
    assert ctrl1.deception_baseline is not None
    assert set(ctrl1.deception_baseline.cue_names) == {"blink_rebound", "head_rigidity"}

    profile_path = ctrl1.save_baseline_profile("speaker_video_only")
    ctrl1.stop_session()

    # Load into a brand new EngineController without recalibrating
    ctrl2 = _make_controller(tmp_path, "vid2.sqlite")
    loaded = ctrl2.load_baseline_profile(profile_path)
    assert loaded.cue_names == ("blink_rebound", "head_rigidity")
    ctrl2.start_session(source_video="webcam:0", source_audio="none")
    snap = ctrl2.ingest_samples(
        timestamp_ms=1000,
        face=FaceSample(
            timestamp_ms=1000,
            confidence=0.96,
            blink_rebound=3.5,
            head_motion_rms=0.05,
            quality_ok=True,
        ),
    )
    assert snap is not None and snap.posterior_d > 0.25
    ctrl2.stop_session()
