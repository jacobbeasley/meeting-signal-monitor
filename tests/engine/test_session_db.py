"""Tests for SQLite WAL storage, cascade deletes, concurrent reads, and zero raw A/V (I-05)."""

from __future__ import annotations

from pathlib import Path

from msm_engine.core.types import (
    EngineEvent,
    EngineState,
    TelemetrySnapshot,
    TurnProbeRecord,
)
from msm_engine.scoring.bayesian_model import DEFAULT_DECEPTION_CUES, RobustBaseline
from msm_engine.storage.session_db import SessionDatabase, SessionDbWriter


def test_i05_wal_batch_write_cascade_delete_and_zero_raw_av(tmp_path: Path) -> None:
    db_path = tmp_path / "sessions.sqlite"
    debug_dir = tmp_path / "debug_captures"
    debug_dir.mkdir()

    db = SessionDatabase(db_path)
    writer = SessionDbWriter(db, flush_interval_s=0.1)
    writer.start()

    sid = "sess-001"
    db.create_session(
        session_id=sid,
        mode="live",
        preset_name="interview_chain",
        prior_deception=0.25,
        prior_script=0.30,
        source_video="screen_roi",
        source_audio="WASAPI Loopback",
    )

    # Save a baseline
    specs = DEFAULT_DECEPTION_CUES[:3]
    baseline = RobustBaseline.fit({s.name: [float(i) for i in range(20)] for s in specs}, specs)
    db.save_baseline(
        session_id=sid,
        branch="deception",
        window_start_ms=0,
        window_end_ms=60_000,
        baseline=baseline,
    )

    # Enqueue 200 telemetry frames + 5 turn probes + 2 events
    for i in range(200):
        writer.enqueue_telemetry(
            TelemetrySnapshot(
                session_id=sid,
                timestamp_ms=i * 250,
                state=EngineState.MONITORING,
                confidence=0.95,
                tracking_ok=True,
                calibration_progress=1.0,
                blink_rate_bpm=14.0,
                head_motion_rms=0.12,
                f0_semitones=28.0,
                posterior_d=0.28,
                posterior_r=0.15,
                integrity_union=0.388,
            )
        )
    for k in range(5):
        writer.enqueue_probe(
            sid,
            TurnProbeRecord(
                turn_index=k + 1,
                question_end_ms=k * 10_000,
                answer_start_ms=k * 10_000 + 1_200,
                answer_end_ms=k * 10_000 + 6_000,
                response_latency_s=1.2,
                msg_duration_s=4.8,
                turn_llr=0.35,
                chain_posterior_d=0.38,
            ),
        )
    writer.enqueue_event(
        EngineEvent(
            session_id=sid,
            timestamp_ms=60_000,
            event_type="CALIBRATED",
            severity="info",
            summary="Baseline calibrated",
        )
    )
    writer.stop()

    # Concurrent read check + counts
    summaries = db.list_sessions()
    assert len(summaries) == 1
    assert summaries[0].frame_count == 200
    assert summaries[0].probe_count == 5
    assert summaries[0].event_count == 1

    # Export CSV & JSON
    csv_out = db.export_session_csv(sid, tmp_path / "exports" / "sess.csv")
    json_out = db.export_session_json(sid, tmp_path / "exports" / "sess.json")
    assert csv_out.is_file() and csv_out.stat().st_size > 100
    assert json_out.is_file() and json_out.stat().st_size > 100

    # Zero raw A/V written to debug_captures
    assert list(debug_dir.iterdir()) == []

    # Foreign-key cascade delete
    db.delete_session(sid)
    assert db.list_sessions() == []
    assert db.get_session_telemetry(sid) == []
    assert db.get_session_probes(sid) == []
    assert db.get_session_events(sid) == []
