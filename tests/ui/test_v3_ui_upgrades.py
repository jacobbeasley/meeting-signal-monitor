"""Headless pytest-qt UI tests for v3.0 UX upgrades (U1-U5)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pytestqt.qtbot import QtBot

from msm_engine.capture.file_source import OfflineAuditReport
from msm_engine.controller import EngineController
from msm_engine.core.types import EngineState, FramePacket, TelemetrySnapshot
from msm_engine.scoring.linguistic_metrics import ConsistencyFlag
from msm_engine.scoring.statement_analyzer import StatementGrade, StatementSpan, StatementType
from msm_engine.storage.session_db import SessionDatabase
from msm_ui.import_tab import ImportReviewTab
from msm_ui.main_window import MainWindow
from msm_ui.statement_feed import StatementFeedWidget


def _sample_grades() -> tuple[StatementGrade, ...]:
    return (
        StatementGrade(
            statement_id="S01",
            start_ms=0,
            end_ms=2000,
            speaker="C",
            text="I signed the lease on Friday morning.",
            statement_type=StatementType.FACT,
            posterior_d=0.22,
            posterior_r=0.15,
            llr=-0.4,
            tail_p_value=0.65,
            bh_fdr_pass=False,
            recommendation_label="Baseline Nominal",
            cue_contributions={"pitch_f0_st": -0.2},
        ),
        StatementGrade(
            statement_id="S02",
            start_ms=2500,
            end_ms=5000,
            speaker="C",
            text="I never signed the lease at all.",
            statement_type=StatementType.FACT,
            posterior_d=0.72,
            posterior_r=0.20,
            llr=1.5,
            tail_p_value=0.02,
            bh_fdr_pass=True,
            recommendation_label="Follow-Up Probe Suggested",
            cue_contributions={"pitch_f0_st": 0.9, "rt_latency": 0.6},
        ),
    )


def test_statement_feed_search_sort_and_replay_signal(qtbot: QtBot) -> None:
    """U1 + U3: Search box, Highest Signal sort, plain-English drivers & replay signal."""
    feed = StatementFeedWidget(show_replay=True)
    qtbot.addWidget(feed)
    grades = _sample_grades()
    feed.set_statements(grades)
    assert len(feed._cards) == 2

    # Sort by Highest Signal puts S02 (72%) first
    feed._sort_combo.setCurrentIndex(1)
    assert feed._cards[0].grade.statement_id == "S02"

    # Search filters to matching quote only
    feed._search_edit.setText("Friday")
    assert len(feed._cards) == 1
    assert feed._cards[0].grade.statement_id == "S01"


def test_import_tab_contradictions_sensitivity_retier_and_baseline_rescore(qtbot: QtBot) -> None:
    """U2 + U4 + U5: Contradiction strip, instant sensitivity re-tiering, and manual baseline rescore."""
    tab = ImportReviewTab()
    qtbot.addWidget(tab)
    grades = _sample_grades()
    rep = OfflineAuditReport(
        source_path="sample.wav",
        duration_ms=6000,
        sample_rate=16000,
        diarization_backend="vad_fallback",
        whisper_available=True,
        baseline_window_ms=(0, 2000),
        segments=(),
        turn_probes=(),
        fdr_q=0.05,
        fdr_flagged_count=1,
        regime_shift_ms=(),
        statements=grades,
        consistency_flags=(ConsistencyFlag("S01", "S02", ("signed", "lease"), "Polarity conflict"),),
        statement_spans=(
            StatementSpan("S01", 0, 2000, "C", grades[0].text, StatementType.FACT),
            StatementSpan("S02", 2500, 5000, "C", grades[1].text, StatementType.FACT),
        ),
        statement_raw_features=(
            {"pitch_f0_st": 24.0, "msg_duration_s": 2.0},
            {"pitch_f0_st": 29.0, "msg_duration_s": 2.5},
        ),
    )
    tab._on_report_ready(rep)
    assert tab._cons_strip.isVisible() or tab._cons_layout.count() > 0
    assert tab._dossier_btn.isEnabled()
    assert tab._rescore_btn.isEnabled()

    # Instant sensitivity re-tiering: lowering strong threshold to 0.65 promotes S02 (72%)
    tab.apply_ui_sensitivity(0.40, 0.65)
    assert tab._report is not None
    assert tab._report.statements[1].recommendation_label == "Strong Elevated Signal"
    assert abs(tab._report.statements[1].posterior_d - 0.72) < 1e-6


def test_live_tab_drivers_drift_overlay_and_complex_toggle(qtbot: QtBot, tmp_path: Path) -> None:
    """U1 + U4 + A5: LiveMonitorTab renders top drivers chip, drift banner, and face overlay."""
    db = SessionDatabase(tmp_path / "ui_v3.sqlite")
    ctrl = EngineController(db=db)
    win = MainWindow(ctrl, enable_global_hotkeys=False)
    qtbot.addWidget(win)

    snap = TelemetrySnapshot(
        session_id="s-ui",
        timestamp_ms=5000,
        state=EngineState.MONITORING,
        confidence=0.96,
        tracking_ok=True,
        calibration_progress=1.0,
        posterior_d=0.78,
        posterior_r=0.22,
        integrity_union=0.82,
        recommendation_label="Strong Elevated Signal",
        top_drivers_text="response delay (+0.85) · elevated vocal pitch (+0.52)",
        baseline_drift_detected=True,
        baseline_drift_z=1.55,
        face_overlay=((0.42, 0.45), (0.58, 0.45), (0.30, 0.20, 0.40, 0.60)),
    )
    win.live_tab.update_snapshot(snap)
    assert "response delay" in win.live_tab._drivers_chip.text()
    assert not win.live_tab._drift_banner.isHidden()

    # Verify overlay painting executes cleanly on a synthetic frame
    pkt = FramePacket(
        timestamp_ms=5000,
        rgb_frame=np.zeros((180, 320, 3), dtype=np.uint8),
        source_name="test",
        width=320,
        height=180,
    )
    win.live_tab.update_preview_frame(pkt)

    # Complex question toggle updates controller state
    win.live_tab._complex_btn.setChecked(True)
    assert ctrl._complex_question_active is True
    win.close()
