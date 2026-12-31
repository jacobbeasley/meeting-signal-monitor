"""Headless pytest-qt smoke tests for Meeting Signal Monitor Desktop UI."""

from __future__ import annotations

from pathlib import Path

from pytestqt.qtbot import QtBot

from msm_engine.controller import EngineController
from msm_engine.core.config import MsmConfig, StorageConfig
from msm_engine.core.types import EngineState, TelemetrySnapshot
from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    ChainedBayesianCalculator,
    TurnObservation,
    make_equicorrelated_matrix,
)
from msm_engine.storage.session_db import SessionDatabase
from msm_ui.main_window import MainWindow


def test_main_window_tabs_inspector_pill_and_about(qtbot: QtBot, tmp_path: Path) -> None:
    cfg = MsmConfig(
        storage=StorageConfig(
            db_path=str(tmp_path / "ui_test.sqlite"),
            export_dir=str(tmp_path / "exports"),
            debug_dir=str(tmp_path / "debug_captures"),
            profiles_dir=str(tmp_path / "profiles"),
        )
    )
    ctrl = EngineController(config=cfg, db=SessionDatabase(cfg.storage.db_path))
    win = MainWindow(ctrl, enable_global_hotkeys=False)
    qtbot.addWidget(win)
    win.show()

    # All 6 tabs present
    assert win.tabs.count() == 6
    tab_names = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    assert [t.replace("&&", "&") for t in tab_names] == [
        "Live Monitor",
        "Import Recording",
        "Bayesian Matrix Lab",
        "Session History",
        "About & Science",
        "Settings",
    ]

    # Simple View: Under-the-Covers inspector is collapsed by default, then opens on click
    assert win.live_tab._inspector_drawer.isVisible() is False
    win.live_tab._toggle_drawer_btn.click()
    assert win.live_tab._inspector_drawer.isVisible() is True

    # Feed a realistic TelemetrySnapshot into Live View and Compact Pill
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    calc = ChainedBayesianCalculator(DEFAULT_DECEPTION_CUES, make_equicorrelated_matrix(names, 0.30))
    ev_res = calc.score_chain([TurnObservation("q1", {"rt_latency": 2.2, "head_rigidity": 1.3})])
    snap = TelemetrySnapshot(
        session_id="test-ui",
        timestamp_ms=10_000,
        state=EngineState.MONITORING,
        confidence=0.96,
        tracking_ok=True,
        calibration_progress=1.0,
        blink_rate_bpm=15.0,
        head_motion_rms=0.14,
        f0_semitones=27.5,
        sweep_periodicity=0.12,
        posterior_d=ev_res.posterior_d,
        posterior_r=0.22,
        integrity_union=ev_res.integrity_union,
        oriented_z={"rt_latency": 2.2, "head_rigidity": 1.3},
        evaluation=ev_res,
        recommendation_label=ev_res.recommendation_label,
    )
    win.live_tab.update_snapshot(snap)
    win.compact_pill.update_snapshot(snap)

    # Matrix tab column header check ("On", never "Cugs")
    assert win.matrix_tab._cue_table.horizontalHeaderItem(0).text() == "On"

    # About & Science tab citation search
    win.about_tab._search_edit.setText("DePaulo")
    assert "DePaulo" in win.about_tab._bib_browser.toPlainText()
    assert "10.1037/0033-2909.129.1.74" in win.about_tab._bib_browser.toHtml()

    # Compact Pill toggle works cleanly
    win.toggle_compact_pill()
    assert win.compact_pill.isVisible() is True
    win.toggle_compact_pill()
    assert win.compact_pill.isVisible() is False

    win.close()
