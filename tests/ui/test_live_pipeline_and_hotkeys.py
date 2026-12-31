"""Integration tests for LivePipelineWorker, GlobalHotkeyManager, ImportReviewTab, and HistoryTab."""

from __future__ import annotations

import inspect
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from pytestqt.qtbot import QtBot

from msm_engine.capture.video_source import SyntheticVideoSource
from msm_engine.controller import EngineController
from msm_engine.core.config import MsmConfig, StorageConfig
from msm_engine.core.types import TelemetrySnapshot
from msm_engine.storage.session_db import SessionDatabase
from msm_ui.bridge import EngineQtBridge, LivePipelineWorker
from msm_ui.history_tab import HistoryTab
from msm_ui.hotkeys import GlobalHotkeyManager
from msm_ui.import_tab import ImportReviewTab


class _SyntheticAudioSource:
    """Minimal AudioSource protocol implementation emitting a 180 Hz voiced tone."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self._sr = sample_rate
        t = np.arange(sample_rate, dtype=np.float32) / sample_rate
        self._wave = (0.25 * np.sin(2.0 * np.pi * 180.0 * t)).astype(np.float32)
        self._started = False

    @property
    def source_name(self) -> str:
        return "synthetic:audio"

    @property
    def sample_rate(self) -> int:
        return self._sr

    def start(self) -> None:
        self._started = True

    def read_window(self, duration_s: float) -> np.ndarray:
        n = min(self._wave.size, max(1, int(round(duration_s * self._sr))))
        return self._wave[:n].copy()

    def stop(self) -> None:
        self._started = False


def test_live_pipeline_worker_end_to_end(qtbot: QtBot, tmp_path: Path) -> None:
    cfg = MsmConfig(
        storage=StorageConfig(
            db_path=str(tmp_path / "live_e2e.sqlite"),
            export_dir=str(tmp_path / "exports"),
            debug_dir=str(tmp_path / "debug"),
            profiles_dir=str(tmp_path / "profiles"),
            flush_interval_s=0.05,
        )
    )
    ctrl = EngineController(config=cfg, db=SessionDatabase(cfg.storage.db_path))
    bridge = EngineQtBridge(ctrl, max_hz=30.0)
    received: list[TelemetrySnapshot] = []
    bridge.telemetry_received.connect(received.append)

    ctrl.start_session(source_video="synthetic:test", source_audio="synthetic:audio")
    worker = LivePipelineWorker(
        ctrl,
        bridge,
        video_source=SyntheticVideoSource(),
        audio_source=_SyntheticAudioSource(),
        demo_mode=False,
    )
    worker.start()
    worker.mark_probe()

    qtbot.waitUntil(lambda: len(received) >= 2, timeout=4000)
    worker.stop()
    ctrl.stop_session()
    bridge.close()

    sessions = ctrl.list_sessions()
    assert len(sessions) == 1
    assert sessions[0].frame_count >= 2
    assert sessions[0].event_count >= 1


def test_global_hotkey_manager_never_binds_bare_space() -> None:
    src = inspect.getsource(GlobalHotkeyManager)
    assert '"<space>"' not in src.lower()
    assert "'<space>'" not in src.lower()
    assert "<ctrl>+<shift>+q" in src.lower()
    assert "<ctrl>+<shift>+m" in src.lower()

    mgr = GlobalHotkeyManager(on_probe=lambda: None, on_toggle_pill=lambda: None)
    mgr.set_enabled(False)
    assert mgr.is_enabled is False


def test_import_tab_and_history_tab_qt(qtbot: QtBot, tmp_path: Path) -> None:
    # Build a short 2-speaker synthetic WAV
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    tone = (0.25 * np.sin(2.0 * np.pi * 175.0 * t)).astype(np.float32)
    sil = np.zeros(int(sr * 0.6), dtype=np.float32)
    audio = np.concatenate([tone, sil, tone, sil, tone, sil, tone, sil])
    wav = tmp_path / "sample.wav"
    sf.write(str(wav), audio, sr)

    imp = ImportReviewTab()
    qtbot.addWidget(imp)
    imp.load_recording(wav)
    qtbot.waitUntil(lambda: imp._report is not None, timeout=5000)
    assert imp._statement_feed.total_count >= 1
    assert imp._export_btn.isEnabled() is True

    # HistoryTab displays sessions and supports deletion
    cfg = MsmConfig(storage=StorageConfig(db_path=str(tmp_path / "hist.sqlite")))
    ctrl = EngineController(config=cfg, db=SessionDatabase(cfg.storage.db_path))
    ctrl.start_session(source_video="demo", source_audio="demo")
    time.sleep(0.05)
    ctrl.stop_session()

    hist = HistoryTab(ctrl)
    qtbot.addWidget(hist)
    assert hist._table.rowCount() == 1
    hist._table.selectRow(0)
    hist._delete_selected()
    assert hist._table.rowCount() == 0
