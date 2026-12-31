"""Main Desktop Application Window wiring all tabs, hotkeys, ROI picker, and Compact Pill."""

from __future__ import annotations

from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from msm_engine.capture.audio_source import AudioDeviceInfo, create_audio_source
from msm_engine.capture.protocols import AudioSource, VideoSource
from msm_engine.capture.video_source import ScreenRoiVideoSource, WebcamVideoSource
from msm_engine.controller import EngineController
from msm_engine.core.types import EngineState, RoiRect, SessionMode
from msm_ui.about_tab import AboutScienceTab
from msm_ui.bridge import EngineQtBridge, LivePipelineWorker
from msm_ui.compact_pill import CompactPillWindow
from msm_ui.history_tab import HistoryTab
from msm_ui.hotkeys import GlobalHotkeyManager
from msm_ui.import_tab import ImportReviewTab
from msm_ui.live_tab import LiveMonitorTab
from msm_ui.matrix_tab import BayesianMatrixTab
from msm_ui.region_picker import RegionPickerOverlay
from msm_ui.settings_tab import SettingsTab


class MainWindow(QMainWindow):
    """Top-level PyQt6 window shell strictly decoupled from msm_engine internals."""

    def __init__(self, controller: EngineController, *, enable_global_hotkeys: bool = True) -> None:
        super().__init__()
        self.setWindowTitle("Meeting Signal Monitor v3.0")
        self.resize(1380, 860)

        self.controller = controller
        self.bridge = EngineQtBridge(controller, max_hz=30.0)
        self._worker: LivePipelineWorker | None = None
        self._roi: RoiRect | None = None
        self._roi_overlay: RegionPickerOverlay | None = None
        self._rppg_enabled = controller.config.app.experimental_rppg
        self._live_whisper_enabled = False
        self._interviewer_mic_enabled = controller.config.app.interviewer_mic_auto_probe
        self._interviewer_mic_dev: AudioDeviceInfo | None = None

        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Persistent Header Status Bar
        header = QHBoxLayout()
        title = QLabel("Meeting Signal Monitor")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #F3F4F6;")
        subtitle = QLabel("Cognitive-Load, Arousal & Script-Reading Signal Telemetry")
        subtitle.setObjectName("Muted")
        privacy_pill = QLabel("Capture Ready · Zero Raw A/V Saved")
        privacy_pill.setObjectName("BadgeGreen")
        header.addWidget(title)
        header.addSpacing(8)
        header.addWidget(subtitle)
        header.addStretch(1)
        header.addWidget(privacy_pill)
        root.addLayout(header)

        # Tabs
        self.tabs = QTabWidget()
        self.live_tab = LiveMonitorTab(controller)
        mod_thr, strong_thr = controller.get_ui_sensitivity()
        self.import_tab = ImportReviewTab(
            moderate_thr=mod_thr,
            strong_thr=strong_thr,
            local_llm=controller.config.local_llm,
        )
        self.matrix_tab = BayesianMatrixTab()
        self.history_tab = HistoryTab(controller)
        self.about_tab = AboutScienceTab()
        self.settings_tab = SettingsTab(controller.config)

        self.tabs.addTab(self.live_tab, "Live Monitor")
        self.tabs.addTab(self.import_tab, "Import Recording")
        self.tabs.addTab(self.matrix_tab, "Bayesian Matrix Lab")
        self.tabs.addTab(self.history_tab, "Session History")
        self.tabs.addTab(self.about_tab, "About && Science")
        self.tabs.addTab(self.settings_tab, "Settings")
        root.addWidget(self.tabs, stretch=1)

        # Always-on-top Compact Corner Pill
        self.compact_pill = CompactPillWindow()
        self.compact_pill.probe_clicked.connect(self._on_mark_probe)
        self.compact_pill.pause_clicked.connect(self._on_pause_toggle)
        self.compact_pill.expand_clicked.connect(self.toggle_compact_pill)

        # Connect Live Tab signals
        self.live_tab.request_roi_picker.connect(self._open_roi_picker)
        self.live_tab.request_start_live.connect(self._start_live)
        self.live_tab.request_stop_live.connect(self._stop_live)
        self.live_tab.request_calibrate.connect(self._start_calibration)
        self.live_tab.request_quick_recalibrate.connect(self._start_quick_recalibration)
        self.live_tab.request_mark_probe.connect(self._on_mark_probe)
        self.live_tab.request_pause_toggle.connect(self._on_pause_toggle)
        self.live_tab.request_compact_pill.connect(self.toggle_compact_pill)
        self.live_tab.request_complex_question.connect(self.controller.set_complex_question)
        self.live_tab.request_replay_live_statement.connect(self._on_replay_live_statement)

        # Connect Engine Qt Bridge signals
        self.bridge.telemetry_received.connect(self.live_tab.update_snapshot)
        self.bridge.telemetry_received.connect(self.compact_pill.update_snapshot)
        self.bridge.event_received.connect(self.live_tab.append_event)
        self.bridge.preview_frame_received.connect(self.live_tab.update_preview_frame)
        self.bridge.statement_received.connect(self.live_tab.append_statement)

        # Window-focused single-key shortcuts (safe; never global)
        self._shortcuts: list[QShortcut] = []
        for key_str, slot in (
            ("Q", self._on_mark_probe),
            ("Space", self._on_pause_toggle),
            ("C", self._start_calibration),
            ("M", self.toggle_compact_pill),
            ("E", self._on_export_shortcut),
        ):
            sc = QShortcut(QKeySequence(key_str), self)
            sc.activated.connect(slot)
            self._shortcuts.append(sc)

        # Optional OS-global modifier hotkeys (Ctrl+Shift+Q / Ctrl+Shift+M)
        self._global_hotkeys = GlobalHotkeyManager(
            on_probe=self._on_mark_probe,
            on_toggle_pill=self.toggle_compact_pill,
        )
        self.settings_tab.global_hotkeys_toggled.connect(self._global_hotkeys.set_enabled)
        self.settings_tab.experimental_rppg_toggled.connect(self._on_rppg_toggled)
        self.settings_tab.live_whisper_toggled.connect(self._on_live_whisper_toggled)
        self.settings_tab.ui_sensitivity_changed.connect(self._on_ui_sensitivity_changed)
        self.settings_tab.interviewer_mic_changed.connect(self._on_interviewer_mic_changed)
        self.settings_tab.local_llm_changed.connect(self.import_tab.set_local_llm_config)
        self._live_whisper_enabled = self.settings_tab._live_whisper_chk.isChecked()
        self._interviewer_mic_enabled, self._interviewer_mic_dev = (
            self.settings_tab.current_interviewer_mic()
        )
        if enable_global_hotkeys and controller.config.app.global_hotkeys_enabled:
            self._global_hotkeys.start()

    def _open_roi_picker(self) -> None:
        self._roi_overlay = RegionPickerOverlay()
        self._roi_overlay.roi_selected.connect(self._on_roi_selected)
        self._roi_overlay.show()

    def _on_roi_selected(self, roi: RoiRect) -> None:
        self._roi = roi
        self.live_tab.set_roi(roi)

    def _start_live(self, video_mode: str, audio_device: AudioDeviceInfo | None) -> None:
        self._stop_live()
        demo = "Demo" in video_mode
        video_src: VideoSource | None = None
        audio_src: AudioSource | None = None
        mic_src: AudioSource | None = None

        if not demo:
            if "Screen Region" in video_mode and self._roi is not None:
                video_src = ScreenRoiVideoSource(
                    self._roi,
                    fps_target=self.controller.config.app.fps_target,
                    max_width=self.controller.config.app.video_max_width,
                )
            else:
                video_src = WebcamVideoSource(
                    0,
                    fps_target=self.controller.config.app.fps_target,
                    max_width=self.controller.config.app.video_max_width,
                )
            audio_src = create_audio_source(
                audio_device,
                backend=self.controller.config.app.audio_backend,
                sample_rate=self.controller.config.app.audio_sample_rate,
                ring_seconds=self.controller.config.app.audio_ring_seconds,
            )
            if self._interviewer_mic_enabled and self._interviewer_mic_dev is not None:
                mic_src = create_audio_source(
                    self._interviewer_mic_dev,
                    backend="sounddevice",
                    sample_rate=self.controller.config.app.audio_sample_rate,
                    ring_seconds=1.5,
                )

        self.controller.start_session(
            mode=SessionMode.LIVE,
            source_video=video_mode,
            source_audio=audio_device.name if audio_device else "simulated",
        )
        self._worker = LivePipelineWorker(
            self.controller,
            self.bridge,
            video_source=video_src,
            audio_source=audio_src,
            interviewer_mic_source=mic_src,
            demo_mode=demo,
            rppg_enabled=self._rppg_enabled,
            live_whisper_enabled=self._live_whisper_enabled,
        )
        self._worker.start()

    def _on_rppg_toggled(self, enabled: bool) -> None:
        self._rppg_enabled = bool(enabled)
        if self._worker is not None:
            self._worker.set_rppg_enabled(self._rppg_enabled)

    def _on_live_whisper_toggled(self, enabled: bool) -> None:
        self._live_whisper_enabled = bool(enabled)
        if self._worker is not None:
            self._worker.set_live_whisper_enabled(self._live_whisper_enabled)

    def _stop_live(self) -> None:
        if self._worker is not None:
            self._worker.stop()
            self._worker = None
        self.controller.stop_session()
        self.history_tab.refresh()

    def _start_calibration(self) -> None:
        self.controller.start_calibration(duration_s=60.0)

    def _start_quick_recalibration(self) -> None:
        self.controller.start_calibration(duration_s=15.0)

    def _on_ui_sensitivity_changed(self, moderate_thr: float, strong_thr: float) -> None:
        self.controller.set_ui_sensitivity(
            moderate_threshold=moderate_thr, strong_threshold=strong_thr
        )
        self.import_tab.apply_ui_sensitivity(moderate_thr, strong_thr)

    def _on_interviewer_mic_changed(self, enabled: bool, dev: object) -> None:
        self._interviewer_mic_enabled = bool(enabled)
        self._interviewer_mic_dev = dev if isinstance(dev, AudioDeviceInfo) else None

    def _on_replay_live_statement(self, statement_id: str) -> None:
        if self._worker is None:
            return
        clip = self._worker.get_live_statement_clip(statement_id)
        if clip is not None and clip.audio_samples.size > 0:
            try:
                import sounddevice as sd

                sd.stop()
                sd.play(clip.audio_samples, clip.sample_rate)
            except Exception:
                pass

    def _on_mark_probe(self) -> None:
        if self._worker is not None:
            self._worker.mark_probe()
        else:
            self.controller.mark_probe()

    def _on_pause_toggle(self) -> None:
        if self.controller.state == EngineState.PAUSED:
            self.controller.resume()
        else:
            self.controller.pause()

    def _on_export_shortcut(self) -> None:
        self.tabs.setCurrentWidget(self.history_tab)
        self.history_tab.refresh()

    def toggle_compact_pill(self) -> None:
        if self.compact_pill.isVisible():
            self.compact_pill.hide()
            self.showNormal()
            self.activateWindow()
        else:
            self.hide()
            self.compact_pill.show()

    def closeEvent(self, event: object) -> None:
        self._global_hotkeys.stop()
        self._stop_live()
        self.bridge.close()
        self.compact_pill.close()
        super().closeEvent(event)  # type: ignore[arg-type]
