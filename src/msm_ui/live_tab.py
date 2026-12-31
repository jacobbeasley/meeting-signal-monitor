"""Live Monitor Tab: Simple Default View + Collapsible 'Under-the-Covers' Inspector."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from msm_engine.capture.audio_source import AudioDeviceInfo, list_audio_devices
from msm_engine.controller import EngineController
from msm_engine.core.types import EngineEvent, EngineState, FramePacket, RoiRect, TelemetrySnapshot
from msm_engine.scoring.statement_analyzer import StatementGrade
from msm_ui.plots import (
    ArcGaugeWidget,
    CorrelationHeatmapWidget,
    DualPosteriorPlot,
    LogOddsWaterfallPlot,
    SparklinePlot,
)
from msm_ui.statement_feed import StatementFeedWidget


class LiveMonitorTab(QWidget):
    """Calm default live dashboard with expandable math/signal inspector drawer."""

    request_roi_picker = pyqtSignal()
    request_start_live = pyqtSignal(str, object)  # video_mode, AudioDeviceInfo | None
    request_stop_live = pyqtSignal()
    request_calibrate = pyqtSignal()
    request_quick_recalibrate = pyqtSignal()
    request_mark_probe = pyqtSignal()
    request_pause_toggle = pyqtSignal()
    request_compact_pill = pyqtSignal()
    request_complex_question = pyqtSignal(bool)
    request_replay_live_statement = pyqtSignal(str)  # statement_id

    def __init__(self, controller: EngineController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._audio_devices: list[AudioDeviceInfo] = []
        self._roi: RoiRect | None = None
        self._inspector_open = False
        self._last_overlay: tuple[
            tuple[float, float] | None,
            tuple[float, float] | None,
            tuple[float, float, float, float] | None,
        ] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Inline 3-step onboarding & consent banner (dismissible)
        self._onboarding_banner = self._build_onboarding_banner()
        root.addWidget(self._onboarding_banner)

        # Adaptive Baseline Drift alert banner (hidden until long-call drift detected)
        self._drift_banner = QFrame()
        self._drift_banner.setObjectName("Card")
        self._drift_banner.setVisible(False)
        dr_lay = QHBoxLayout(self._drift_banner)
        dr_lay.setContentsMargins(10, 6, 10, 6)
        self._drift_lbl = QLabel(
            "Baseline drift detected — lighting, posture, or voice shifted. Quick recalibration recommended."
        )
        self._drift_lbl.setStyleSheet("color: #F59E0B; font-weight: 600; font-size: 11px;")
        dr_btn = QPushButton("Quick 15s Recalibrate")
        dr_btn.setObjectName("ProbeBtn")
        dr_btn.clicked.connect(self._on_quick_recal)
        dr_dismiss = QPushButton("Dismiss")
        dr_dismiss.setFixedWidth(70)
        dr_dismiss.clicked.connect(self._drift_banner.hide)
        dr_lay.addWidget(self._drift_lbl, stretch=1)
        dr_lay.addWidget(dr_btn)
        dr_lay.addWidget(dr_dismiss)
        root.addWidget(self._drift_banner)

        # Main 3-column workspace
        cols = QHBoxLayout()
        cols.setSpacing(10)
        root.addLayout(cols, stretch=1)

        cols.addWidget(self._build_left_column(), stretch=3)
        cols.addWidget(self._build_center_column(), stretch=6)
        cols.addWidget(self._build_right_column(), stretch=3)

        self.refresh_audio_devices()

    def _build_onboarding_banner(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("Card")
        lay = QHBoxLayout(frame)
        lay.setContentsMargins(12, 8, 12, 8)

        self._step1_lbl = QLabel("1. Pick Audio")
        self._step1_lbl.setObjectName("BadgeCyan")
        self._step2_lbl = QLabel("2. Lock Screen ROI / Source")
        self._step2_lbl.setObjectName("BadgeAmber")
        self._step3_lbl = QLabel("3. Calibrate 60s")
        self._step3_lbl.setObjectName("BadgeAmber")

        consent = QLabel(
            "Local-only processing · Zero raw A/V saved. Operator is responsible for recording/analysis consent."
        )
        consent.setObjectName("Muted")

        dismiss_btn = QPushButton("Dismiss")
        dismiss_btn.setFixedWidth(74)
        dismiss_btn.clicked.connect(frame.hide)

        lay.addWidget(self._step1_lbl)
        lay.addWidget(self._step2_lbl)
        lay.addWidget(self._step3_lbl)
        lay.addSpacing(12)
        lay.addWidget(consent, stretch=1)
        lay.addWidget(dismiss_btn)
        return frame

    def _build_left_column(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        # Video Preview Card
        preview_group = QGroupBox("Input && Tracking")
        p_lay = QVBoxLayout(preview_group)

        self._tracking_badge = QLabel("IDLE — SELECT SOURCE")
        self._tracking_badge.setObjectName("BadgeAmber")
        self._tracking_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        p_lay.addWidget(self._tracking_badge)

        self._video_preview = QLabel("Video preview\n(RAM only · never written to disk)")
        self._video_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_preview.setMinimumSize(240, 150)
        self._video_preview.setStyleSheet(
            "background-color: #0B0D11; border: 1px solid #262C36; border-radius: 6px; color: #9CA3AF;"
        )
        p_lay.addWidget(self._video_preview)

        self._overlay_chk = QCheckBox("Show Face && Iris Tracking Overlay")
        self._overlay_chk.setChecked(self._controller.config.app.show_face_overlay)
        p_lay.addWidget(self._overlay_chk)

        # Source pickers
        p_lay.addWidget(QLabel("Video Source:"))
        self._video_combo = QComboBox()
        self._video_combo.addItems(["Simulated Demo Stream", "Screen Region (ROI)", "Webcam 0"])
        p_lay.addWidget(self._video_combo)

        roi_btn = QPushButton("Select Screen Region (ROI)")
        roi_btn.clicked.connect(self.request_roi_picker.emit)
        p_lay.addWidget(roi_btn)

        p_lay.addWidget(QLabel("Audio Source (WASAPI / VB-Cable / BlackHole):"))
        self._audio_combo = QComboBox()
        p_lay.addWidget(self._audio_combo)

        lay.addWidget(preview_group)

        # Primary Controls Card
        ctrl_group = QGroupBox("Session Controls")
        c_lay = QVBoxLayout(ctrl_group)

        row_start = QHBoxLayout()
        self._start_btn = QPushButton("Start Monitor")
        self._start_btn.setObjectName("PrimaryBtn")
        self._start_btn.clicked.connect(self._on_start_clicked)
        self._stop_btn = QPushButton("Stop")
        self._stop_btn.clicked.connect(self.request_stop_live.emit)
        row_start.addWidget(self._start_btn)
        row_start.addWidget(self._stop_btn)
        c_lay.addLayout(row_start)

        self._cal_btn = QPushButton("Calibrate Baseline (60s)  [C]")
        self._cal_btn.clicked.connect(self.request_calibrate.emit)
        c_lay.addWidget(self._cal_btn)

        self._cal_bar = QProgressBar()
        self._cal_bar.setRange(0, 100)
        self._cal_bar.setValue(0)
        self._cal_bar.setFormat("Calibration: %p%")
        c_lay.addWidget(self._cal_bar)

        self._probe_btn = QPushButton("Mark Follow-Up Probe  [Q]")
        self._probe_btn.setObjectName("ProbeBtn")
        self._probe_btn.clicked.connect(self.request_mark_probe.emit)
        c_lay.addWidget(self._probe_btn)

        self._complex_btn = QPushButton("Complex Question (Soften Load): OFF")
        self._complex_btn.setCheckable(True)
        self._complex_btn.toggled.connect(self._on_complex_toggled)
        c_lay.addWidget(self._complex_btn)

        row_util = QHBoxLayout()
        pause_btn = QPushButton("Pause [Space]")
        pause_btn.clicked.connect(self.request_pause_toggle.emit)
        pill_btn = QPushButton("Compact Pill [M]")
        pill_btn.setObjectName("CyanBtn")
        pill_btn.clicked.connect(self.request_compact_pill.emit)
        row_util.addWidget(pause_btn)
        row_util.addWidget(pill_btn)
        c_lay.addLayout(row_util)

        save_prof_btn = QPushButton("Save Speaker Baseline Profile (Opt-In)")
        save_prof_btn.clicked.connect(self._on_save_profile)
        c_lay.addWidget(save_prof_btn)

        lay.addWidget(ctrl_group)
        lay.addStretch(1)
        return box

    def _build_center_column(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        # Simple View primary chart
        self._posterior_plot = DualPosteriorPlot()
        lay.addWidget(self._posterior_plot, stretch=3)

        # Toggle button for Under-the-Covers Inspector Drawer
        self._toggle_drawer_btn = QPushButton("Inspect Under the Covers (Math, Z-Scores && Signals) ▸")
        self._toggle_drawer_btn.setCheckable(True)
        self._toggle_drawer_btn.setChecked(False)
        self._toggle_drawer_btn.clicked.connect(self._toggle_inspector)
        lay.addWidget(self._toggle_drawer_btn)

        # Collapsible Under-the-Covers Inspector Drawer (hidden by default in Simple Mode)
        self._inspector_drawer = QFrame()
        self._inspector_drawer.setObjectName("Card")
        self._inspector_drawer.setVisible(False)
        d_lay = QVBoxLayout(self._inspector_drawer)
        d_lay.setContentsMargins(8, 8, 8, 8)
        d_lay.setSpacing(8)

        top_row = QHBoxLayout()
        # Per-cue oriented Z-score & contribution table
        self._cue_table = QTableWidget(6, 3)
        self._cue_table.setHorizontalHeaderLabels(["Cue", "Oriented Z", "Log-Odds Δ"])
        if vh := self._cue_table.verticalHeader():
            vh.setVisible(False)
        self._cue_table.setMinimumHeight(180)
        top_row.addWidget(self._cue_table, stretch=4)

        self._waterfall = LogOddsWaterfallPlot()
        self._waterfall.setMinimumHeight(180)
        top_row.addWidget(self._waterfall, stretch=5)

        self._corr_heatmap = CorrelationHeatmapWidget()
        top_row.addWidget(self._corr_heatmap, stretch=3)
        d_lay.addLayout(top_row)

        # 4 rolling raw signal sparklines
        sparks = QGridLayout()
        self._sp_blink = SparklinePlot("Blink Rate (BPM)", "#10B981")
        self._sp_head = SparklinePlot("Head Motion RMS", "#F59E0B")
        self._sp_sweep = SparklinePlot("Iris Return-Sweep", "#06B6D4")
        self._sp_f0 = SparklinePlot("Vocal F0 (semitones)", "#F97316")
        sparks.addWidget(self._sp_blink, 0, 0)
        sparks.addWidget(self._sp_head, 0, 1)
        sparks.addWidget(self._sp_sweep, 1, 0)
        sparks.addWidget(self._sp_f0, 1, 1)
        d_lay.addLayout(sparks)

        lay.addWidget(self._inspector_drawer, stretch=4)
        return box

    def _build_right_column(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self._gauge_d = ArcGaugeWidget("Follow-Up Probe Signal P(D|E)", "#F97316", "Baseline Nominal")
        self._drivers_chip = QLabel("Top drivers: awaiting calibrated signal")
        self._drivers_chip.setWordWrap(True)
        self._drivers_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drivers_chip.setStyleSheet(
            "background-color: #141820; border: 1px solid #262C36; border-radius: 6px; "
            "padding: 4px 8px; color: #CBD5E1; font-size: 11px;"
        )
        self._gauge_r = ArcGaugeWidget("Script-Read Pattern P(R|s)", "#06B6D4", "Spontaneous")
        lay.addWidget(self._gauge_d)
        lay.addWidget(self._drivers_chip)
        lay.addWidget(self._gauge_r)

        self._union_lbl = QLabel("Combined Integrity Union P(D ∪ R): 47.5%")
        self._union_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._union_lbl.setObjectName("Muted")
        lay.addWidget(self._union_lbl)

        # Right-column feed switcher: Live Statements (GPU) | Event Log
        feed_tabs = QTabWidget()
        self._live_statements = StatementFeedWidget(compact=True, show_replay=True)
        self._live_statements.statement_selected.connect(self._on_live_statement_clicked)
        self._live_statements.statement_replay_requested.connect(
            lambda g: self.request_replay_live_statement.emit(g.statement_id)
        )
        self._event_list = QListWidget()
        feed_tabs.addTab(self._live_statements, "Live Statements")
        feed_tabs.addTab(self._event_list, "Event Log")
        lay.addWidget(feed_tabs, stretch=1)
        return box

    def refresh_audio_devices(self) -> None:
        self._audio_devices = list_audio_devices()
        self._audio_combo.clear()
        if not self._audio_devices:
            self._audio_combo.addItem("No audio input detected (Demo mode available)")
            return
        for dev in self._audio_devices:
            tag = " ★" if dev.is_default else ""
            self._audio_combo.addItem(f"{dev.name}{tag}")

    def set_roi(self, roi: RoiRect) -> None:
        self._roi = roi
        self._video_combo.setCurrentText("Screen Region (ROI)")
        self._step2_lbl.setText(f"2. ROI Locked ({roi.width}x{roi.height})")
        self._step2_lbl.setObjectName("BadgeGreen")
        if st := self._step2_lbl.style():
            st.polish(self._step2_lbl)

    def _toggle_inspector(self, checked: bool) -> None:
        self._inspector_open = checked
        self._inspector_drawer.setVisible(checked)
        arrow = "▾" if checked else "▸"
        self._toggle_drawer_btn.setText(f"Inspect Under the Covers (Math, Z-Scores && Signals) {arrow}")

    def _on_start_clicked(self) -> None:
        v_mode = self._video_combo.currentText()
        idx = self._audio_combo.currentIndex()
        dev = self._audio_devices[idx] if 0 <= idx < len(self._audio_devices) else None
        self._step1_lbl.setObjectName("BadgeGreen")
        if st := self._step1_lbl.style():
            st.polish(self._step1_lbl)
        self.request_start_live.emit(v_mode, dev)

    def _on_save_profile(self) -> None:
        if self._controller.deception_baseline is None:
            QMessageBox.information(
                self, "Baseline Required", "Complete a baseline calibration before saving a profile."
            )
            return
        name, ok = QInputDialog.getText(self, "Save Baseline Profile", "Profile name (opt-in):")
        if ok and name.strip():
            path = self._controller.save_baseline_profile(name.strip())
            QMessageBox.information(self, "Profile Saved", f"Saved baseline profile to:\n{path}")

    def _on_quick_recal(self) -> None:
        self._drift_banner.hide()
        self.request_quick_recalibrate.emit()

    def _on_complex_toggled(self, checked: bool) -> None:
        self._complex_btn.setText(
            "Complex Question (Soften Load): ON" if checked else "Complex Question (Soften Load): OFF"
        )
        self.request_complex_question.emit(checked)

    def update_preview_frame(self, pkt: FramePacket) -> None:
        rgb = np.ascontiguousarray(pkt.rgb_frame, dtype=np.uint8)
        h, w, _ = rgb.shape
        qimg = QImage(rgb.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self._video_preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        if self._overlay_chk.isChecked() and self._last_overlay is not None:
            iris_l, iris_r, bbox = self._last_overlay
            pw, ph = pix.width(), pix.height()
            painter = QPainter(pix)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            if bbox is not None:
                bx, by, bw, bh = bbox
                painter.setPen(QPen(QColor("#10B981"), 1.5))
                painter.drawRect(int(bx * pw), int(by * ph), int(bw * pw), int(bh * ph))
            painter.setPen(QPen(QColor("#06B6D4"), 2.0))
            for iris in (iris_l, iris_r):
                if iris is not None:
                    ix, iy = int(iris[0] * pw), int(iris[1] * ph)
                    painter.drawEllipse(ix - 4, iy - 4, 8, 8)
                    painter.drawLine(ix - 7, iy, ix + 7, iy)
            painter.end()
        self._video_preview.setPixmap(pix)

    def update_snapshot(self, snap: TelemetrySnapshot) -> None:
        if snap.tracking_ok:
            self._tracking_badge.setText(f"TRACKING {snap.confidence * 100:.0f}%")
            self._tracking_badge.setObjectName("BadgeGreen")
        else:
            self._tracking_badge.setText("LOW CONF — GATED")
            self._tracking_badge.setObjectName("BadgeAmber")
        if st := self._tracking_badge.style():
            st.polish(self._tracking_badge)

        self._last_overlay = snap.face_overlay
        cal_pct = int(round(snap.calibration_progress * 100))
        self._cal_bar.setValue(cal_pct)
        if snap.state == EngineState.CALIBRATING:
            voice_ok = "Speech: OK" if snap.f0_semitones is not None else "Speech: Listening..."
            face_ok = "Face: OK" if snap.tracking_ok else "Face: Low Conf"
            self._cal_bar.setFormat(f"Calibrating %p% · {face_ok} · {voice_ok}")
        else:
            self._cal_bar.setFormat("Calibration: %p%")
        if snap.state == EngineState.MONITORING and cal_pct >= 100:
            self._step3_lbl.setText("3. Calibrated ✓")
            self._step3_lbl.setObjectName("BadgeGreen")
            if st3 := self._step3_lbl.style():
                st3.polish(self._step3_lbl)

        if snap.baseline_drift_detected:
            self._drift_lbl.setText(
                f"Baseline drift detected (mean |Z|={snap.baseline_drift_z:.2f}) — quick 15s recalibration recommended."
            )
            self._drift_banner.setVisible(True)

        self._posterior_plot.append_point(snap.timestamp_ms, snap.posterior_d, snap.posterior_r)

        d_sub = snap.recommendation_label or "Baseline Nominal"
        r_sub = (
            "High Script-Read Pattern"
            if snap.posterior_r >= 0.50
            else "Spontaneous Pattern"
        )
        self._gauge_d.set_value(snap.posterior_d, d_sub)
        self._drivers_chip.setText(
            f"Top drivers: {snap.top_drivers_text}"
            if snap.top_drivers_text
            else f"Status: {d_sub}"
        )
        self._gauge_r.set_value(snap.posterior_r, r_sub)
        self._union_lbl.setText(f"Combined Integrity Union P(D ∪ R): {snap.integrity_union * 100:.1f}%")

        # Update Under-the-Covers inspector widgets
        self._sp_blink.append(snap.blink_rate_bpm)
        self._sp_head.append(snap.head_motion_rms)
        self._sp_sweep.append(snap.sweep_periodicity)
        self._sp_f0.append(snap.f0_semitones)

        if snap.evaluation is not None:
            self._waterfall.update_from_result(snap.evaluation)
            contribs = snap.evaluation.cue_contributions
            self._cue_table.setRowCount(len(contribs))
            for row_idx, (cue_name, contrib) in enumerate(contribs.items()):
                z_val = snap.oriented_z.get(cue_name)
                self._cue_table.setItem(row_idx, 0, QTableWidgetItem(cue_name))
                self._cue_table.setItem(
                    row_idx, 1, QTableWidgetItem(f"{z_val:+.2f}" if z_val is not None else "GATED")
                )
                self._cue_table.setItem(row_idx, 2, QTableWidgetItem(f"{contrib:+.3f}"))
            self._cue_table.resizeColumnsToContents()

        rb = self._controller.deception_baseline
        if rb is not None:
            self._corr_heatmap.update_matrix(
                rb.cue_names,
                rb.corr_matrix,
                shrinkage_alpha=rb.shrinkage_alpha,
                used_identity_fallback=rb.used_identity_fallback,
            )

    def append_event(self, ev: EngineEvent) -> None:
        self._event_list.insertItem(0, f"[{ev.event_type}] {ev.summary}")

    def append_statement(self, grade: StatementGrade) -> None:
        self._live_statements.append_statement(grade)

    def _on_live_statement_clicked(self, grade: StatementGrade) -> None:
        """Clicking a live statement card opens the Inspector Drawer & displays its exact stats."""
        if not self._inspector_open:
            self._toggle_drawer_btn.setChecked(True)
            self._toggle_inspector(True)
        if grade.evaluation is not None:
            self._waterfall.update_from_result(grade.evaluation)
        contribs = grade.cue_contributions
        self._cue_table.setRowCount(len(contribs))
        for row_idx, (cue_name, contrib) in enumerate(contribs.items()):
            z_val = grade.oriented_z.get(cue_name)
            self._cue_table.setItem(row_idx, 0, QTableWidgetItem(cue_name))
            self._cue_table.setItem(
                row_idx, 1, QTableWidgetItem(f"{z_val:+.2f}" if z_val is not None else "GATED")
            )
            self._cue_table.setItem(row_idx, 2, QTableWidgetItem(f"{contrib:+.3f}"))
        self._cue_table.resizeColumnsToContents()
