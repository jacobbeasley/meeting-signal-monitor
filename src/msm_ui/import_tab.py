"""Offline Recording Review: Interactive Statement Feed, Side-by-Side Contradictions,
Buffered Synced A/V Playback, Click-to-Scrub, Manual Baseline Window & Dossier Export.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QElapsedTimer, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from msm_engine.capture.file_source import (
    OfflineAuditReport,
    OfflineFileAnalyzer,
    extract_audio_clip,
    read_video_clip_frames,
    read_video_frame_at,
    rescore_report_with_baseline_window,
)
from msm_engine.core.config import LocalLlmConfig
from msm_engine.scoring.bayesian_model import format_top_drivers
from msm_engine.scoring.linguistic_metrics import ConsistencyFlag
from msm_engine.scoring.local_llm import llm_suggest_followup_probe
from msm_engine.scoring.statement_analyzer import (
    StatementGrade,
    StatementType,
    retier_statement_grades,
)
from msm_engine.storage.report_exporter import (
    export_offline_report_html,
    export_offline_report_markdown,
)
from msm_ui.plots import ArcGaugeWidget, LogOddsWaterfallPlot
from msm_ui.statement_feed import StatementFeedWidget, statement_accent_hex


class _AuditWorker(QThread):
    finished_report = pyqtSignal(object)  # OfflineAuditReport
    failed = pyqtSignal(str)

    def __init__(
        self,
        file_path: Path,
        *,
        enable_whisper: bool = True,
        moderate_thr: float = 0.60,
        strong_thr: float = 0.75,
        local_llm: LocalLlmConfig | None = None,
    ) -> None:
        super().__init__()
        self._file_path = file_path
        self._enable_whisper = enable_whisper
        self._moderate_thr = moderate_thr
        self._strong_thr = strong_thr
        self._local_llm = local_llm

    def run(self) -> None:
        try:
            analyzer = OfflineFileAnalyzer(
                moderate_threshold_prob=self._moderate_thr,
                strong_threshold_prob=self._strong_thr,
                local_llm=self._local_llm,
            )
            report = analyzer.analyze_file(
                self._file_path, enable_whisper=self._enable_whisper, enable_video=True
            )
            self.finished_report.emit(report)
        except Exception as exc:
            self.failed.emit(str(exc))


class _ClipBufferWorker(QThread):
    """Pre-buffers RGB frames for smooth 18 FPS synced offline clip playback."""

    frames_ready = pyqtSignal(list)  # list[tuple[int, np.ndarray]]

    def __init__(self, source_path: str, start_ms: int, end_ms: int) -> None:
        super().__init__()
        self._source_path = source_path
        self._start_ms = start_ms
        self._end_ms = end_ms

    def run(self) -> None:
        frames = read_video_clip_frames(
            self._source_path, self._start_ms, self._end_ms, target_fps=18.0, max_width=480
        )
        self.frames_ready.emit(frames)


class ContradictionCompareDialog(QDialog):
    """Side-by-side comparison modal for a cross-turn factual consistency flag."""

    play_statement_requested = pyqtSignal(object)  # StatementGrade

    def __init__(
        self,
        flag: ConsistencyFlag,
        stmt_a: StatementGrade | None,
        stmt_b: StatementGrade | None,
        local_llm: LocalLlmConfig,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._stmt_a = stmt_a
        self._stmt_b = stmt_b
        self._local_llm = local_llm

        self.setWindowTitle(f"Cross-Turn Consistency Check: {flag.stmt_a_id} ↔ {flag.stmt_b_id}")
        self.resize(740, 360)

        root = QVBoxLayout(self)
        root.setSpacing(10)

        topic = ", ".join(flag.shared_terms) if flag.shared_terms else "factual detail"
        hdr = QLabel(f"{flag.stmt_a_id} ↔ {flag.stmt_b_id}  ·  Shared topic: {topic}")
        hdr.setStyleSheet("color: #F59E0B; font-weight: 700; font-size: 13px;")
        root.addWidget(hdr)

        summary = QLabel(flag.summary)
        summary.setWordWrap(True)
        summary.setStyleSheet("color: #E5E7EB; font-size: 12px;")
        root.addWidget(summary)

        pair = QHBoxLayout()
        for title, st in ((flag.stmt_a_id, stmt_a), (flag.stmt_b_id, stmt_b)):
            box = QGroupBox(
                f"{title} ({st.start_ms / 1000:.1f}s – {st.end_ms / 1000:.1f}s · "
                f"P={st.posterior_d * 100:.1f}%)"
                if st is not None
                else title
            )
            b_lay = QVBoxLayout(box)
            q_lbl = QLabel(f'"{st.text}"' if st is not None else "(statement unavailable)")
            q_lbl.setWordWrap(True)
            q_lbl.setStyleSheet("color: #F3F4F6; font-size: 12px;")
            b_lay.addWidget(q_lbl, stretch=1)
            if st is not None:
                drv = format_top_drivers(st.cue_contributions)
                if drv:
                    d_lbl = QLabel(f"Top drivers: {drv}")
                    d_lbl.setWordWrap(True)
                    d_lbl.setObjectName("Muted")
                    b_lay.addWidget(d_lbl)
                p_btn = QPushButton(f"▶ Play Clip {title}")
                p_btn.setObjectName("CyanBtn")
                p_btn.clicked.connect(lambda _=False, s=st: self.play_statement_requested.emit(s))
                b_lay.addWidget(p_btn)
            pair.addWidget(box)
        root.addLayout(pair, stretch=1)

        # Optional local-LLM Verifiability Approach follow-up prompt
        probe_row = QHBoxLayout()
        self._probe_lbl = QLabel(
            "Suggested clarifying question: Ask for a concrete date, timeline step, or verifiable artifact."
        )
        self._probe_lbl.setWordWrap(True)
        self._probe_lbl.setObjectName("Muted")
        probe_row.addWidget(self._probe_lbl, stretch=1)
        if local_llm.enabled and stmt_b is not None:
            llm_btn = QPushButton("Draft Neutral Follow-Up (Local LLM)")
            llm_btn.clicked.connect(self._on_draft_followup)
            probe_row.addWidget(llm_btn)
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        probe_row.addWidget(close_btn)
        root.addLayout(probe_row)

    def _on_draft_followup(self) -> None:
        if self._stmt_b is None:
            return
        drv = format_top_drivers(self._stmt_b.cue_contributions)
        suggestion = llm_suggest_followup_probe(self._stmt_b, drv, self._local_llm)
        if suggestion:
            self._probe_lbl.setText(f"Local LLM follow-up prompt: \"{suggestion}\"")
        else:
            self._probe_lbl.setText("Local LLM unavailable — use a neutral verifying question.")


class ImportReviewTab(QWidget):
    """Offline recording analyzer with Statement Feed, Contradiction Compare,
    Buffered Synced A/V Playback, Click-to-Scrub, Manual Baseline Window & Dossier Export.
    """

    def __init__(
        self,
        *,
        moderate_thr: float = 0.60,
        strong_thr: float = 0.75,
        local_llm: LocalLlmConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._report: OfflineAuditReport | None = None
        self._worker: _AuditWorker | None = None
        self._buffer_worker: _ClipBufferWorker | None = None
        self._current_statement: StatementGrade | None = None
        self._moderate_thr = moderate_thr
        self._strong_thr = strong_thr
        self._local_llm = local_llm or LocalLlmConfig(enabled=False)

        # Smooth buffered playback state
        self._clip_frames: list[tuple[int, np.ndarray]] = []
        self._play_elapsed = QElapsedTimer()
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(50)  # ~20 Hz smooth UI update
        self._play_timer.timeout.connect(self._on_play_tick)
        self._play_start_ms = 0
        self._play_end_ms = 0
        self._playhead_line: pg.InfiniteLine | None = None
        self._baseline_region: pg.LinearRegionItem | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Top toolbar
        top = QHBoxLayout()
        open_btn = QPushButton("Open Recording (.mp4 / .mkv / .wav / .m4a)")
        open_btn.setObjectName("PrimaryBtn")
        open_btn.clicked.connect(self._on_open_file)
        top.addWidget(open_btn)

        self._whisper_chk = QCheckBox("Transcribe && Segment Statements (Whisper GPU/CPU)")
        self._whisper_chk.setChecked(True)
        top.addWidget(self._whisper_chk)

        self._sens_combo = QComboBox()
        self._sens_presets: list[tuple[str, float, float]] = [
            ("Sensitivity: Balanced (60/75%)", 0.60, 0.75),
            ("Sensitivity: Conservative (65/80%)", 0.65, 0.80),
            ("Sensitivity: Research (40/65%)", 0.40, 0.65),
        ]
        for label, _, _ in self._sens_presets:
            self._sens_combo.addItem(label)
        self._sens_combo.currentIndexChanged.connect(self._on_inline_sensitivity_changed)
        top.addWidget(self._sens_combo)

        self._file_lbl = QLabel("No recording loaded (read-only import · zero raw copies saved)")
        self._file_lbl.setObjectName("Muted")
        top.addWidget(self._file_lbl, stretch=1)

        self._dossier_btn = QPushButton("Export Dossier (HTML / MD)")
        self._dossier_btn.setObjectName("CyanBtn")
        self._dossier_btn.setEnabled(False)
        self._dossier_btn.clicked.connect(self._on_export_dossier)
        top.addWidget(self._dossier_btn)

        self._export_btn = QPushButton("Export Audit JSON")
        self._export_btn.setEnabled(False)
        self._export_btn.clicked.connect(self._on_export_json)
        top.addWidget(self._export_btn)
        root.addLayout(top)

        self._progress = QProgressBar()
        self._progress.setVisible(False)
        root.addWidget(self._progress)

        # Clickable Cross-Turn Contradictions Strip (visible when consistency flags exist)
        self._cons_strip = QWidget()
        self._cons_strip.setVisible(False)
        self._cons_layout = QHBoxLayout(self._cons_strip)
        self._cons_layout.setContentsMargins(0, 0, 0, 0)
        self._cons_layout.setSpacing(6)
        root.addWidget(self._cons_strip)

        # Middle 3-panel workspace: Clip Player | Statement Feed | Deep Statement Analysis
        mid = QHBoxLayout()
        mid.setSpacing(10)

        # Left: Video + Audio Clip Player
        vid_group = QGroupBox("Statement Clip Preview && Synced Playback")
        v_lay = QVBoxLayout(vid_group)
        self._frame_preview = QLabel("Select a statement card to preview or play its A/V clip")
        self._frame_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._frame_preview.setMinimumSize(240, 155)
        self._frame_preview.setStyleSheet(
            "background-color: #0B0D11; border: 1px solid #262C36; border-radius: 6px; color: #9CA3AF;"
        )
        v_lay.addWidget(self._frame_preview)

        play_row = QHBoxLayout()
        self._play_btn = QPushButton("▶ Play Clip (Audio + Video)")
        self._play_btn.setObjectName("CyanBtn")
        self._play_btn.setEnabled(False)
        self._play_btn.clicked.connect(self._on_play_clip)
        self._stop_play_btn = QPushButton("■ Stop")
        self._stop_play_btn.setEnabled(False)
        self._stop_play_btn.clicked.connect(self._stop_playback)
        play_row.addWidget(self._play_btn)
        play_row.addWidget(self._stop_play_btn)
        v_lay.addLayout(play_row)

        self._gauge_d = ArcGaugeWidget("Follow-Up Probe Signal P(D|E)", "#F97316", "Baseline Nominal")
        v_lay.addWidget(self._gauge_d)

        self._drivers_chip = QLabel("Top drivers: select a factual statement")
        self._drivers_chip.setWordWrap(True)
        self._drivers_chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._drivers_chip.setStyleSheet(
            "background-color: #141820; border: 1px solid #262C36; border-radius: 6px; "
            "padding: 4px 8px; color: #CBD5E1; font-size: 11px;"
        )
        v_lay.addWidget(self._drivers_chip)

        self._turn_meta = QLabel("Click any statement card to inspect LLR, p-value, and cue breakdown.")
        self._turn_meta.setWordWrap(True)
        self._turn_meta.setObjectName("Muted")
        v_lay.addWidget(self._turn_meta)
        mid.addWidget(vid_group, stretch=3)

        # Center: Filterable & Searchable Statement Feed Cards
        feed_group = QGroupBox("Statement Feed — Facts vs. Opinions && Questions (BH-FDR)")
        f_lay = QVBoxLayout(feed_group)
        self._fdr_summary = QLabel("Load a recording to segment factual claims vs. opinions and score each clip.")
        self._fdr_summary.setObjectName("Muted")
        f_lay.addWidget(self._fdr_summary)

        self._statement_feed = StatementFeedWidget()
        self._statement_feed.statement_selected.connect(self._on_statement_selected)
        f_lay.addWidget(self._statement_feed, stretch=1)
        mid.addWidget(feed_group, stretch=5)

        # Right: Deep Statement Stats (Log-Odds Waterfall + Per-Cue Z-Score Table)
        stats_group = QGroupBox("Statement Analysis && Cue Breakdown")
        st_lay = QVBoxLayout(stats_group)

        self._waterfall = LogOddsWaterfallPlot()
        self._waterfall.setMinimumHeight(180)
        st_lay.addWidget(self._waterfall, stretch=5)

        self._cue_table = QTableWidget(0, 3)
        self._cue_table.setHorizontalHeaderLabels(["Cue", "Oriented Z", "Log-Odds Δ"])
        if vh := self._cue_table.verticalHeader():
            vh.setVisible(False)
        if hh := self._cue_table.horizontalHeader():
            hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        st_lay.addWidget(self._cue_table, stretch=4)
        mid.addWidget(stats_group, stretch=4)

        root.addLayout(mid, stretch=6)

        # Synchronized Timeline (Click-to-Scrub + Manual Neutral Baseline Window)
        tl_group = QGroupBox(
            "Synchronized Timeline (Click to Scrub · Drag Green Band to Set Neutral Baseline)"
        )
        tl_lay = QVBoxLayout(tl_group)

        tl_bar = QHBoxLayout()
        self._baseline_lbl = QLabel("Neutral Baseline Window: auto")
        self._baseline_lbl.setObjectName("Muted")
        self._rescore_btn = QPushButton("Re-Score with Selected Baseline Window")
        self._rescore_btn.setEnabled(False)
        self._rescore_btn.clicked.connect(self._on_rescore_baseline)
        tl_bar.addWidget(self._baseline_lbl, stretch=1)
        tl_bar.addWidget(self._rescore_btn)
        tl_lay.addLayout(tl_bar)

        self._wf_plot = pg.PlotWidget(title="Audio Envelope")
        self._wf_plot.setMaximumHeight(64)
        self._wf_plot.showGrid(x=True, y=False, alpha=0.15)
        tl_lay.addWidget(self._wf_plot)

        self._post_plot = pg.PlotWidget(
            title="Statement Signal Elevation (%) · Orange=Strong, Amber=Probe, Emerald=Nominal, Slate=Uncertain/Opinion"
        )
        self._post_plot.setMinimumHeight(92)
        self._post_plot.setYRange(0, 100)
        self._post_plot.showGrid(x=True, y=True, alpha=0.2)
        self._post_plot.setLabel("bottom", "Time", units="s")
        self._post_plot.setXLink(self._wf_plot)
        self._post_plot.scene().sigMouseClicked.connect(self._on_timeline_clicked)
        tl_lay.addWidget(self._post_plot)

        root.addWidget(tl_group, stretch=3)

    # ------------------------------------------------------------------
    # External configuration sync (SettingsTab -> ImportReviewTab)
    # ------------------------------------------------------------------

    def set_local_llm_config(self, cfg: LocalLlmConfig) -> None:
        self._local_llm = cfg

    def apply_ui_sensitivity(self, moderate_thr: float, strong_thr: float) -> None:
        """Instantly re-tier all loaded statements without re-running Whisper or DSP."""
        self._moderate_thr = moderate_thr
        self._strong_thr = strong_thr
        # Keep inline combo visually synced without triggering recursion
        for idx, (_, m_v, s_v) in enumerate(self._sens_presets):
            if abs(m_v - moderate_thr) < 0.02 and abs(s_v - strong_thr) < 0.02:
                self._sens_combo.blockSignals(True)
                self._sens_combo.setCurrentIndex(idx)
                self._sens_combo.blockSignals(False)
                break
        if self._report is None:
            return
        retiered = tuple(
            retier_statement_grades(
                self._report.statements,
                moderate_threshold_prob=moderate_thr,
                strong_threshold_prob=strong_thr,
            )
        )
        self._report = dataclasses.replace(self._report, statements=retiered)
        self._render_report(self._report)

    def _on_inline_sensitivity_changed(self, idx: int) -> None:
        if 0 <= idx < len(self._sens_presets):
            _, mod_thr, strong_thr = self._sens_presets[idx]
            self.apply_ui_sensitivity(mod_thr, strong_thr)

    # ------------------------------------------------------------------
    # File Loading & Rendering
    # ------------------------------------------------------------------

    def _on_open_file(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio/Video Recording",
            "",
            "Media Files (*.wav *.mp4 *.mkv *.mov *.webm *.m4a *.flac);;All Files (*)",
        )
        if not path_str:
            return
        self.load_recording(Path(path_str), enable_whisper=self._whisper_chk.isChecked())

    def load_recording(self, path: Path, *, enable_whisper: bool = False) -> None:
        self._stop_playback()
        self._file_lbl.setText(f"Analyzing {path.name} ...")
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._worker = _AuditWorker(
            path,
            enable_whisper=enable_whisper,
            moderate_thr=self._moderate_thr,
            strong_thr=self._strong_thr,
            local_llm=self._local_llm,
        )
        self._worker.finished_report.connect(self._on_report_ready)
        self._worker.failed.connect(self._on_audit_failed)
        self._worker.start()

    def _on_audit_failed(self, msg: str) -> None:
        self._progress.setVisible(False)
        self._file_lbl.setText("Analysis failed.")
        QMessageBox.warning(self, "Offline Audit Error", msg)

    def _on_report_ready(self, report: OfflineAuditReport) -> None:
        self._progress.setVisible(False)
        self._report = report
        self._export_btn.setEnabled(True)
        self._dossier_btn.setEnabled(True)
        self._rescore_btn.setEnabled(bool(report.statement_spans))
        self._render_report(report)

    def _render_report(self, report: OfflineAuditReport) -> None:
        whisper_txt = "Whisper GPU/CPU ON" if report.whisper_available else "VAD Segments"
        self._file_lbl.setText(
            f"{Path(report.source_path).name}  ·  {report.duration_ms / 1000:.1f}s  ·  "
            f"{whisper_txt}  ·  PELT shifts: {len(report.regime_shift_ms)}"
        )

        stmts = report.statements
        n_facts = sum(1 for s in stmts if s.statement_type == StatementType.FACT)
        n_ops = sum(1 for s in stmts if s.statement_type == StatementType.OPINION)
        n_fdr = sum(1 for s in stmts if s.bh_fdr_pass)
        n_cons = len(report.consistency_flags)
        cons_txt = f" · {n_cons} consistency flag(s)" if n_cons > 0 else ""
        self._fdr_summary.setText(
            f"{len(stmts)} statements ({n_facts} Factual Claims, {n_ops} Opinions) · "
            f"{n_fdr} factual claims survived BH-FDR (q = {report.fdr_q:.2f}){cons_txt}"
        )

        # Populate clickable Contradiction Compare pills
        self._rebuild_contradiction_strip(report)

        # Plot audio waveform
        self._wf_plot.clear()
        if report.waveform_preview and report.duration_ms > 0:
            n = len(report.waveform_preview)
            xs = [i * (report.duration_ms / 1000.0) / max(n - 1, 1) for i in range(n)]
            self._wf_plot.plot(xs, list(report.waveform_preview), pen=pg.mkPen("#10B981", width=1.4))

        # Plot color-coded statement bars + draggable neutral baseline band + PELT shifts + playhead
        self._post_plot.clear()
        b0_s = report.baseline_window_ms[0] / 1000.0
        b1_s = max(b0_s + 0.5, report.baseline_window_ms[1] / 1000.0)
        self._baseline_lbl.setText(f"Neutral Baseline Window: {b0_s:.1f}s – {b1_s:.1f}s")
        self._baseline_region = pg.LinearRegionItem(
            values=(b0_s, b1_s),
            brush=pg.mkBrush(16, 185, 129, 40),
            pen=pg.mkPen("#10B981", width=1.5),
            bounds=(0.0, max(1.0, report.duration_ms / 1000.0)),
        )
        self._baseline_region.sigRegionChanged.connect(self._on_baseline_region_dragged)
        self._post_plot.addItem(self._baseline_region)

        for st in stmts:
            x0 = st.start_ms / 1000.0
            width = max(0.2, (st.end_ms - st.start_ms) / 1000.0)
            bar = pg.BarGraphItem(
                x0=x0,
                width=width,
                height=st.posterior_d * 100.0,
                brush=pg.mkBrush(statement_accent_hex(st)),
                pen=pg.mkPen("#0F1115", width=1),
            )
            self._post_plot.addItem(bar)

        for shift_ms in report.regime_shift_ms:
            line = pg.InfiniteLine(
                pos=shift_ms / 1000.0,
                angle=90,
                pen=pg.mkPen("#F59E0B", width=1.8, style=Qt.PenStyle.DashLine),
            )
            self._post_plot.addItem(line)

        self._playhead_line = pg.InfiniteLine(
            pos=0.0, angle=90, pen=pg.mkPen("#F3F4F6", width=1.5)
        )
        self._post_plot.addItem(self._playhead_line)

        self._statement_feed.set_statements(stmts)

    def _rebuild_contradiction_strip(self, report: OfflineAuditReport) -> None:
        while self._cons_layout.count():
            item = self._cons_layout.takeAt(0)
            if item is not None and (w := item.widget()) is not None:
                w.deleteLater()

        if not report.consistency_flags:
            self._cons_strip.setVisible(False)
            return

        lbl = QLabel("Cross-Turn Consistency Flags:")
        lbl.setStyleSheet("color: #F59E0B; font-weight: 700; font-size: 11px;")
        self._cons_layout.addWidget(lbl)

        for fl in report.consistency_flags[:6]:
            btn = QPushButton(f"Compare {fl.stmt_a_id} ↔ {fl.stmt_b_id}")
            btn.setStyleSheet(
                "QPushButton { background-color: rgba(245, 158, 11, 0.16); color: #F59E0B; "
                "border: 1px solid #F59E0B; border-radius: 8px; padding: 3px 10px; font-size: 11px; }"
            )
            btn.clicked.connect(lambda _=False, flag=fl: self._open_contradiction_dialog(flag))
            self._cons_layout.addWidget(btn)
        self._cons_layout.addStretch(1)
        self._cons_strip.setVisible(True)

    def _open_contradiction_dialog(self, flag: ConsistencyFlag) -> None:
        if self._report is None:
            return
        by_id = {s.statement_id: s for s in self._report.statements}
        dlg = ContradictionCompareDialog(
            flag,
            by_id.get(flag.stmt_a_id),
            by_id.get(flag.stmt_b_id),
            self._local_llm,
            parent=self,
        )
        dlg.play_statement_requested.connect(self._play_specific_statement)
        dlg.exec()

    def _play_specific_statement(self, st: StatementGrade) -> None:
        self._on_statement_selected(st)
        self._on_play_clip()

    # ------------------------------------------------------------------
    # Timeline Scrubbing & Manual Baseline Re-Scoring
    # ------------------------------------------------------------------

    def _on_baseline_region_dragged(self) -> None:
        if self._baseline_region is None:
            return
        r0, r1 = self._baseline_region.getRegion()
        self._baseline_lbl.setText(f"Neutral Baseline Window: {r0:.1f}s – {r1:.1f}s (unsaved)")

    def _on_rescore_baseline(self) -> None:
        if self._report is None or self._baseline_region is None:
            return
        r0, r1 = self._baseline_region.getRegion()
        self._report = rescore_report_with_baseline_window(
            self._report,
            int(round(r0 * 1000.0)),
            int(round(r1 * 1000.0)),
            moderate_threshold_prob=self._moderate_thr,
            strong_threshold_prob=self._strong_thr,
        )
        self._render_report(self._report)

    def _on_timeline_clicked(self, event: object) -> None:
        if self._report is None:
            return
        pos = getattr(event, "scenePos", lambda: None)()
        if pos is None:
            return
        vb = self._post_plot.plotItem.vb
        if vb is None or not self._post_plot.sceneBoundingRect().contains(pos):
            return
        data_pt = vb.mapSceneToView(pos)
        t_s = max(0.0, min(float(data_pt.x()), self._report.duration_ms / 1000.0))
        ts_ms = int(round(t_s * 1000.0))
        if self._playhead_line is not None:
            self._playhead_line.setPos(t_s)
        self._show_frame_at(ts_ms)

    # ------------------------------------------------------------------
    # Statement Selection & Smooth Buffered Clip Playback
    # ------------------------------------------------------------------

    def _on_statement_selected(self, st: StatementGrade) -> None:
        self._stop_playback()
        self._current_statement = st
        if self._report is None:
            return

        self._play_btn.setEnabled(True)
        self._gauge_d.set_value(st.posterior_d, st.recommendation_label)
        drivers = format_top_drivers(st.cue_contributions, max_items=3)
        self._drivers_chip.setText(
            f"Top drivers: {drivers}" if drivers else f"Status: {st.recommendation_label}"
        )
        if self._playhead_line is not None:
            self._playhead_line.setPos(st.start_ms / 1000.0)

        self._turn_meta.setText(
            f"{st.statement_id} [{st.statement_type.value.upper()}] "
            f"({st.start_ms / 1000:.1f}s – {st.end_ms / 1000:.1f}s)\n"
            f"Reason: {st.classification_reason or 'Classified segment'}\n"
            f"LLR: {st.llr:+.3f} logits · p-value: {st.tail_p_value:.4f} · "
            f"BH-FDR: {'PASS' if st.bh_fdr_pass else 'NO'}"
        )

        if st.evaluation is not None:
            self._waterfall.update_from_result(st.evaluation)

        contribs = st.cue_contributions
        self._cue_table.setRowCount(len(contribs))
        for row_idx, (cue_name, contrib) in enumerate(contribs.items()):
            z_val = st.oriented_z.get(cue_name)
            self._cue_table.setItem(row_idx, 0, QTableWidgetItem(cue_name))
            self._cue_table.setItem(
                row_idx, 1, QTableWidgetItem(f"{z_val:+.2f}" if z_val is not None else "GATED")
            )
            self._cue_table.setItem(row_idx, 2, QTableWidgetItem(f"{contrib:+.3f}"))

        self._show_frame_at(st.start_ms)

    def _render_rgb_to_preview(self, rgb: np.ndarray) -> None:
        contig = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w, _ = contig.shape
        qimg = QImage(contig.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self._frame_preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self._frame_preview.setPixmap(pix)

    def _show_frame_at(self, ts_ms: int) -> None:
        if self._report is None:
            return
        rgb = read_video_frame_at(self._report.source_path, ts_ms)
        if rgb is not None:
            self._render_rgb_to_preview(rgb)
        else:
            self._frame_preview.setPixmap(QPixmap())
            self._frame_preview.setText("Audio-only recording\n(no video stream)")

    def _on_play_clip(self) -> None:
        st = self._current_statement
        if st is None or self._report is None:
            return
        self._stop_playback()
        self._play_start_ms = st.start_ms
        self._play_end_ms = st.end_ms
        self._clip_frames = []
        self._stop_play_btn.setEnabled(True)

        # Pre-buffer video frames asynchronously so playback runs smoothly at ~18 FPS
        self._buffer_worker = _ClipBufferWorker(self._report.source_path, st.start_ms, st.end_ms)
        self._buffer_worker.frames_ready.connect(self._on_clip_frames_buffered)
        self._buffer_worker.start()

        try:
            audio_slice, sr = extract_audio_clip(
                self._report.source_path, st.start_ms, st.end_ms, target_sr=16000
            )
            if audio_slice.size > 0:
                import sounddevice as sd

                sd.stop()
                sd.play(audio_slice, sr)
        except Exception:
            pass

        self._play_elapsed.restart()
        self._play_timer.start()

    def _on_clip_frames_buffered(self, frames: list[tuple[int, np.ndarray]]) -> None:
        self._clip_frames = frames

    def _on_play_tick(self) -> None:
        cur_ms = self._play_start_ms + int(self._play_elapsed.elapsed())
        if cur_ms > self._play_end_ms:
            self._stop_playback()
            return
        if self._playhead_line is not None:
            self._playhead_line.setPos(cur_ms / 1000.0)
        if self._clip_frames:
            # Display latest buffered frame <= cur_ms
            chosen = self._clip_frames[0][1]
            for f_ts, f_rgb in self._clip_frames:
                if f_ts <= cur_ms:
                    chosen = f_rgb
                else:
                    break
            self._render_rgb_to_preview(chosen)

    def _stop_playback(self) -> None:
        self._play_timer.stop()
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass
        self._stop_play_btn.setEnabled(False)

    # ------------------------------------------------------------------
    # Exports (JSON + Self-Contained HTML / Markdown Dossier)
    # ------------------------------------------------------------------

    def _on_export_json(self) -> None:
        if self._report is None:
            return
        out_str, _ = QFileDialog.getSaveFileName(
            self, "Export Offline Audit JSON", "offline_audit.json", "JSON (*.json)"
        )
        if not out_str:
            return
        Path(out_str).write_text(
            json.dumps(dataclasses.asdict(self._report), indent=2), encoding="utf-8"
        )
        QMessageBox.information(self, "Exported", f"Audit report saved to:\n{out_str}")

    def _on_export_dossier(self) -> None:
        if self._report is None:
            return
        stem = Path(self._report.source_path).stem
        out_str, sel_filter = QFileDialog.getSaveFileName(
            self,
            "Export Session Dossier",
            f"{stem}_dossier.html",
            "HTML Report (*.html);;Markdown Report (*.md)",
        )
        if not out_str:
            return
        out_path = Path(out_str)
        if out_path.suffix.lower() == ".md" or "Markdown" in sel_filter:
            export_offline_report_markdown(self._report, out_path)
        else:
            export_offline_report_html(self._report, out_path)
        QMessageBox.information(self, "Dossier Exported", f"Session dossier saved to:\n{out_path}")
