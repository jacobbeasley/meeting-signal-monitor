"""Always-on-top 4-state Compact Corner Pill overlay."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from msm_engine.core.types import EngineState, TelemetrySnapshot


class CompactPillWindow(QWidget):
    """Slim always-on-top floating pill pinned near the webcam for natural eye contact."""

    probe_clicked = pyqtSignal()
    pause_clicked = pyqtSignal()
    expand_clicked = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Meeting Signal Monitor — Compact")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setFixedHeight(54)
        self.setMinimumWidth(520)
        self._drag_offset = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(12)

        self._status_lbl = QLabel("BASELINE CLEAR")
        self._status_lbl.setStyleSheet("background: transparent; font-weight: 700; color: #10B981;")
        layout.addWidget(self._status_lbl)

        self._scores_lbl = QLabel("Probe: 25%  |  Script: 30%")
        self._scores_lbl.setStyleSheet(
            "background: transparent; font-family: Consolas, monospace; color: #F3F4F6;"
        )
        layout.addWidget(self._scores_lbl)

        layout.addStretch(1)

        self._probe_btn = QPushButton("[Q] Probe")
        self._probe_btn.setObjectName("ProbeBtn")
        self._probe_btn.clicked.connect(self.probe_clicked.emit)
        layout.addWidget(self._probe_btn)

        self._pause_btn = QPushButton("Pause")
        self._pause_btn.clicked.connect(self.pause_clicked.emit)
        layout.addWidget(self._pause_btn)

        self._expand_btn = QPushButton("Expand")
        self._expand_btn.clicked.connect(self.expand_clicked.emit)
        layout.addWidget(self._expand_btn)

        self._apply_state_style("#10B981")

    def _apply_state_style(self, border_hex: str) -> None:
        self.setStyleSheet(
            f"CompactPillWindow {{ background-color: #181C23; border: 1px solid #262C36; "
            f"border-left: 4px solid {border_hex}; border-radius: 10px; }}"
        )

    def update_snapshot(self, snap: TelemetrySnapshot) -> None:
        self._scores_lbl.setText(
            f"Probe: {snap.posterior_d * 100:4.0f}%  |  Script: {snap.posterior_r * 100:4.0f}%"
        )
        if snap.top_drivers_text:
            self.setToolTip(f"{snap.recommendation_label}\nTop drivers: {snap.top_drivers_text}")
        else:
            self.setToolTip(snap.recommendation_label)
        if snap.state == EngineState.CALIBRATING:
            pct = int(round(snap.calibration_progress * 100))
            self._status_lbl.setText(f"CALIBRATING ({pct}%)")
            self._status_lbl.setStyleSheet("background: transparent; font-weight: 700; color: #10B981;")
            self._apply_state_style("#10B981")
        elif snap.recommendation_label == "High Script-Read Pattern":
            self._status_lbl.setText("SCRIPT-READ PATTERN")
            self._status_lbl.setStyleSheet("background: transparent; font-weight: 700; color: #06B6D4;")
            self._apply_state_style("#06B6D4")
        elif snap.recommendation_label in (
            "Strong Elevated Signal",
            "Elevated Combined Integrity Signal",
        ):
            self._status_lbl.setText("STRONG SIGNAL")
            self._status_lbl.setStyleSheet("background: transparent; font-weight: 700; color: #F97316;")
            self._apply_state_style("#F97316")
        elif snap.recommendation_label == "Follow-Up Probe Suggested":
            self._status_lbl.setText("FOLLOW-UP PROBE")
            self._status_lbl.setStyleSheet("background: transparent; font-weight: 700; color: #F59E0B;")
            self._apply_state_style("#F59E0B")
        elif snap.recommendation_label == "Uncertain / Insufficient Signal":
            self._status_lbl.setText("UNCERTAIN / LOW SIGNAL")
            self._status_lbl.setStyleSheet("background: transparent; font-weight: 700; color: #94A3B8;")
            self._apply_state_style("#94A3B8")
        else:
            self._status_lbl.setText("BASELINE CLEAR")
            self._status_lbl.setStyleSheet("background: transparent; font-weight: 700; color: #10B981;")
            self._apply_state_style("#10B981")

    def mousePressEvent(self, event: object) -> None:
        if event.button() == Qt.MouseButton.LeftButton:  # type: ignore[attr-defined]
            self._drag_offset = (
                event.globalPosition().toPoint() - self.frameGeometry().topLeft()  # type: ignore[attr-defined]
            )

    def mouseMoveEvent(self, event: object) -> None:
        if self._drag_offset is not None:
            self.move(event.globalPosition().toPoint() - self._drag_offset)  # type: ignore[attr-defined]

    def mouseReleaseEvent(self, event: object) -> None:
        self._drag_offset = None
