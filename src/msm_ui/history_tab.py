"""Session History Browser & CSV/JSON Dossier Exporter."""

from __future__ import annotations

from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from msm_engine.controller import EngineController
from msm_engine.storage.session_db import SessionSummary


class HistoryTab(QWidget):
    """Browse past sessions from EngineController and export CSV/JSON dossiers."""

    def __init__(self, controller: EngineController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._sessions: list[SessionSummary] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        bar = QHBoxLayout()
        title = QLabel("Recorded Telemetry Sessions (Numeric Telemetry Only — Zero Raw A/V)")
        title.setStyleSheet("font-weight: 700; font-size: 13px;")
        bar.addWidget(title)
        bar.addStretch(1)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh)
        csv_btn = QPushButton("Export CSV")
        csv_btn.clicked.connect(self._export_csv)
        json_btn = QPushButton("Export JSON")
        json_btn.setObjectName("PrimaryBtn")
        json_btn.clicked.connect(self._export_json)
        md_btn = QPushButton("Export Dossier (.md)")
        md_btn.clicked.connect(self._export_markdown)
        del_btn = QPushButton("Delete Selected")
        del_btn.clicked.connect(self._delete_selected)

        for b in (refresh_btn, csv_btn, json_btn, md_btn, del_btn):
            bar.addWidget(b)
        root.addLayout(bar)

        self._table = QTableWidget(0, 7)
        self._table.setHorizontalHeaderLabels(
            ["Session ID", "Mode", "Preset", "Started (UTC)", "Frames", "Probes", "Events"]
        )
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        if vh := self._table.verticalHeader():
            vh.setVisible(False)
        root.addWidget(self._table, stretch=1)

        self.refresh()

    def refresh(self) -> None:
        self._sessions = self._controller.list_sessions()
        self._table.setRowCount(len(self._sessions))
        for row, s in enumerate(self._sessions):
            self._table.setItem(row, 0, QTableWidgetItem(s.session_id))
            self._table.setItem(row, 1, QTableWidgetItem(s.mode))
            self._table.setItem(row, 2, QTableWidgetItem(s.preset_name))
            self._table.setItem(row, 3, QTableWidgetItem(s.started_at_iso[:19]))
            self._table.setItem(row, 4, QTableWidgetItem(str(s.frame_count)))
            self._table.setItem(row, 5, QTableWidgetItem(str(s.probe_count)))
            self._table.setItem(row, 6, QTableWidgetItem(str(s.event_count)))
        self._table.resizeColumnsToContents()

    def _selected_session_id(self) -> str | None:
        row = self._table.currentRow()
        if 0 <= row < len(self._sessions):
            return self._sessions[row].session_id
        return None

    def _export_csv(self) -> None:
        sid = self._selected_session_id()
        if sid is None:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Export Session CSV", f"{sid}.csv", "CSV (*.csv)")
        if out:
            self._controller.export_session_csv(sid, out)
            QMessageBox.information(self, "Exported", f"CSV exported to:\n{out}")

    def _export_json(self) -> None:
        sid = self._selected_session_id()
        if sid is None:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Export Session JSON", f"{sid}.json", "JSON (*.json)")
        if out:
            self._controller.export_session_json(sid, out)
            QMessageBox.information(self, "Exported", f"JSON exported to:\n{out}")

    def _export_markdown(self) -> None:
        sid = self._selected_session_id()
        if sid is None:
            return
        out, _ = QFileDialog.getSaveFileName(
            self, "Export Session Dossier (Markdown)", f"{sid}_dossier.md", "Markdown (*.md)"
        )
        if out:
            self._controller.export_session_markdown(sid, out)
            QMessageBox.information(self, "Exported", f"Markdown dossier exported to:\n{out}")

    def _delete_selected(self) -> None:
        sid = self._selected_session_id()
        if sid is None:
            return
        self._controller.delete_session(sid)
        self.refresh()
