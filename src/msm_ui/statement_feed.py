"""Reusable filterable card-based Statement Feed widget for Offline & Live views."""

from __future__ import annotations

from collections.abc import Sequence

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from msm_engine.scoring.bayesian_model import format_top_drivers
from msm_engine.scoring.statement_analyzer import StatementGrade, StatementType


def statement_accent_hex(st: StatementGrade) -> str:
    """Return semantic accent color hex for a graded statement."""
    if st.statement_type in (
        StatementType.OPINION,
        StatementType.QUESTION,
        StatementType.FILLER,
    ):
        return "#64748B"
    if st.recommendation_label == "High Script-Read Pattern":
        return "#06B6D4"
    if st.recommendation_label in (
        "Strong Elevated Signal",
        "Elevated Combined Integrity Signal",
    ):
        return "#F97316"
    if st.recommendation_label == "Follow-Up Probe Suggested":
        return "#F59E0B"
    if st.recommendation_label == "Uncertain / Insufficient Signal":
        return "#94A3B8"
    return "#10B981"


class StatementCard(QFrame):
    """Clickable dark-themed card displaying a single timestamped statement and its signal grade."""

    clicked = pyqtSignal(object)  # StatementGrade
    replay_clicked = pyqtSignal(object)  # StatementGrade

    def __init__(
        self,
        grade: StatementGrade,
        *,
        show_replay: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.grade = grade
        self._accent = statement_accent_hex(grade)
        self._selected = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(4)

        # Header row: ID + Type pill + Timestamp + FDR + Optional Replay + Signal %
        hdr = QHBoxLayout()
        hdr.setSpacing(6)

        type_lbl = QLabel(f"{grade.statement_id} · {grade.statement_type.value.upper()}")
        type_lbl.setStyleSheet(
            f"background: transparent; color: {self._accent}; font-weight: 700; font-size: 11px;"
        )
        hdr.addWidget(type_lbl)

        ts_lbl = QLabel(f"{grade.start_ms / 1000:.1f}s – {grade.end_ms / 1000:.1f}s")
        ts_lbl.setStyleSheet(
            "background: transparent; color: #9CA3AF; font-family: Consolas, monospace; font-size: 11px;"
        )
        hdr.addWidget(ts_lbl)

        if grade.bh_fdr_pass:
            fdr_lbl = QLabel("BH-FDR ✓")
            fdr_lbl.setStyleSheet(
                "background-color: rgba(249, 115, 22, 0.18); color: #F97316; "
                "border: 1px solid #F97316; border-radius: 6px; padding: 1px 6px; "
                "font-size: 10px; font-weight: 700;"
            )
            hdr.addWidget(fdr_lbl)

        hdr.addStretch(1)

        if show_replay:
            rep_btn = QPushButton("▶ Replay")
            rep_btn.setStyleSheet(
                "QPushButton { padding: 1px 7px; font-size: 10px; border-radius: 5px; "
                "background-color: #1F2633; border: 1px solid #06B6D4; color: #06B6D4; }"
            )
            rep_btn.clicked.connect(lambda: self.replay_clicked.emit(self.grade))
            hdr.addWidget(rep_btn)

        sig_lbl = QLabel(f"{grade.posterior_d * 100:4.1f}%")
        sig_lbl.setStyleSheet(
            f"background: transparent; color: {self._accent}; font-family: Consolas, monospace; "
            f"font-weight: 700; font-size: 12px;"
        )
        hdr.addWidget(sig_lbl)
        lay.addLayout(hdr)

        # Quote body
        quote_lbl = QLabel(f'"{grade.text}"')
        quote_lbl.setWordWrap(True)
        quote_lbl.setStyleSheet("background: transparent; color: #F3F4F6; font-size: 12px;")
        lay.addWidget(quote_lbl)

        # Plain-English "Why did it trigger?" driver chip on elevated factual cards
        drivers = format_top_drivers(grade.cue_contributions, max_items=3)
        if drivers and grade.statement_type == StatementType.FACT and grade.recommendation_label in (
            "Follow-Up Probe Suggested",
            "Strong Elevated Signal",
            "Elevated Combined Integrity Signal",
        ):
            drv_lbl = QLabel(f"Top drivers: {drivers}")
            drv_lbl.setWordWrap(True)
            drv_lbl.setStyleSheet(
                f"background-color: rgba(245, 158, 11, 0.10); color: {self._accent}; "
                "border-radius: 4px; padding: 2px 6px; font-size: 10px;"
            )
            lay.addWidget(drv_lbl)

        # Footer rationale
        reason_part = f" · {grade.classification_reason}" if grade.classification_reason else ""
        foot = QLabel(f"{grade.recommendation_label}{reason_part}")
        foot.setWordWrap(True)
        foot.setStyleSheet("background: transparent; color: #9CA3AF; font-size: 10px;")
        lay.addWidget(foot)

        self._apply_style()

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self._apply_style()

    def _apply_style(self) -> None:
        bg = "#222834" if self._selected else "#141820"
        border = self._accent if self._selected else "#262C36"
        self.setStyleSheet(
            f"StatementCard {{ background-color: {bg}; border: 1px solid {border}; "
            f"border-left: 4px solid {self._accent}; border-radius: 7px; }}"
        )

    def mousePressEvent(self, event: object) -> None:
        self.clicked.emit(self.grade)


class StatementFeedWidget(QWidget):
    """Scrollable statement card feed with search, sort, filter pills & optional audio replay."""

    statement_selected = pyqtSignal(object)  # StatementGrade
    statement_replay_requested = pyqtSignal(object)  # StatementGrade

    def __init__(
        self,
        *,
        compact: bool = False,
        show_replay: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._statements: list[StatementGrade] = []
        self._cards: list[StatementCard] = []
        self._active_filter = "all"
        self._search_query = ""
        self._sort_mode = "chrono"
        self._selected_id: str | None = None
        self._show_replay = show_replay

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Search + Sort bar
        tools = QHBoxLayout()
        tools.setSpacing(6)
        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("Search quotes...")
        self._search_edit.textChanged.connect(self._on_search_changed)
        tools.addWidget(self._search_edit, stretch=1)

        self._sort_combo = QComboBox()
        self._sort_combo.addItem("Chronological", "chrono")
        self._sort_combo.addItem("Highest Signal", "signal")
        self._sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        tools.addWidget(self._sort_combo)
        root.addLayout(tools)

        # Filter pill bar
        pills = QHBoxLayout()
        pills.setSpacing(4)
        self._filter_btns: dict[str, QPushButton] = {}
        filter_defs = (
            [("all", "All"), ("fact", "Facts"), ("flagged", "Probe-Flagged")]
            if compact
            else [
                ("all", "All"),
                ("fact", "Facts"),
                ("flagged", "Probe-Flagged"),
                ("opinion", "Opinions"),
                ("question", "Questions"),
            ]
        )
        for key, label in filter_defs:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(key == "all")
            btn.setStyleSheet(
                "QPushButton { padding: 3px 8px; font-size: 11px; border-radius: 10px; } "
                "QPushButton:checked { background-color: #222834; border-color: #06B6D4; color: #06B6D4; }"
            )
            btn.clicked.connect(lambda _chk, k=key: self.set_filter(k))
            self._filter_btns[key] = btn
            pills.addWidget(btn)
        pills.addStretch(1)
        root.addLayout(pills)

        # Scrollable cards container
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._container = QWidget()
        self._cards_layout = QVBoxLayout(self._container)
        self._cards_layout.setContentsMargins(2, 2, 4, 2)
        self._cards_layout.setSpacing(6)
        self._cards_layout.addStretch(1)
        self._scroll.setWidget(self._container)
        root.addWidget(self._scroll, stretch=1)

    @property
    def visible_count(self) -> int:
        return len(self._cards)

    @property
    def total_count(self) -> int:
        return len(self._statements)

    def set_statements(self, statements: Sequence[StatementGrade]) -> None:
        self._statements = list(statements)
        self._update_pill_counts()
        self._rebuild_cards()
        if self._cards:
            self._select_card(self._cards[0].grade)

    def append_statement(self, grade: StatementGrade) -> None:
        self._statements.insert(0, grade)
        self._update_pill_counts()
        self._rebuild_cards()

    def clear(self) -> None:
        self._statements.clear()
        self._selected_id = None
        self._update_pill_counts()
        self._rebuild_cards()

    def set_filter(self, filter_key: str) -> None:
        self._active_filter = filter_key
        for k, btn in self._filter_btns.items():
            btn.setChecked(k == filter_key)
        self._rebuild_cards()

    def _on_search_changed(self, text: str) -> None:
        self._search_query = text.strip().lower()
        self._rebuild_cards()

    def _on_sort_changed(self, idx: int) -> None:
        data = self._sort_combo.itemData(idx)
        self._sort_mode = str(data) if data else "chrono"
        self._rebuild_cards()

    def _matches_filter(self, st: StatementGrade) -> bool:
        if self._search_query and (
            self._search_query not in st.text.lower()
            and self._search_query not in st.statement_id.lower()
        ):
            return False
        if self._active_filter == "all":
            return True
        if self._active_filter == "fact":
            return st.statement_type == StatementType.FACT
        if self._active_filter == "flagged":
            return st.statement_type == StatementType.FACT and st.recommendation_label in (
                "Follow-Up Probe Suggested",
                "Strong Elevated Signal",
                "High Script-Read Pattern",
                "Elevated Combined Integrity Signal",
            )
        if self._active_filter == "opinion":
            return st.statement_type == StatementType.OPINION
        if self._active_filter == "question":
            return st.statement_type == StatementType.QUESTION
        return True

    def _update_pill_counts(self) -> None:
        counts = {
            "all": len(self._statements),
            "fact": sum(1 for s in self._statements if s.statement_type == StatementType.FACT),
            "flagged": sum(
                1
                for s in self._statements
                if s.statement_type == StatementType.FACT
                and s.recommendation_label
                in (
                    "Follow-Up Probe Suggested",
                    "Strong Elevated Signal",
                    "High Script-Read Pattern",
                    "Elevated Combined Integrity Signal",
                )
            ),
            "opinion": sum(1 for s in self._statements if s.statement_type == StatementType.OPINION),
            "question": sum(
                1 for s in self._statements if s.statement_type == StatementType.QUESTION
            ),
        }
        labels = {
            "all": "All",
            "fact": "Facts",
            "flagged": "Probe-Flagged",
            "opinion": "Opinions",
            "question": "Questions",
        }
        for key, btn in self._filter_btns.items():
            btn.setText(f"{labels[key]} ({counts[key]})")

    def _rebuild_cards(self) -> None:
        while self._cards_layout.count() > 1:
            item = self._cards_layout.takeAt(0)
            if item is not None and (w := item.widget()) is not None:
                w.deleteLater()
        self._cards.clear()

        filtered = [st for st in self._statements if self._matches_filter(st)]
        if self._sort_mode == "signal":
            filtered.sort(key=lambda s: s.posterior_d, reverse=True)

        for st in filtered:
            card = StatementCard(st, show_replay=self._show_replay)
            card.set_selected(st.statement_id == self._selected_id)
            card.clicked.connect(self._select_card)
            if self._show_replay:
                card.replay_clicked.connect(self.statement_replay_requested.emit)
            self._cards_layout.insertWidget(len(self._cards), card)
            self._cards.append(card)

    def _select_card(self, grade: StatementGrade) -> None:
        self._selected_id = grade.statement_id
        for card in self._cards:
            card.set_selected(card.grade.statement_id == grade.statement_id)
        self.statement_selected.emit(grade)
