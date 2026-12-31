"""Translucent drag-to-select Screen ROI picker with live W x H px readout."""

from __future__ import annotations

from PyQt6.QtCore import QPoint, QRect, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen
from PyQt6.QtWidgets import QWidget

from msm_engine.core.types import RoiRect


class RegionPickerOverlay(QWidget):
    """Full-screen translucent overlay for dragging a bounding box over a participant tile."""

    roi_selected = pyqtSignal(object)  # RoiRect

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.virtualGeometry())

        self._origin: QPoint | None = None
        self._current: QPoint | None = None

    def mousePressEvent(self, event: object) -> None:
        self._origin = event.pos()  # type: ignore[attr-defined]
        self._current = self._origin
        self.update()

    def mouseMoveEvent(self, event: object) -> None:
        self._current = event.pos()  # type: ignore[attr-defined]
        self.update()

    def mouseReleaseEvent(self, event: object) -> None:
        self._current = event.pos()  # type: ignore[attr-defined]
        if self._origin is not None and self._current is not None:
            rect = QRect(self._origin, self._current).normalized()
            if rect.width() >= 40 and rect.height() >= 40:
                tl = self.mapToGlobal(rect.topLeft())
                self.roi_selected.emit(
                    RoiRect(x=tl.x(), y=tl.y(), width=rect.width(), height=rect.height())
                )
        self.close()

    def keyPressEvent(self, event: object) -> None:
        if event.key() == Qt.Key.Key_Escape:  # type: ignore[attr-defined]
            self.close()

    def paintEvent(self, event: object) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(15, 17, 21, 130))

        # Top consent & instruction banner
        p.setPen(QColor("#10B981"))
        p.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        p.drawText(
            self.rect().adjusted(0, 24, 0, 0),
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter,
            "Drag over participant video tile (Esc to cancel)  ·  Capture Active · Zero Raw A/V Saved",
        )

        if self._origin is not None and self._current is not None:
            rect = QRect(self._origin, self._current).normalized()
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            p.fillRect(rect, Qt.GlobalColor.transparent)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            p.setPen(QPen(QColor("#06B6D4"), 2))
            p.drawRect(rect)

            label = f"{rect.width()} x {rect.height()} px (scaled <= 640 px)"
            p.setPen(QColor("#F3F4F6"))
            p.setFont(QFont("Consolas", 10, QFont.Weight.Bold))
            p.drawText(rect.left() + 6, max(20, rect.top() - 8), label)
        p.end()
