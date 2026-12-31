"""Reusable pyqtgraph charts, semicircular gauges, ROC overlay, and log-odds waterfall."""

from __future__ import annotations

from collections import deque

import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from msm_engine.scoring.bayesian_model import EvaluationResult

pg.setConfigOptions(antialias=True, background="#12151B", foreground="#9CA3AF")


class ArcGaugeWidget(QWidget):
    """Crisp semicircular arc gauge with tabular percentage numerals."""

    def __init__(
        self,
        title: str,
        accent_hex: str = "#F97316",
        subtitle: str = "Baseline Nominal",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._title = title
        self._accent = QColor(accent_hex)
        self._subtitle = subtitle
        self._value = 0.0  # [0, 1]
        self.setMinimumSize(170, 128)

    def set_value(self, prob: float, subtitle: str | None = None) -> None:
        self._value = max(0.0, min(1.0, float(prob)))
        if subtitle is not None:
            self._subtitle = subtitle
        self.update()

    def paintEvent(self, event: object) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        # Card background
        p.setPen(QPen(QColor("#262C36"), 1))
        p.setBrush(QColor("#181C23"))
        p.drawRoundedRect(1, 1, w - 2, h - 2, 8, 8)

        # Title
        p.setPen(QColor("#9CA3AF"))
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.DemiBold))
        p.drawText(QRectF(8, 6, w - 16, 18), Qt.AlignmentFlag.AlignCenter, self._title)

        # Arc geometry
        arc_size = min(w - 36, (h - 46) * 2)
        arc_rect = QRectF((w - arc_size) / 2.0, 28, arc_size, arc_size)

        track_pen = QPen(QColor("#262C36"), 10, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(track_pen)
        p.drawArc(arc_rect, 0, 180 * 16)

        val_pen = QPen(self._accent, 10, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        p.setPen(val_pen)
        span = int(round(-180.0 * self._value * 16))
        p.drawArc(arc_rect, 180 * 16, span)

        # Tabular value readout
        p.setPen(QColor("#F3F4F6"))
        p.setFont(QFont("Consolas", 18, QFont.Weight.Bold))
        p.drawText(
            QRectF(8, h - 54, w - 16, 28),
            Qt.AlignmentFlag.AlignCenter,
            f"{self._value * 100:4.1f}%",
        )

        # Subtitle
        p.setPen(self._accent)
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        p.drawText(
            QRectF(8, h - 24, w - 16, 18),
            Qt.AlignmentFlag.AlignCenter,
            self._subtitle,
        )
        p.end()


class DualPosteriorPlot(QWidget):
    """Fixed 0-100% rolling dual-posterior chart for P(D|E) (orange) and P(R|s) (cyan)."""

    def __init__(self, max_points: int = 240, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._xs: deque[float] = deque(maxlen=max_points)
        self._pd: deque[float] = deque(maxlen=max_points)
        self._pr: deque[float] = deque(maxlen=max_points)
        self._t0: float | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot = pg.PlotWidget(title="Live Posterior Trajectories (0-100%)")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setYRange(0, 100, padding=0.02)
        self.plot.setLabel("left", "Posterior", units="%")
        self.plot.setLabel("bottom", "Elapsed", units="s")
        self.plot.addLegend(offset=(10, 10))

        self._curve_d = self.plot.plot(
            pen=pg.mkPen("#F97316", width=2.2), name="Cognitive/Probe P(D|E)"
        )
        self._curve_r = self.plot.plot(
            pen=pg.mkPen("#06B6D4", width=2.0), name="Script-Read P(R|s)"
        )
        self._thresh_line = pg.InfiniteLine(
            pos=33.3,
            angle=0,
            pen=pg.mkPen("#F97316", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._thresh_line)
        layout.addWidget(self.plot)

    def set_threshold_pct(self, pct: float) -> None:
        self._thresh_line.setPos(pct)

    def append_point(self, timestamp_ms: int, posterior_d: float, posterior_r: float) -> None:
        t_s = timestamp_ms / 1000.0
        if self._t0 is None:
            self._t0 = t_s
        self._xs.append(max(0.0, t_s - self._t0))
        self._pd.append(posterior_d * 100.0)
        self._pr.append(posterior_r * 100.0)
        self._curve_d.setData(list(self._xs), list(self._pd))
        self._curve_r.setData(list(self._xs), list(self._pr))

    def clear_series(self) -> None:
        self._xs.clear()
        self._pd.clear()
        self._pr.clear()
        self._t0 = None
        self._curve_d.setData([], [])
        self._curve_r.setData([], [])


class SparklinePlot(QWidget):
    """Compact rolling sparkline for individual raw/oriented signals."""

    def __init__(
        self,
        title: str,
        color_hex: str = "#10B981",
        max_points: int = 120,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._vals: deque[float] = deque(maxlen=max_points)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget(title=title)
        self.plot.setMinimumHeight(88)
        self.plot.setMaximumHeight(115)
        self.plot.showGrid(x=False, y=True, alpha=0.15)
        self.plot.hideAxis("bottom")
        self._curve = self.plot.plot(pen=pg.mkPen(color_hex, width=1.8))
        layout.addWidget(self.plot)

    def append(self, value: float | None) -> None:
        if value is None:
            return
        self._vals.append(float(value))
        self._curve.setData(list(range(len(self._vals))), list(self._vals))


class RocOverlayPlot(QWidget):
    """ROC curve overlay comparing dashed Naive Bayes vs. solid Shrunk R_LW."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot = pg.PlotWidget(title="ROC Curve: Naive Bayes vs. Shrunk R_LW")
        self.plot.setXRange(0, 1, padding=0.02)
        self.plot.setYRange(0, 1, padding=0.02)
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setLabel("left", "Sensitivity (Hit Rate)")
        self.plot.setLabel("bottom", "False Alarm Rate")
        self.plot.addLegend(offset=(-10, -10))

        # Chance diagonal
        self.plot.plot([0, 1], [0, 1], pen=pg.mkPen("#374151", style=Qt.PenStyle.DotLine))
        self._naive_curve = self.plot.plot(
            pen=pg.mkPen("#9CA3AF", width=1.8, style=Qt.PenStyle.DashLine),
            name="Naive Bayes (uncorrected)",
        )
        self._multi_curve = self.plot.plot(
            pen=pg.mkPen("#F97316", width=2.4),
            name="Shrunk R_LW (corrected)",
        )
        self._op_point = self.plot.plot(
            pen=None,
            symbol="o",
            symbolSize=10,
            symbolBrush="#10B981",
            symbolPen="#F3F4F6",
            name="Operating Point (LR*)",
        )
        layout.addWidget(self.plot)

    def update_curves(
        self,
        naive_pts: list[tuple[float, float]],
        multi_pts: list[tuple[float, float]],
        op_fa: float,
        op_sens: float,
    ) -> None:
        self._naive_curve.setData([p[0] for p in naive_pts], [p[1] for p in naive_pts])
        self._multi_curve.setData([p[0] for p in multi_pts], [p[1] for p in multi_pts])
        self._op_point.setData([op_fa], [op_sens])


class LogOddsWaterfallPlot(QWidget):
    """Exact horizontal signed log-odds breakdown rendered directly from EvaluationResult."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget(title="Log-Odds Decomposition (Exact Logits)")
        self.plot.showGrid(x=True, y=False, alpha=0.2)
        self.plot.setLabel("bottom", "Log-Odds Contribution (logits)")
        self._zero_line = pg.InfiniteLine(pos=0.0, angle=90, pen=pg.mkPen("#6B7280", width=1))
        self.plot.addItem(self._zero_line)
        layout.addWidget(self.plot)

    def update_from_result(self, res: EvaluationResult) -> None:
        self.plot.clear()
        self.plot.addItem(self._zero_line)

        items: list[tuple[str, float, str]] = [
            (f"Prior ({res.prior_d:.0%})", res.prior_logit, "#64748B"),
        ]
        for cue_name, val in res.cue_contributions.items():
            color = "#F97316" if val >= 0.0 else "#10B981"
            items.append((cue_name, val, color))
        items.append(("Corr. Discount", res.correlation_discount, "#06B6D4"))
        items.append((f"Net ({res.posterior_d:.1%})", res.total_logit, "#F59E0B"))

        y_ticks = []
        for idx, (label, val, color) in enumerate(items):
            y = float(len(items) - 1 - idx)
            y_ticks.append((y, label))
            bar = pg.BarGraphItem(
                x0=min(0.0, val),
                y=y,
                height=0.62,
                width=abs(val),
                brush=pg.mkBrush(color),
                pen=pg.mkPen(None),
            )
            self.plot.addItem(bar)

        self.plot.getAxis("left").setTicks([y_ticks])


class CorrelationHeatmapWidget(QWidget):
    """Compact live Ledoit-Wolf R_LW correlation matrix heatmap for the Inspector Drawer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._labels: tuple[str, ...] = ()
        self._matrix: list[list[float]] = []
        self._alpha: float = 1.0
        self._identity_fb: bool = True
        self.setMinimumSize(190, 180)

    def update_matrix(
        self,
        cue_names: tuple[str, ...],
        corr_matrix: object,
        *,
        shrinkage_alpha: float = 1.0,
        used_identity_fallback: bool = True,
    ) -> None:
        self._labels = tuple(n[:6] for n in cue_names)
        self._matrix = [[float(v) for v in row] for row in corr_matrix]  # type: ignore[attr-defined]
        self._alpha = float(shrinkage_alpha)
        self._identity_fb = bool(used_identity_fallback)
        self.update()

    def paintEvent(self, event: object) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()

        p.setPen(QPen(QColor("#262C36"), 1))
        p.setBrush(QColor("#12151B"))
        p.drawRoundedRect(1, 1, w - 2, h - 2, 6, 6)

        mode_txt = "Identity FB" if self._identity_fb else f"LW α={self._alpha:.2f}"
        p.setPen(QColor("#9CA3AF"))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        p.drawText(
            QRectF(6, 4, w - 12, 16),
            Qt.AlignmentFlag.AlignCenter,
            f"Shrunk R̂_LW ({mode_txt})",
        )

        n = len(self._matrix)
        if n == 0:
            p.drawText(
                QRectF(6, 24, w - 12, h - 30),
                Qt.AlignmentFlag.AlignCenter,
                "Calibrate to view R̂_LW",
            )
            p.end()
            return

        left_pad = 42
        top_pad = 24
        grid_size = min(w - left_pad - 8, h - top_pad - 8)
        cell = max(8.0, grid_size / float(n))

        p.setFont(QFont("Consolas", 7))
        for i in range(n):
            # Row label
            p.setPen(QColor("#9CA3AF"))
            lbl = self._labels[i] if i < len(self._labels) else f"c{i}"
            p.drawText(
                QRectF(4, top_pad + i * cell, left_pad - 6, cell),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                lbl,
            )
            for j in range(n):
                val = max(-1.0, min(1.0, self._matrix[i][j]))
                if val >= 0.0:
                    col = QColor(249, 115, 22, int(40 + 185 * val))
                else:
                    col = QColor(6, 182, 212, int(40 + 185 * abs(val)))
                rect = QRectF(left_pad + j * cell, top_pad + i * cell, cell - 1, cell - 1)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(col)
                p.drawRect(rect)
                if cell >= 28:
                    p.setPen(QColor("#F3F4F6"))
                    p.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{val:.1f}")
        p.end()
