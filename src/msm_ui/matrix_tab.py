"""Interactive Bayesian Matrix, Hyperparameter Explorer, ROC Overlay & Log-Odds Waterfall."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    DEFAULT_SCRIPT_CUES,
    EXCLUDED_CUES,
    MODE_PRESETS,
    ChainedBayesianCalculator,
    CueSpec,
    TurnObservation,
    make_equicorrelated_matrix,
)
from msm_ui.plots import LogOddsWaterfallPlot, RocOverlayPlot


class BayesianMatrixTab(QWidget):
    """Interactive math sandbox comparing Naive Bayes vs. Shrunk R_LW across presets."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cue_checks: dict[str, QCheckBox] = {}
        self._cue_attens: dict[str, QDoubleSpinBox] = {}

        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        root.addWidget(self._build_left_controls(), stretch=3)
        root.addWidget(self._build_center_matrix(), stretch=4)
        root.addWidget(self._build_right_plots(), stretch=5)

        self._recompute()

    def _build_left_controls(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)

        params = QGroupBox("Model Hyperparameters")
        grid = QGridLayout(params)

        grid.addWidget(QLabel("Prior π:"), 0, 0)
        self._prior_spin = QDoubleSpinBox()
        self._prior_spin.setRange(0.01, 0.95)
        self._prior_spin.setSingleStep(0.05)
        self._prior_spin.setValue(0.25)
        self._prior_spin.valueChanged.connect(self._recompute)
        grid.addWidget(self._prior_spin, 0, 1)

        grid.addWidget(QLabel("Chained Probes K:"), 1, 0)
        self._k_spin = QSpinBox()
        self._k_spin.setRange(1, 10)
        self._k_spin.setValue(3)
        self._k_spin.valueChanged.connect(self._recompute)
        grid.addWidget(self._k_spin, 1, 1)

        grid.addWidget(QLabel("Mean Correlation r̄:"), 2, 0)
        self._r_slider = QSlider(Qt.Orientation.Horizontal)
        self._r_slider.setRange(0, 80)
        self._r_slider.setValue(30)
        self._r_slider.valueChanged.connect(self._recompute)
        self._r_lbl = QLabel("0.30")
        r_row = QHBoxLayout()
        r_row.addWidget(self._r_slider)
        r_row.addWidget(self._r_lbl)
        grid.addLayout(r_row, 2, 1)

        grid.addWidget(QLabel("Alert Threshold LR*:"), 3, 0)
        self._lr_spin = QDoubleSpinBox()
        self._lr_spin.setRange(0.5, 20.0)
        self._lr_spin.setSingleStep(0.25)
        self._lr_spin.setValue(1.50)
        self._lr_spin.valueChanged.connect(self._recompute)
        grid.addWidget(self._lr_spin, 3, 1)

        self._tau_lbl = QLabel("Posterior Gate τ: 33.3%")
        self._tau_lbl.setObjectName("BadgeOrange")
        grid.addWidget(self._tau_lbl, 4, 0, 1, 2)

        lay.addWidget(params)

        # Active cues table (header strictly "On", never "Cugs")
        cue_group = QGroupBox("Active Empirical Cues (ρ · κ Attenuation)")
        c_lay = QVBoxLayout(cue_group)
        self._cue_table = QTableWidget(len(DEFAULT_DECEPTION_CUES), 4)
        self._cue_table.setHorizontalHeaderLabels(["On", "Cue", "ρ·κ", "Net δ"])
        if vh := self._cue_table.verticalHeader():
            vh.setVisible(False)
        for row, spec in enumerate(DEFAULT_DECEPTION_CUES):
            chk = QCheckBox()
            chk.setChecked(True)
            chk.stateChanged.connect(self._recompute)
            self._cue_checks[spec.name] = chk
            self._cue_table.setCellWidget(row, 0, chk)
            self._cue_table.setItem(row, 1, QTableWidgetItem(spec.name))

            sp = QDoubleSpinBox()
            sp.setRange(0.0, 1.0)
            sp.setSingleStep(0.05)
            sp.setDecimals(2)
            sp.setValue(round(spec.reliability_rho * spec.context_kappa, 2))
            sp.valueChanged.connect(self._recompute)
            self._cue_attens[spec.name] = sp
            self._cue_table.setCellWidget(row, 2, sp)
            self._cue_table.setItem(row, 3, QTableWidgetItem(f"{spec.attenuated_delta:.3f}"))

        self._cue_table.resizeColumnsToContents()
        c_lay.addWidget(self._cue_table)

        excl_names = ", ".join(EXCLUDED_CUES.keys())
        excl_lbl = QLabel(f"Excluded (weight = 0.0): {excl_names}")
        excl_lbl.setWordWrap(True)
        excl_lbl.setObjectName("Muted")
        c_lay.addWidget(excl_lbl)

        lay.addWidget(cue_group, stretch=1)
        return box

    def _build_center_matrix(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)

        m_group = QGroupBox("Chained 2×2 Signal Detection Matrix")
        m_lay = QVBoxLayout(m_group)

        self._matrix_table = QTableWidget(2, 2)
        self._matrix_table.setHorizontalHeaderLabels(["Alert Triggered", "Below Threshold"])
        self._matrix_table.setVerticalHeaderLabels(["Elevated Load (D=1)", "Baseline State (D=0)"])
        self._matrix_table.setFixedHeight(96)
        if hh := self._matrix_table.horizontalHeader():
            hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        m_lay.addWidget(self._matrix_table)

        # 4 Summary Pills
        pills = QGridLayout()
        self._pill_ppv = QLabel("PPV: --")
        self._pill_ppv.setObjectName("BadgeOrange")
        self._pill_for = QLabel("FOR: --")
        self._pill_for.setObjectName("BadgeCyan")
        self._pill_hit = QLabel("Uncond. Hit: --")
        self._pill_hit.setObjectName("BadgeGreen")
        self._pill_miss = QLabel("Uncond. Miss: --")
        self._pill_miss.setObjectName("BadgeAmber")
        pills.addWidget(self._pill_ppv, 0, 0)
        pills.addWidget(self._pill_for, 0, 1)
        pills.addWidget(self._pill_hit, 1, 0)
        pills.addWidget(self._pill_miss, 1, 1)
        m_lay.addLayout(pills)

        self._dprime_lbl = QLabel("d'_multi = 0.958  (Naive d' = 1.277)")
        self._dprime_lbl.setStyleSheet("font-family: Consolas, monospace; font-weight: 700;")
        m_lay.addWidget(self._dprime_lbl)

        lay.addWidget(m_group)

        # Preset Comparison Table
        p_group = QGroupBox("Operational Preset Comparison (Miss Rate vs. PPV)")
        p_lay = QVBoxLayout(p_group)
        self._preset_table = QTableWidget(len(MODE_PRESETS), 5)
        self._preset_table.setHorizontalHeaderLabels(["Preset", "d'", "Hit %", "Miss %", "PPV %"])
        if vh := self._preset_table.verticalHeader():
            vh.setVisible(False)
        if hh := self._preset_table.horizontalHeader():
            hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        p_lay.addWidget(self._preset_table)
        lay.addWidget(p_group, stretch=1)
        return box

    def _build_right_plots(self) -> QWidget:
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        self._roc_plot = RocOverlayPlot()
        self._waterfall = LogOddsWaterfallPlot()
        lay.addWidget(self._roc_plot, stretch=5)
        lay.addWidget(self._waterfall, stretch=5)
        return box

    def _recompute(self) -> None:
        r = self._r_slider.value() / 100.0
        self._r_lbl.setText(f"{r:.2f}")
        prior = self._prior_spin.value()
        k_turns = self._k_spin.value()
        lr = self._lr_spin.value()

        specs: list[CueSpec] = []
        for row, base in enumerate(DEFAULT_DECEPTION_CUES):
            enabled = self._cue_checks[base.name].isChecked()
            atten = self._cue_attens[base.name].value()
            sp = CueSpec(
                name=base.name,
                raw_d=base.raw_d,
                reliability_rho=atten,
                context_kappa=1.0,
                direction=base.direction,
                mad_floor=base.mad_floor,
                enabled=enabled,
                citation=base.citation,
            )
            specs.append(sp)
            self._cue_table.setItem(row, 3, QTableWidgetItem(f"{sp.attenuated_delta:.3f}"))

        names = [s.name for s in specs]
        calc = ChainedBayesianCalculator(specs, make_equicorrelated_matrix(names, r), default_prior=prior)
        m = calc.decision_matrix(prior=prior, k_turns=k_turns, target_lr=lr)

        self._tau_lbl.setText(f"Posterior Gate τ: {m.threshold_prob * 100:.1f}%")
        self._dprime_lbl.setText(
            f"d'_multi = {m.d_prime_multi:.3f}  (Naive d' = {m.d_prime_naive:.3f})"
        )

        self._matrix_table.setItem(0, 0, QTableWidgetItem(f"Detected: {m.sensitivity * 100:.1f}%"))
        self._matrix_table.setItem(0, 1, QTableWidgetItem(f"Missed: {m.miss_rate * 100:.1f}%"))
        self._matrix_table.setItem(1, 0, QTableWidgetItem(f"False Alarm: {m.false_alarm_rate * 100:.1f}%"))
        self._matrix_table.setItem(1, 1, QTableWidgetItem(f"Correct Rej: {m.specificity * 100:.1f}%"))

        ppv_txt = f"{m.ppv * 100:.1f}%" if m.ppv is not None else "N/A"
        for_txt = f"{m.for_rate * 100:.1f}%" if m.for_rate is not None else "N/A"
        self._pill_ppv.setText(f"PPV: {ppv_txt}")
        self._pill_for.setText(f"FOR: {for_txt}")
        self._pill_hit.setText(f"Uncond. Hit: {m.unconditional_hit * 100:.1f}%")
        self._pill_miss.setText(f"Uncond. Miss: {m.unconditional_miss * 100:.1f}%")

        # ROC overlay
        naive_pts = ChainedBayesianCalculator.roc_curve_points(m.d_prime_naive)
        multi_pts = ChainedBayesianCalculator.roc_curve_points(m.d_prime_multi)
        self._roc_plot.update_curves(naive_pts, multi_pts, m.false_alarm_rate, m.sensitivity)

        # Illustrative moderate-load probe observation for exact live waterfall
        sample_obs = [
            TurnObservation(
                turn_id=f"sim-{i}",
                oriented_z={s.name: 0.9 for s in specs},
            )
            for i in range(k_turns)
        ]
        res = calc.score_chain(sample_obs, prior=prior, target_lr=lr)
        self._waterfall.update_from_result(res)

        # Populate preset comparison table
        calc_s = ChainedBayesianCalculator(
            DEFAULT_SCRIPT_CUES,
            make_equicorrelated_matrix([s.name for s in DEFAULT_SCRIPT_CUES], 0.20),
        )
        for row, (key, preset) in enumerate(MODE_PRESETS.items()):
            c_use = calc_s if key == "script_read" else calc
            pm = c_use.decision_matrix(
                prior=preset.prior,
                k_turns=preset.k_turns,
                threshold_prob=preset.threshold_prob,
                target_lr=preset.target_lr,
            )
            self._preset_table.setItem(row, 0, QTableWidgetItem(key))
            self._preset_table.setItem(row, 1, QTableWidgetItem(f"{pm.d_prime_multi:.2f}"))
            self._preset_table.setItem(row, 2, QTableWidgetItem(f"{pm.sensitivity * 100:.1f}%"))
            self._preset_table.setItem(row, 3, QTableWidgetItem(f"{pm.miss_rate * 100:.1f}%"))
            self._preset_table.setItem(
                row, 4, QTableWidgetItem(f"{pm.ppv * 100:.1f}%" if pm.ppv is not None else "N/A")
            )
        self._preset_table.resizeColumnsToContents()
