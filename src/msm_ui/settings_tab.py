"""Settings Tab: Audio Routing, Dual-Mic Auto-Probe, Local LLM, Alert Sensitivity & Persistence."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from msm_engine.capture.audio_source import AudioDeviceInfo, list_audio_devices
from msm_engine.capture.diarizer import detect_compute_device
from msm_engine.core.config import LocalLlmConfig, MsmConfig, save_user_settings
from msm_engine.scoring.local_llm import check_local_llm_available


class SettingsTab(QWidget):
    """Runtime settings with automatic persistence to local gitignored `config/user.toml`."""

    global_hotkeys_toggled = pyqtSignal(bool)
    experimental_rppg_toggled = pyqtSignal(bool)
    live_whisper_toggled = pyqtSignal(bool)
    ui_sensitivity_changed = pyqtSignal(float, float)  # (moderate_threshold, strong_threshold)
    interviewer_mic_changed = pyqtSignal(bool, object)  # (enabled, AudioDeviceInfo | None)
    local_llm_changed = pyqtSignal(object)  # LocalLlmConfig

    def __init__(self, config: MsmConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self._mic_devices: list[AudioDeviceInfo] = [
            d for d in list_audio_devices() if not d.is_loopback
        ]

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        root = QVBoxLayout(inner)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Privacy & Consent Guardrails
        priv = QGroupBox("Privacy && Local-First Storage")
        p_lay = QVBoxLayout(priv)
        status = (
            "ENABLED via --save-debug CLI flag"
            if config.app.save_debug_av
            else "DISABLED (Zero raw audio/video written to disk)"
        )
        p_lbl = QLabel(f"Raw A/V Debug Capture: {status}")
        p_lbl.setObjectName("BadgeAmber" if config.app.save_debug_av else "BadgeGreen")
        p_lay.addWidget(p_lbl)
        db_lbl = QLabel(
            f"Telemetry SQLite WAL Database: {config.storage.db_path}  ·  "
            "Preferences auto-saved to gitignored config/user.toml"
        )
        db_lbl.setObjectName("Muted")
        p_lay.addWidget(db_lbl)
        root.addWidget(priv)

        # UI Alert Sensitivity (2-tier ladder; raw probabilities always displayed as-is)
        sens = QGroupBox("UI Alert Sensitivity (Raw Probabilities Always Displayed As-Is)")
        s_lay = QVBoxLayout(sens)
        self._sens_combo = QComboBox()
        self._sens_presets: list[tuple[str, float, float]] = [
            ("Balanced — Default (Moderate >= 60% Amber, Strong >= 75% Orange)", 0.60, 0.75),
            (
                "Conservative — Low False Positives (Moderate >= 65% Amber, Strong >= 80% Orange)",
                0.65,
                0.80,
            ),
            ("Sensitive — Research (Moderate >= 40% Amber, Strong >= 65% Orange)", 0.40, 0.65),
        ]
        init_idx = 0
        for idx, (label, mod_v, str_v) in enumerate(self._sens_presets):
            self._sens_combo.addItem(label)
            if (
                abs(config.bayesian.moderate_signal_threshold - mod_v) < 0.02
                and abs(config.bayesian.strong_signal_threshold - str_v) < 0.02
            ):
                init_idx = idx
        self._sens_combo.setCurrentIndex(init_idx)
        self._sens_combo.currentIndexChanged.connect(self._on_sensitivity_changed)
        s_lay.addWidget(self._sens_combo)
        s_note = QLabel(
            "Separates softer 'Follow-Up Probe Suggested' (Amber) cues from high-confidence "
            "'Strong Elevated Signal' (Orange) alerts across both Live Monitor and Offline Review "
            "while keeping exact P(D|E) probabilities visible."
        )
        s_note.setWordWrap(True)
        s_note.setObjectName("Muted")
        s_lay.addWidget(s_note)
        root.addWidget(sens)

        # Hands-Free Dual-Mic Auto-Probe (Interviewer VAD)
        mic_grp = QGroupBox("Hands-Free Turn-Boundary Detection (Dual-Mic VAD)")
        m_lay = QVBoxLayout(mic_grp)
        self._auto_probe_chk = QCheckBox(
            "Auto-stamp Follow-Up Probe [Q] when your microphone finishes speaking (RAM-only VAD)"
        )
        self._auto_probe_chk.setChecked(config.app.interviewer_mic_auto_probe)
        self._auto_probe_chk.toggled.connect(self._on_interviewer_mic_changed)
        m_lay.addWidget(self._auto_probe_chk)
        mic_row = QHBoxLayout()
        mic_row.addWidget(QLabel("Your Microphone:"))
        self._mic_combo = QComboBox()
        if not self._mic_devices:
            self._mic_combo.addItem("No microphone input detected")
        else:
            for d in self._mic_devices:
                self._mic_combo.addItem(d.name)
        self._mic_combo.currentIndexChanged.connect(self._on_interviewer_mic_changed)
        mic_row.addWidget(self._mic_combo, stretch=1)
        m_lay.addLayout(mic_row)
        root.addWidget(mic_grp)

        # Optional 100% Local LLM (Ollama on RTX 3090)
        llm_grp = QGroupBox("Optional Local LLM (Ollama on GPU — 100% Local, Zero Cloud)")
        l_lay = QVBoxLayout(llm_grp)
        self._llm_chk = QCheckBox(
            "Enable local LLM for semantic Fact/Opinion classification, cross-turn contradictions && neutral probe prompts"
        )
        self._llm_chk.setChecked(config.local_llm.enabled)
        self._llm_chk.toggled.connect(self._on_llm_changed)
        l_lay.addWidget(self._llm_chk)

        l_row = QHBoxLayout()
        l_row.addWidget(QLabel("Endpoint:"))
        self._llm_url_edit = QLineEdit(config.local_llm.endpoint)
        self._llm_url_edit.editingFinished.connect(self._on_llm_changed)
        l_row.addWidget(self._llm_url_edit, stretch=2)

        l_row.addWidget(QLabel("Model:"))
        self._llm_model_edit = QLineEdit(config.local_llm.model)
        self._llm_model_edit.editingFinished.connect(self._on_llm_changed)
        l_row.addWidget(self._llm_model_edit, stretch=1)

        test_llm_btn = QPushButton("Test Ollama")
        test_llm_btn.clicked.connect(self._on_test_llm)
        l_row.addWidget(test_llm_btn)
        l_lay.addLayout(l_row)

        self._llm_status_lbl = QLabel(
            "Opt-in: falls back gracefully to fast rule-based heuristics when Ollama is off."
        )
        self._llm_status_lbl.setObjectName("Muted")
        l_lay.addWidget(self._llm_status_lbl)
        root.addWidget(llm_grp)

        # Hotkeys
        hk = QGroupBox("Keyboard Shortcuts && OS-Global Hotkeys")
        h_lay = QVBoxLayout(hk)
        self._global_hk_chk = QCheckBox(
            "Enable OS-global modifier hotkeys (Ctrl+Shift+Q = Mark Probe, Ctrl+Shift+M = Compact Pill)"
        )
        self._global_hk_chk.setChecked(config.app.global_hotkeys_enabled)
        self._global_hk_chk.toggled.connect(self._on_hotkeys_toggled)
        h_lay.addWidget(self._global_hk_chk)
        note = QLabel(
            "When this window has focus, single-key shortcuts also work: Q (Probe), Space (Pause), "
            "C (Calibrate), M (Compact Pill), E (Export). Bare Space is NEVER bound globally."
        )
        note.setWordWrap(True)
        note.setObjectName("Muted")
        h_lay.addWidget(note)
        root.addWidget(hk)

        # Compute & GPU Acceleration Status
        hw = detect_compute_device()
        gpu_group = QGroupBox("Compute && GPU Acceleration")
        g_lay = QVBoxLayout(gpu_group)
        if hw.gpu_name:
            gpu_status = (
                f"Detected GPU: {hw.gpu_name} · Offline AI: {hw.device.upper()} ({hw.whisper_compute_type})"
            )
            gpu_lbl = QLabel(gpu_status)
            gpu_lbl.setObjectName("BadgeGreen" if hw.device == "cuda" else "BadgeCyan")
        else:
            gpu_lbl = QLabel(
                "Compute: CPU (Live MediaPipe XNNPACK & ONNX Silero VAD run optimally on CPU)"
            )
            gpu_lbl.setObjectName("BadgeCyan")
        g_lay.addWidget(gpu_lbl)

        self._live_whisper_chk = QCheckBox(
            "Enable Live Statement Feed via Whisper (RAM-only audio buffer; auto-enabled when CUDA is ready)"
        )
        init_live_w = (
            config.app.live_whisper_enabled
            if config.app.live_whisper_enabled is not None
            else hw.cuda_ct2_ready
        )
        self._live_whisper_chk.setChecked(init_live_w)
        self._live_whisper_chk.toggled.connect(self._on_live_whisper_toggled)
        g_lay.addWidget(self._live_whisper_chk)
        root.addWidget(gpu_group)

        # Audio Routing Quick Reference
        audio = QGroupBox("Audio Capture Setup (Windows 11 && macOS)")
        a_lay = QVBoxLayout(audio)
        guide = QLabel(
            "• Windows 11 (Zero-Setup Default): Select any [WASAPI Loopback] speaker endpoint in Live Monitor.\n"
            "• Windows 11 (Isolated Call Audio): Route Zoom/Teams speaker output to VB-Cable 'CABLE Input', "
            "enable 'Listen to this device' to your headphones, and select 'CABLE Output' in Live Monitor.\n"
            "• macOS: Create a Multi-Output Device (Headphones + BlackHole 2ch) in Audio MIDI Setup and select 'BlackHole 2ch'."
        )
        guide.setWordWrap(True)
        a_lay.addWidget(guide)
        root.addWidget(audio)

        # Experimental Features
        exp = QGroupBox("Experimental Features (Off by Default)")
        e_lay = QVBoxLayout(exp)
        self._rppg_chk = QCheckBox(
            "Enable Experimental POS/CHROM rPPG cardiac estimator (SNR-gated; off by default due to webcam compression)"
        )
        self._rppg_chk.setChecked(config.app.experimental_rppg)
        self._rppg_chk.toggled.connect(self._on_rppg_toggled)
        e_lay.addWidget(self._rppg_chk)
        root.addWidget(exp)

        root.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)

    def current_local_llm_config(self) -> LocalLlmConfig:
        return LocalLlmConfig(
            enabled=self._llm_chk.isChecked(),
            endpoint=self._llm_url_edit.text().strip() or "http://127.0.0.1:11434",
            model=self._llm_model_edit.text().strip() or "qwen2.5:7b",
            timeout_s=self._config.local_llm.timeout_s,
        )

    def current_interviewer_mic(self) -> tuple[bool, AudioDeviceInfo | None]:
        idx = self._mic_combo.currentIndex()
        dev = self._mic_devices[idx] if 0 <= idx < len(self._mic_devices) else None
        return self._auto_probe_chk.isChecked(), dev

    def _persist(self, updates: dict[str, dict[str, object]]) -> None:
        try:
            save_user_settings(updates)
        except Exception:
            pass

    def _on_sensitivity_changed(self, idx: int) -> None:
        if 0 <= idx < len(self._sens_presets):
            _, mod_thr, strong_thr = self._sens_presets[idx]
            self._persist(
                {
                    "bayesian": {
                        "moderate_signal_threshold": mod_thr,
                        "strong_signal_threshold": strong_thr,
                    }
                }
            )
            self.ui_sensitivity_changed.emit(mod_thr, strong_thr)

    def _on_hotkeys_toggled(self, enabled: bool) -> None:
        self._persist({"app": {"global_hotkeys_enabled": enabled}})
        self.global_hotkeys_toggled.emit(enabled)

    def _on_live_whisper_toggled(self, enabled: bool) -> None:
        self._persist({"app": {"live_whisper_enabled": enabled}})
        self.live_whisper_toggled.emit(enabled)

    def _on_rppg_toggled(self, enabled: bool) -> None:
        self._persist({"app": {"experimental_rppg": enabled}})
        self.experimental_rppg_toggled.emit(enabled)

    def _on_interviewer_mic_changed(self, *_args: object) -> None:
        enabled, dev = self.current_interviewer_mic()
        self._persist({"app": {"interviewer_mic_auto_probe": enabled}})
        self.interviewer_mic_changed.emit(enabled, dev)

    def _on_llm_changed(self, *_args: object) -> None:
        cfg = self.current_local_llm_config()
        self._persist(
            {
                "local_llm": {
                    "enabled": cfg.enabled,
                    "endpoint": cfg.endpoint,
                    "model": cfg.model,
                }
            }
        )
        self.local_llm_changed.emit(cfg)

    def _on_test_llm(self) -> None:
        cfg = self.current_local_llm_config()
        ok, models = check_local_llm_available(cfg.endpoint)
        if ok:
            if models and cfg.model not in models:
                self._llm_model_edit.setText(models[0])
                self._on_llm_changed()
            sample = ", ".join(models[:4]) if models else "no models pulled yet"
            self._llm_status_lbl.setText(f"Connected to Ollama ✓  Models: {sample}")
            self._llm_status_lbl.setStyleSheet("color: #10B981;")
        else:
            self._llm_status_lbl.setText(
                f"Ollama not reachable at {cfg.endpoint} (using rule-based heuristics)."
            )
            self._llm_status_lbl.setStyleSheet("color: #F59E0B;")
