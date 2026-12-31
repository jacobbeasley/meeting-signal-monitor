"""Typed TOML configuration loader for Meeting Signal Monitor."""

from __future__ import annotations

import sys
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AppConfig:
    mode: str = "interview_chain"
    save_debug_av: bool = False  # MUST remain False unless --save-debug is explicitly passed
    fps_target: int = 30
    video_max_width: int = 640
    audio_sample_rate: int = 16000
    audio_ring_seconds: float = 3.0
    audio_hop_ms: int = 250
    audio_backend: str = "auto"  # auto | wasapi_loopback | sounddevice
    global_hotkeys_enabled: bool = True
    interviewer_mic_auto_probe: bool = False
    live_whisper_enabled: bool | None = None  # None = auto-enable when CUDA ready
    experimental_rppg: bool = False
    show_face_overlay: bool = True


@dataclass(frozen=True)
class LocalLlmConfig:
    enabled: bool = False
    endpoint: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:7b"
    timeout_s: float = 15.0


@dataclass(frozen=True)
class QualityGateConfig:
    min_face_confidence: float = 0.55
    max_abs_yaw_deg: float = 70.0
    max_abs_pitch_deg: float = 55.0
    vad_speech_prob: float = 0.50
    min_voiced_frames: int = 5
    min_calibration_samples_lw: int = 12


@dataclass(frozen=True)
class BayesianConfig:
    default_prior_deception: float = 0.25
    default_prior_script: float = 0.30
    target_lr_probe: float = 1.5
    moderate_signal_threshold: float = 0.60
    strong_signal_threshold: float = 0.75
    uncertainty_llr_margin: float = 0.40
    script_coupling_lambda: float = 0.0
    hysteresis_windows: int = 3
    refractory_cooldown_s: float = 12.0
    bh_fdr_q: float = 0.05


@dataclass(frozen=True)
class ScriptDetectorConfig:
    sweep_band_hz_min: float = 0.20
    sweep_band_hz_max: float = 0.60
    rt_uniformity_min_turns: int = 3
    keyclick_band_hz_min: int = 2000
    keyclick_band_hz_max: int = 8000


@dataclass(frozen=True)
class StorageConfig:
    db_path: str = "data/db/sessions.sqlite"
    export_dir: str = "data/exports"
    debug_dir: str = "data/debug_captures"
    profiles_dir: str = "config/profiles"
    flush_interval_s: float = 1.0


@dataclass(frozen=True)
class MsmConfig:
    app: AppConfig = field(default_factory=AppConfig)
    quality_gates: QualityGateConfig = field(default_factory=QualityGateConfig)
    bayesian: BayesianConfig = field(default_factory=BayesianConfig)
    script_detector: ScriptDetectorConfig = field(default_factory=ScriptDetectorConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    local_llm: LocalLlmConfig = field(default_factory=LocalLlmConfig)


def _merge_dataclass(dc_cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return dc_cls()
    valid_fields = set(dc_cls.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw.items() if k in valid_fields}
    return dc_cls(**filtered)


def _deep_merge_tables(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_tables(out[k], v)
        else:
            out[k] = v
    return out


def _format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(float(val))
    escaped = str(val).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def save_user_settings(
    updates: dict[str, dict[str, Any]],
    user_path: str | Path = Path("config/user.toml"),
) -> Path:
    """Persist user preferences into local gitignored `config/user.toml` (merged cleanly)."""
    target = Path(user_path)
    existing: dict[str, Any] = {}
    if target.is_file():
        try:
            with target.open("rb") as f:
                existing = tomllib.load(f)
        except Exception:
            existing = {}

    merged = _deep_merge_tables(existing, updates)
    # Privacy guardrail: never persist save_debug_av = true into user settings
    if isinstance(merged.get("app"), dict):
        merged["app"].pop("save_debug_av", None)

    lines: list[str] = ["# Auto-saved local user preferences (gitignored)"]
    for section, tbl in sorted(merged.items()):
        if not isinstance(tbl, dict):
            continue
        lines.append(f"\n[{section}]")
        for key, val in sorted(tbl.items()):
            if val is None:
                continue
            lines.append(f"{key} = {_format_toml_value(val)}")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def load_config(
    path: str | Path | None = None,
    *,
    user_path: str | Path | None = Path("config/user.toml"),
    save_debug_av: bool = False,
) -> MsmConfig:
    """Load configuration from TOML file layered with optional `config/user.toml`.

    Enforces privacy guardrail: `save_debug_av` is ALWAYS False unless explicitly
    overridden via `save_debug_av=True` (from CLI `--save-debug`).
    """
    raw: dict[str, Any] = {}
    if path is None:
        default_candidate = Path("config/default.toml")
        if default_candidate.is_file():
            path = default_candidate
        else:
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass is not None:
                frozen_cfg = Path(str(meipass)) / "config" / "default.toml"
                if frozen_cfg.is_file():
                    path = frozen_cfg

    if path is not None:
        cfg_path = Path(path)
        if cfg_path.is_file():
            with cfg_path.open("rb") as f:
                raw = tomllib.load(f)

    if user_path is not None:
        u_path = Path(user_path)
        if u_path.is_file():
            try:
                with u_path.open("rb") as f:
                    user_raw = tomllib.load(f)
                raw = _deep_merge_tables(raw, user_raw)
            except Exception:
                pass

    app_cfg: AppConfig = _merge_dataclass(AppConfig, raw.get("app"))
    # Privacy guardrail: never allow TOML alone to silently enable raw A/V capture
    app_cfg = replace(app_cfg, save_debug_av=bool(save_debug_av))

    return MsmConfig(
        app=app_cfg,
        quality_gates=_merge_dataclass(QualityGateConfig, raw.get("quality_gates")),
        bayesian=_merge_dataclass(BayesianConfig, raw.get("bayesian")),
        script_detector=_merge_dataclass(ScriptDetectorConfig, raw.get("script_detector")),
        storage=_merge_dataclass(StorageConfig, raw.get("storage")),
        local_llm=_merge_dataclass(LocalLlmConfig, raw.get("local_llm")),
    )
