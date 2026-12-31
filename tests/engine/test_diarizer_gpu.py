"""Tests for CUDA compute-device detection and offline AI graceful fallbacks."""

from __future__ import annotations

from msm_engine.capture.diarizer import ComputeDeviceInfo, detect_compute_device


def test_detect_compute_device_contract() -> None:
    info = detect_compute_device()
    assert isinstance(info, ComputeDeviceInfo)
    assert info.device in {"cuda", "cpu"}
    assert info.whisper_compute_type in {"float16", "int8"}
    if info.device == "cuda":
        assert info.whisper_compute_type == "float16"
    else:
        assert info.whisper_compute_type == "int8"
