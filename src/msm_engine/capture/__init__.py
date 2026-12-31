"""Pluggable live and offline video/audio capture adapters."""

from __future__ import annotations

from msm_engine.capture.audio_source import (
    AudioRingBuffer,
    SoundDeviceAudioSource,
    WasapiLoopbackAudioSource,
    create_audio_source,
    list_audio_devices,
)
from msm_engine.capture.protocols import AudioDeviceInfo, AudioSource, VideoSource
from msm_engine.capture.video_source import (
    ScreenRoiVideoSource,
    SyntheticVideoSource,
    WebcamVideoSource,
    downscale_rgb,
)

__all__ = [
    "AudioDeviceInfo",
    "AudioRingBuffer",
    "AudioSource",
    "ScreenRoiVideoSource",
    "SoundDeviceAudioSource",
    "SyntheticVideoSource",
    "VideoSource",
    "WasapiLoopbackAudioSource",
    "WebcamVideoSource",
    "create_audio_source",
    "downscale_rgb",
    "list_audio_devices",
]
