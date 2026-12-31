"""Protocol interfaces for pluggable video and audio sources."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from msm_engine.core.types import FramePacket


@dataclass(frozen=True)
class AudioDeviceInfo:
    """Describes an available audio capture endpoint."""

    device_id: int
    name: str
    backend: str  # "wasapi_loopback" | "sounddevice"
    sample_rate: int
    channels: int
    is_loopback: bool = False
    is_default: bool = False


@runtime_checkable
class VideoSource(Protocol):
    """Protocol for any live or synthetic RGB video frame provider."""

    @property
    def source_name(self) -> str: ...

    def start(self) -> None: ...

    def read_frame(self, timeout: float = 0.1) -> FramePacket | None: ...

    def stop(self) -> None: ...


@runtime_checkable
class AudioSource(Protocol):
    """Protocol for any 16 kHz mono float32 audio stream with ring-buffer windowing."""

    @property
    def source_name(self) -> str: ...

    @property
    def sample_rate(self) -> int: ...

    def start(self) -> None: ...

    def read_window(self, duration_s: float) -> np.ndarray: ...

    def stop(self) -> None: ...
