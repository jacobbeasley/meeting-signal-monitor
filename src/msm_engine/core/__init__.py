"""Core configuration, immutable data types, and thread-safe event bus."""

from __future__ import annotations

from msm_engine.core.bus import DropOldestQueue, EventBus
from msm_engine.core.config import (
    AppConfig,
    BayesianConfig,
    MsmConfig,
    QualityGateConfig,
    ScriptDetectorConfig,
    StorageConfig,
    load_config,
)
from msm_engine.core.types import (
    AudioChunk,
    EngineEvent,
    EngineState,
    FaceSample,
    FramePacket,
    RoiRect,
    ScriptSample,
    SessionMode,
    TelemetrySnapshot,
    TurnProbeRecord,
    VoiceSample,
)

__all__ = [
    "AppConfig",
    "AudioChunk",
    "BayesianConfig",
    "DropOldestQueue",
    "EngineEvent",
    "EngineState",
    "EventBus",
    "FaceSample",
    "FramePacket",
    "MsmConfig",
    "QualityGateConfig",
    "RoiRect",
    "ScriptDetectorConfig",
    "ScriptSample",
    "SessionMode",
    "StorageConfig",
    "TelemetrySnapshot",
    "TurnProbeRecord",
    "VoiceSample",
    "load_config",
]
