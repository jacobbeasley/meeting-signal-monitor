"""Face metrics, quality gating, and LatencyTracker tests."""

from __future__ import annotations

import numpy as np
import pytest

from msm_engine.extractors.face_metrics import (
    LEFT_EYE_IDX,
    LEFT_IRIS_IDX,
    RIGHT_EYE_IDX,
    RIGHT_IRIS_IDX,
    FaceMetricExtractor,
    compute_ear,
)
from msm_engine.extractors.latency_tracker import LatencyTracker


def _synthetic_landmarks(*, eye_open: float = 0.04, nose_x: float = 0.5, iris_offset: float = 0.0) -> np.ndarray:
    pts = np.full((478, 2), 0.5, dtype=float)
    pts[1] = [nose_x, 0.5]
    # Left eye contour
    l_pts = np.array([
        [0.30, 0.40],
        [0.34, 0.40 - eye_open],
        [0.38, 0.40 - eye_open],
        [0.42, 0.40],
        [0.38, 0.40 + eye_open],
        [0.34, 0.40 + eye_open],
    ])
    for idx, pt in zip(LEFT_EYE_IDX, l_pts, strict=True):
        pts[idx] = pt
    # Right eye contour
    r_pts = l_pts + np.array([0.28, 0.0])
    for idx, pt in zip(RIGHT_EYE_IDX, r_pts, strict=True):
        pts[idx] = pt
    # Irises
    for idx in LEFT_IRIS_IDX:
        pts[idx] = [0.36 + iris_offset, 0.40]
    for idx in RIGHT_IRIS_IDX:
        pts[idx] = [0.64 + iris_offset, 0.40]
    return pts


def test_face_metrics_blink_motion_and_yaw_gate() -> None:
    ext = FaceMetricExtractor(max_abs_yaw_deg=70.0)
    open_lm = _synthetic_landmarks(eye_open=0.04, nose_x=0.50, iris_offset=0.02)
    closed_lm = _synthetic_landmarks(eye_open=0.005, nose_x=0.52, iris_offset=0.02)

    assert compute_ear(open_lm[list(LEFT_EYE_IDX)]) > 0.30
    assert compute_ear(closed_lm[list(LEFT_EYE_IDX)]) < 0.15

    s1 = ext.process_landmarks(timestamp_ms=1000, landmarks_xy=open_lm, confidence=0.95)
    assert s1.quality_ok is True
    assert s1.gaze_x_norm is not None and s1.gaze_x_norm > 0.0

    # Trigger one blink
    ext.process_landmarks(timestamp_ms=1100, landmarks_xy=closed_lm, confidence=0.95)
    s3 = ext.process_landmarks(timestamp_ms=1200, landmarks_xy=open_lm, confidence=0.95)
    assert s3.blink_rate_bpm is not None and s3.blink_rate_bpm > 0.0
    assert s3.head_motion_rms is not None and s3.head_motion_rms > 0.0

    # Excessive yaw -> quality gated
    gated = ext.process_landmarks(timestamp_ms=1300, landmarks_xy=open_lm, confidence=0.95, yaw_deg=78.0)
    assert gated.quality_ok is False


def test_latency_tracker_turn_lifecycle() -> None:
    tracker = LatencyTracker(silence_end_ms=1000)
    assert tracker.mark_question_end(10_000) == 1
    assert tracker.awaiting_onset is True

    # Silent gap with 2 pre-onset keyclicks
    assert tracker.update(timestamp_ms=10_500, is_voiced=False, click_bursts=2.0) is None
    # Voice onset at 11_800 ms (RT = 1.8 s)
    assert tracker.update(timestamp_ms=11_800, is_voiced=True) is None
    assert tracker.awaiting_onset is False
    # Voiced until 15_300 ms (duration = 3.5 s)
    assert tracker.update(timestamp_ms=15_300, is_voiced=True) is None
    # Silence for >= 1000 ms completes the turn
    turn = tracker.update(timestamp_ms=16_400, is_voiced=False)
    assert turn is not None
    assert turn.response_latency_s == pytest.approx(1.8, abs=1e-6)
    assert turn.msg_duration_s == pytest.approx(3.5, abs=1e-6)
    assert turn.pre_onset_clicks == pytest.approx(2.0, abs=1e-6)


def test_blendshape_composites() -> None:
    from msm_engine.extractors.face_metrics import compute_blendshape_composites

    tension, aversion = compute_blendshape_composites(
        {
            "browDownLeft": 0.6,
            "browDownRight": 0.4,
            "mouthPressLeft": 0.5,
            "eyeLookOutLeft": 0.3,
            "eyeLookUpRight": 0.7,
        }
    )
    assert tension == pytest.approx(0.5, abs=1e-6)
    assert aversion == pytest.approx(0.5, abs=1e-6)
