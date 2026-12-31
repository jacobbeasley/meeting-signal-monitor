"""Facial, blink-rebound, head-rigidity, and iris-gaze extractor.

Uses MediaPipe Tasks FaceLandmarker (VIDEO mode, 478 landmarks) when a
`face_landmarker.task` model is present, and cleanly exposes pure-geometry
helpers (`compute_ear`, `compute_iris_x_norm`) and quality-gated tracking.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from msm_engine.capture.models import find_existing_face_landmarker
from msm_engine.core.types import FaceSample, FramePacket

# MediaPipe 478-landmark indices for left/right eye contours and irises
LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)
LEFT_IRIS_IDX = (468, 469, 470, 471, 472)
RIGHT_IRIS_IDX = (473, 474, 475, 476, 477)

_TENSION_BLENDSHAPES = (
    "browDownLeft",
    "browDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "jawForward",
    "eyeSquintLeft",
    "eyeSquintRight",
)
_GAZE_AVERSION_BLENDSHAPES = (
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
)


def compute_blendshape_details(
    blendshape_scores: Mapping[str, float],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute (facial_tension, gaze_aversion_proxy, lip_press_peak, duchenne_ratio) from 52 ARKit blendshapes."""
    if not blendshape_scores:
        return None, None, None, None
    t_vals = [float(blendshape_scores[k]) for k in _TENSION_BLENDSHAPES if k in blendshape_scores]
    g_vals = [
        float(blendshape_scores[k]) for k in _GAZE_AVERSION_BLENDSHAPES if k in blendshape_scores
    ]
    lip_vals = [
        float(blendshape_scores[k])
        for k in ("mouthPressLeft", "mouthPressRight")
        if k in blendshape_scores
    ]
    lip_peak = max(lip_vals) if lip_vals else None

    smile_vals = [
        float(blendshape_scores[k])
        for k in ("mouthSmileLeft", "mouthSmileRight")
        if k in blendshape_scores
    ]
    cheek_vals = [
        float(blendshape_scores[k])
        for k in ("cheekSquintLeft", "cheekSquintRight")
        if k in blendshape_scores
    ]
    duchenne: float | None = None
    if smile_vals and cheek_vals:
        smile_m = float(np.mean(smile_vals))
        cheek_m = float(np.mean(cheek_vals))
        if smile_m > 0.10:
            duchenne = float(np.clip(cheek_m / (smile_m + 1e-6), 0.0, 2.0))

    tension: float | None = None
    if t_vals:
        mean_t = float(np.mean(t_vals))
        tension = (0.75 * mean_t + 0.25 * lip_peak) if lip_peak is not None else mean_t
    aversion = float(np.mean(g_vals)) if g_vals else None
    return tension, aversion, lip_peak, duchenne


def compute_blendshape_composites(
    blendshape_scores: Mapping[str, float],
) -> tuple[float | None, float | None]:
    """Compute (facial_tension, gaze_aversion_proxy) from MediaPipe 52 ARKit blendshapes."""
    if not blendshape_scores:
        return None, None
    t_vals = [float(blendshape_scores[k]) for k in _TENSION_BLENDSHAPES if k in blendshape_scores]
    g_vals = [
        float(blendshape_scores[k]) for k in _GAZE_AVERSION_BLENDSHAPES if k in blendshape_scores
    ]
    tension = float(np.mean(t_vals)) if t_vals else None
    aversion = float(np.mean(g_vals)) if g_vals else None
    return tension, aversion


def compute_rotation_angular_velocity_dps(
    prev_rot: np.ndarray, curr_rot: np.ndarray, dt_s: float
) -> float:
    """Geodesic 3-D angular velocity (deg/s) between two 3x3 rotation matrices (camera-distance invariant)."""
    if dt_s <= 1e-6:
        return 0.0
    rel = prev_rot.T @ curr_rot
    trace_val = float(np.trace(rel))
    cos_theta = float(np.clip((trace_val - 1.0) * 0.5, -1.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cos_theta)))
    return angle_deg / dt_s


def compute_ear(eye_pts: np.ndarray) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 ordered 2-D eye contour points."""
    pts = np.asarray(eye_pts, dtype=float)
    if pts.shape[0] < 6:
        return 0.0
    v1 = float(np.linalg.norm(pts[1] - pts[5]))
    v2 = float(np.linalg.norm(pts[2] - pts[4]))
    h = float(np.linalg.norm(pts[0] - pts[3]))
    if h <= 1e-9:
        return 0.0
    return (v1 + v2) / (2.0 * h)


def compute_iris_x_norm(
    iris_center: np.ndarray, inner_corner: np.ndarray, outer_corner: np.ndarray
) -> float:
    """Return normalized horizontal iris position in [-1, 1] relative to eye width."""
    span = float(outer_corner[0] - inner_corner[0])
    if abs(span) <= 1e-9:
        return 0.0
    mid = 0.5 * (float(inner_corner[0]) + float(outer_corner[0]))
    norm = 2.0 * (float(iris_center[0]) - mid) / span
    return float(np.clip(norm, -1.5, 1.5))


class FaceMetricExtractor:
    """Extracts quality-gated EAR blinks, blink rebound, head RMS motion, and iris X."""

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        auto_discover_model: bool = True,
        running_mode: str = "VIDEO",  # "VIDEO" (live monotonic) | "IMAGE" (reusable offline batch)
        min_confidence: float = 0.55,
        max_abs_yaw_deg: float = 70.0,
        max_abs_pitch_deg: float = 55.0,
        ear_blink_threshold: float = 0.21,
        blink_window_s: float = 30.0,
    ) -> None:
        self.min_confidence = min_confidence
        self.max_abs_yaw_deg = max_abs_yaw_deg
        self.max_abs_pitch_deg = max_abs_pitch_deg
        self.ear_blink_threshold = ear_blink_threshold
        self._blink_window_ms = int(blink_window_s * 1000.0)
        self._running_mode = running_mode.upper()

        resolved_model = (
            Path(model_path)
            if model_path is not None
            else (find_existing_face_landmarker() if auto_discover_model else None)
        )
        self._landmarker: Any = None
        self._init_landmarker(resolved_model)

        self._in_blink = False
        self._blink_timestamps_ms: deque[int] = deque()
        self._prev_nose_xy: np.ndarray | None = None
        self._prev_rot_mat: np.ndarray | None = None
        self._prev_ts_ms: int | None = None
        self._motion_buf: deque[float] = deque(maxlen=30)

    def reset_state(self) -> None:
        """Reset per-clip blink & head-motion buffers while keeping the loaded landmarker."""
        self._in_blink = False
        self._blink_timestamps_ms.clear()
        self._prev_nose_xy = None
        self._prev_rot_mat = None
        self._prev_ts_ms = None
        self._motion_buf.clear()

    def _init_landmarker(self, model_path: str | Path | None) -> None:
        if model_path is None:
            return
        path = Path(model_path)
        if not path.is_file():
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            mode_enum = (
                mp_vision.RunningMode.IMAGE
                if self._running_mode == "IMAGE"
                else mp_vision.RunningMode.VIDEO
            )
            options = mp_vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(path)),
                running_mode=mode_enum,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
                min_face_detection_confidence=self.min_confidence,
                min_tracking_confidence=self.min_confidence,
            )
            self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
            self._mp_image_cls = mp.Image
            self._mp_srgb = mp.ImageFormat.SRGB
        except Exception:
            self._landmarker = None

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            finally:
                self._landmarker = None

    def process_landmarks(
        self,
        *,
        timestamp_ms: int,
        landmarks_xy: np.ndarray,
        confidence: float = 0.95,
        yaw_deg: float = 0.0,
        pitch_deg: float = 0.0,
        blendshape_scores: Mapping[str, float] | None = None,
        rotation_matrix: np.ndarray | None = None,
    ) -> FaceSample:
        """Compute FaceSample directly from 478x2 normalized landmarks (testable without GPU/model)."""
        quality_ok = (
            confidence >= self.min_confidence
            and abs(yaw_deg) <= self.max_abs_yaw_deg
            and abs(pitch_deg) <= self.max_abs_pitch_deg
        )
        if not quality_ok or landmarks_xy.shape[0] < 468:
            return FaceSample(
                timestamp_ms=timestamp_ms,
                confidence=confidence,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                quality_ok=False,
            )

        ear_l = compute_ear(landmarks_xy[list(LEFT_EYE_IDX)])
        ear_r = compute_ear(landmarks_xy[list(RIGHT_EYE_IDX)])
        ear = 0.5 * (ear_l + ear_r)

        # Blink state machine + post-offset rebound rate delta
        if ear < self.ear_blink_threshold and not self._in_blink:
            self._in_blink = True
        elif ear >= self.ear_blink_threshold and self._in_blink:
            self._in_blink = False
            self._blink_timestamps_ms.append(timestamp_ms)

        cutoff = timestamp_ms - self._blink_window_ms
        while self._blink_timestamps_ms and self._blink_timestamps_ms[0] < cutoff:
            self._blink_timestamps_ms.popleft()

        blink_rate_bpm = len(self._blink_timestamps_ms) * (60_000.0 / max(self._blink_window_ms, 1))
        # Short-window rebound (last 5 s) minus trailing 25 s rate
        recent_5s = sum(1 for t in self._blink_timestamps_ms if t >= timestamp_ms - 5_000)
        prior_25s = len(self._blink_timestamps_ms) - recent_5s
        blink_rebound = (recent_5s * 12.0) - (prior_25s * 2.4)

        # Head motion RMS velocity: prefer camera-distance-invariant 3-D angular velocity
        # from MediaPipe's facial transformation matrix, falling back to 2-D nose velocity.
        nose_xy = landmarks_xy[1, :2]
        rot_vel_dps: float | None = None
        if self._prev_ts_ms is not None:
            dt = max((timestamp_ms - self._prev_ts_ms) / 1000.0, 1e-3)
            if rotation_matrix is not None and self._prev_rot_mat is not None:
                rot_vel_dps = compute_rotation_angular_velocity_dps(
                    self._prev_rot_mat, rotation_matrix, dt
                )
                # Normalize deg/s onto comparable scale (~10 deg/s -> ~0.25)
                self._motion_buf.append(rot_vel_dps / 40.0)
            elif self._prev_nose_xy is not None:
                vel = float(np.linalg.norm(nose_xy - self._prev_nose_xy)) / dt
                self._motion_buf.append(vel)
        self._prev_nose_xy = nose_xy.copy()
        self._prev_rot_mat = rotation_matrix.copy() if rotation_matrix is not None else None
        self._prev_ts_ms = timestamp_ms
        head_motion_rms = (
            float(np.sqrt(np.mean(np.square(self._motion_buf)))) if self._motion_buf else 0.0
        )

        # Normalized horizontal iris position & lightweight overlay coordinates
        gaze_x_norm: float | None = None
        iris_l_xy: tuple[float, float] | None = None
        iris_r_xy: tuple[float, float] | None = None
        if landmarks_xy.shape[0] >= 478:
            l_iris = np.mean(landmarks_xy[list(LEFT_IRIS_IDX)], axis=0)
            r_iris = np.mean(landmarks_xy[list(RIGHT_IRIS_IDX)], axis=0)
            gx_l = compute_iris_x_norm(l_iris, landmarks_xy[33], landmarks_xy[133])
            gx_r = compute_iris_x_norm(r_iris, landmarks_xy[362], landmarks_xy[263])
            gaze_x_norm = 0.5 * (gx_l + gx_r)
            iris_l_xy = (float(l_iris[0]), float(l_iris[1]))
            iris_r_xy = (float(r_iris[0]), float(r_iris[1]))

        x_min = float(np.clip(np.min(landmarks_xy[:, 0]), 0.0, 1.0))
        y_min = float(np.clip(np.min(landmarks_xy[:, 1]), 0.0, 1.0))
        x_max = float(np.clip(np.max(landmarks_xy[:, 0]), 0.0, 1.0))
        y_max = float(np.clip(np.max(landmarks_xy[:, 1]), 0.0, 1.0))
        face_bbox = (x_min, y_min, max(0.01, x_max - x_min), max(0.01, y_max - y_min))

        facial_tension, gaze_aversion, lip_press_peak, duchenne_ratio = (
            compute_blendshape_details(blendshape_scores)
            if blendshape_scores
            else (None, None, None, None)
        )

        return FaceSample(
            timestamp_ms=timestamp_ms,
            confidence=confidence,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            ear=ear,
            blink_rate_bpm=blink_rate_bpm,
            blink_rebound=blink_rebound,
            head_motion_rms=head_motion_rms,
            gaze_x_norm=gaze_x_norm,
            facial_tension=facial_tension,
            gaze_aversion_proxy=gaze_aversion,
            head_rot_vel_dps=rot_vel_dps,
            lip_press_peak=lip_press_peak,
            duchenne_ratio=duchenne_ratio,
            iris_left_xy=iris_l_xy,
            iris_right_xy=iris_r_xy,
            face_bbox_norm=face_bbox,
            quality_ok=True,
        )

    def process_frame(self, packet: FramePacket) -> FaceSample:
        """Run MediaPipe Tasks FaceLandmarker on a FramePacket (or return gated sample)."""
        if self._landmarker is None:
            return FaceSample(
                timestamp_ms=packet.timestamp_ms,
                confidence=0.0,
                quality_ok=False,
            )

        mp_img = self._mp_image_cls(image_format=self._mp_srgb, data=packet.rgb_frame)
        if self._running_mode == "IMAGE":
            result = self._landmarker.detect(mp_img)
        else:
            result = self._landmarker.detect_for_video(mp_img, packet.timestamp_ms)
        if not result.face_landmarks:
            return FaceSample(
                timestamp_ms=packet.timestamp_ms,
                confidence=0.0,
                quality_ok=False,
            )

        lm_list = result.face_landmarks[0]
        pts = np.array([[lm.x, lm.y] for lm in lm_list], dtype=float)
        yaw_deg = 0.0
        pitch_deg = 0.0
        rot_mat: np.ndarray | None = None
        if result.facial_transformation_matrixes:
            mat = np.asarray(result.facial_transformation_matrixes[0], dtype=float)
            if mat.shape[0] >= 3 and mat.shape[1] >= 3:
                rot_mat = mat[:3, :3].copy()
            yaw_deg = float(np.degrees(np.arctan2(mat[0, 2], mat[2, 2])))
            pitch_deg = float(np.degrees(np.arcsin(np.clip(-mat[1, 2], -1.0, 1.0))))

        bs_map: dict[str, float] | None = None
        if getattr(result, "face_blendshapes", None):
            bs_map = {
                str(cat.category_name): float(cat.score) for cat in result.face_blendshapes[0]
            }

        return self.process_landmarks(
            timestamp_ms=packet.timestamp_ms,
            landmarks_xy=pts,
            confidence=0.95,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            blendshape_scores=bs_map,
            rotation_matrix=rot_mat,
        )
