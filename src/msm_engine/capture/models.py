"""Model asset manager for MediaPipe FaceLandmarker and ONNX Silero VAD.

Downloads official open model weights on demand into `data/models/` (gitignored)
so live webcam/ROI tracking and ONNX VAD work out-of-the-box without bundling
large binary weights in the repository.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

DEFAULT_MODELS_DIR = Path("data/models")

FACE_LANDMARKER_FILENAME = "face_landmarker.task"
FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

SILERO_VAD_FILENAME = "silero_vad.onnx"
SILERO_VAD_URL = (
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
)


def default_face_landmarker_path(models_dir: Path = DEFAULT_MODELS_DIR) -> Path:
    return models_dir / FACE_LANDMARKER_FILENAME


def default_silero_vad_path(models_dir: Path = DEFAULT_MODELS_DIR) -> Path:
    return models_dir / SILERO_VAD_FILENAME


def find_existing_face_landmarker(models_dir: Path = DEFAULT_MODELS_DIR) -> Path | None:
    p = default_face_landmarker_path(models_dir)
    return p if p.is_file() and p.stat().st_size > 100_000 else None


def find_existing_silero_vad(models_dir: Path = DEFAULT_MODELS_DIR) -> Path | None:
    p = default_silero_vad_path(models_dir)
    return p if p.is_file() and p.stat().st_size > 100_000 else None


def _download_file(url: str, dest: Path, timeout: float = 30.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "MeetingSignalMonitor/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


def ensure_face_landmarker_model(
    models_dir: Path = DEFAULT_MODELS_DIR, *, force: bool = False
) -> Path:
    """Ensure MediaPipe `face_landmarker.task` exists locally, downloading if needed."""
    dest = default_face_landmarker_path(models_dir)
    if not force and dest.is_file() and dest.stat().st_size > 100_000:
        return dest
    return _download_file(FACE_LANDMARKER_URL, dest)


def ensure_silero_vad_model(
    models_dir: Path = DEFAULT_MODELS_DIR, *, force: bool = False
) -> Path:
    """Ensure ONNX `silero_vad.onnx` exists locally, downloading if needed."""
    dest = default_silero_vad_path(models_dir)
    if not force and dest.is_file() and dest.stat().st_size > 100_000:
        return dest
    return _download_file(SILERO_VAD_URL, dest)
