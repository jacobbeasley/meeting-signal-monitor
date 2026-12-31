# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for Meeting Signal Monitor (lean, size-optimized bundle).

Bundles `msm_ui` + `msm_engine` + MediaPipe + ONNX Runtime + PyQt6 + pyqtgraph,
aggressively stripping unused Qt6/PyQt6 modules, translations, pyarrow, and
dev/GPU extras while keeping `PyQt6.QtOpenGL` required by `pyqtgraph`.
"""

from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"

datas = [
    (str(ROOT / "config" / "default.toml"), "config"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "THIRD_PARTY_NOTICES.md"), "."),
    (str(SRC / "msm_ui" / "styles.qss"), "msm_ui"),
    (str(SRC / "msm_engine" / "storage" / "schema.sql"), "msm_engine/storage"),
]
datas += collect_data_files("mediapipe", include_py_files=False)

hiddenimports = (
    collect_submodules("msm_engine")
    + collect_submodules("msm_ui")
    + ["sklearn.utils._typedefs", "sounddevice", "soundfile", "PyQt6.QtOpenGL", "PyQt6.QtOpenGLWidgets"]
)

# Exclude heavy optional ML/GPU stacks, pyarrow, test suites, and unused PyQt6 submodules
excludes = [
    "torch",
    "torchaudio",
    "torchvision",
    "pyannote",
    "faster_whisper",
    "ctranslate2",
    "opensmile",
    "parselmouth",
    "pyarrow",
    "pandas",
    "matplotlib",
    "numba",
    "llvmlite",
    "sympy",
    "huggingface_hub",
    "tokenizers",
    "onnx",
    "tkinter",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "mypy",
    "ruff",
    "numpy.tests",
    "scipy.tests",
    "sklearn.tests",
    "PyQt6.QtQml",
    "PyQt6.QtQuick",
    "PyQt6.QtQuickWidgets",
    "PyQt6.QtQuick3D",
    "PyQt6.Qt3DCore",
    "PyQt6.Qt3DRender",
    "PyQt6.Qt3DInput",
    "PyQt6.Qt3DLogic",
    "PyQt6.Qt3DExtras",
    "PyQt6.QtWebEngineCore",
    "PyQt6.QtWebEngineWidgets",
    "PyQt6.QtWebChannel",
    "PyQt6.QtWebSockets",
    "PyQt6.QtMultimedia",
    "PyQt6.QtMultimediaWidgets",
    "PyQt6.QtSql",
    "PyQt6.QtPdf",
    "PyQt6.QtPdfWidgets",
    "PyQt6.QtDesigner",
    "PyQt6.QtHelp",
    "PyQt6.QtNfc",
    "PyQt6.QtBluetooth",
    "PyQt6.QtPositioning",
    "PyQt6.QtLocation",
    "PyQt6.QtSensors",
    "PyQt6.QtSerialPort",
    "PyQt6.QtRemoteObjects",
    "PyQt6.QtTextToSpeech",
    "PyQt6.QtNetwork",
    "PyQt6.QtPrintSupport",
    "PyQt6.QtTest",
    "PyQt6.QtXml",
    "PyQt6.QtDBus",
    "PyQt6.QtCharts",
    "PyQt6.QtDataVisualization",
]

a = Analysis(
    [str(SRC / "msm_ui" / "main.py")],
    pathex=[str(SRC)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

# Strip unused Qt6 shared libraries, Pillow AVIF codec, and non-English Qt translation packs
_DROP_BINARY_FRAGMENTS = (
    "qt6qml",
    "qt6quick",
    "qt6network",
    "qt6sql",
    "qt6multimedia",
    "qt6pdf",
    "qt6webengine",
    "qt6designer",
    "qt6dbus",
    "qt6xml",
    "qt6printsupport",
    "opengl32sw",
    "pyarrow",
    "arrow.dll",
    "parquet.dll",
    "_avif",
)
a.binaries = [
    entry
    for entry in a.binaries
    if not any(frag in entry[0].lower() for frag in _DROP_BINARY_FRAGMENTS)
]
a.datas = [
    entry
    for entry in a.datas
    if "translations/" not in entry[0].replace("\\", "/").lower()
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MeetingSignalMonitor",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="MeetingSignalMonitor",
)
