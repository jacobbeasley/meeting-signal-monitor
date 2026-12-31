"""Automated architectural boundary enforcement tests (AGENTS.md Section 2)."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = ROOT / "src" / "msm_engine"
UI_DIR = ROOT / "src" / "msm_ui"

FORBIDDEN_IN_ENGINE = {"PyQt6", "PySide6", "pyqtgraph", "msm_ui"}
FORBIDDEN_IN_UI = {"sqlite3", "sklearn", "ruptures", "mediapipe", "opensmile", "parselmouth", "av"}


def _imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_engine_has_zero_ui_or_qt_imports() -> None:
    violations: list[str] = []
    for py_file in sorted(ENGINE_DIR.rglob("*.py")):
        bad = _imported_roots(py_file) & FORBIDDEN_IN_ENGINE
        if bad:
            violations.append(f"{py_file.relative_to(ROOT)} imports {sorted(bad)}")
    assert not violations, "msm_engine must never import UI/Qt packages:\n" + "\n".join(violations)


def test_ui_never_implements_sql_or_ml_directly() -> None:
    violations: list[str] = []
    for py_file in sorted(UI_DIR.rglob("*.py")):
        bad = _imported_roots(py_file) & FORBIDDEN_IN_UI
        if bad:
            violations.append(f"{py_file.relative_to(ROOT)} imports {sorted(bad)}")
    assert not violations, "msm_ui must delegate SQL/ML/DSP to msm_engine:\n" + "\n".join(
        violations
    )
