"""Desktop application entrypoint (`msm-desktop`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication

from msm_engine.controller import EngineController
from msm_engine.core.config import load_config
from msm_ui.main_window import MainWindow


def _resolve_styles_path() -> Path:
    """Locate `styles.qss` in both source installs and PyInstaller frozen bundles."""
    local = Path(__file__).with_name("styles.qss")
    if local.is_file():
        return local
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        frozen = Path(str(meipass)) / "msm_ui" / "styles.qss"
        if frozen.is_file():
            return frozen
    return local


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="msm-desktop",
        description="Meeting Signal Monitor v3.0 — Desktop Application",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional TOML config file.")
    parser.add_argument(
        "--save-debug",
        action="store_true",
        help="Explicitly allow raw A/V debug captures (disabled by default).",
    )
    parser.add_argument(
        "--no-global-hotkeys",
        action="store_true",
        help="Disable OS-global modifier hotkeys on startup.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Initialize engine + MainWindow, verify bundled assets, and exit 0 (for CI/packaging checks).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config, save_debug_av=bool(args.save_debug))
    controller = EngineController(config=cfg)

    app = QApplication(sys.argv)
    styles_path = _resolve_styles_path()
    if styles_path.is_file():
        app.setStyleSheet(styles_path.read_text(encoding="utf-8"))

    win = MainWindow(
        controller,
        enable_global_hotkeys=(not args.no_global_hotkeys and not args.smoke_test),
    )
    if args.smoke_test:
        win.show()
        app.processEvents()
        win.close()
        return 0

    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
