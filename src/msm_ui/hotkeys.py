"""Safe OS-global modifier hotkeys (toggleable in Settings) with Qt main-thread dispatch.

AGENTS.md guardrail: NEVER binds bare Space globally at the OS level.
Uses modifier combinations only:
- Ctrl+Shift+Q -> Mark Probe
- Ctrl+Shift+M -> Toggle Compact Corner Pill

Emits Qt signals so callbacks from pynput's background thread are safely
marshalled onto the Qt main GUI thread.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QObject, pyqtSignal


class GlobalHotkeyManager(QObject):
    """Optional pynput GlobalHotKeys wrapper with thread-safe Qt signal marshalling."""

    probe_triggered = pyqtSignal()
    toggle_pill_triggered = pyqtSignal()

    def __init__(
        self,
        *,
        on_probe: Callable[[], None],
        on_toggle_pill: Callable[[], None],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.probe_triggered.connect(on_probe)
        self.toggle_pill_triggered.connect(on_toggle_pill)
        self._listener: Any = None
        self._enabled = False

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        if enabled == self._enabled:
            return
        if enabled:
            self.start()
        else:
            self.stop()

    def start(self) -> bool:
        if self._listener is not None:
            return True
        try:
            from pynput import keyboard

            self._listener = keyboard.GlobalHotKeys(
                {
                    "<ctrl>+<shift>+q": self.probe_triggered.emit,
                    "<ctrl>+<shift>+m": self.toggle_pill_triggered.emit,
                }
            )
            self._listener.start()
            self._enabled = True
            return True
        except Exception:
            self._listener = None
            self._enabled = False
            return False

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None
        self._enabled = False
