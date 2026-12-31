"""Hysteresis and refractory cooldown gating for calm live alerting.

Prevents single-frame twitches or transient VoIP glitches from triggering
distracting UI alerts during live calls:
- Requires `required_windows` consecutive elevated windows before firing.
- Enforces `cooldown_s` refractory period after an alert fires.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AlertDecision:
    """Output of a single hysteresis gate update."""

    emit_probe_alert: bool
    emit_script_alert: bool
    probe_streak: int
    script_streak: int
    in_probe_cooldown: bool
    in_script_cooldown: bool


class HysteresisGate:
    """Dual-branch consecutive-window hysteresis with refractory cooldown."""

    def __init__(
        self,
        required_windows: int = 3,
        cooldown_s: float = 12.0,
    ) -> None:
        if required_windows < 1:
            raise ValueError("required_windows must be >= 1.")
        if cooldown_s < 0.0:
            raise ValueError("cooldown_s must be >= 0.0.")
        self.required_windows = required_windows
        self.cooldown_ms = int(round(cooldown_s * 1000.0))

        self._probe_streak = 0
        self._script_streak = 0
        self._last_probe_emit_ms: int | None = None
        self._last_script_emit_ms: int | None = None

    def reset(self) -> None:
        """Clear streaks and cooldown timers (e.g., on recalibration)."""
        self._probe_streak = 0
        self._script_streak = 0
        self._last_probe_emit_ms = None
        self._last_script_emit_ms = None

    def update(
        self,
        *,
        timestamp_ms: int,
        probe_elevated: bool,
        script_elevated: bool,
    ) -> AlertDecision:
        """Advance state machine for one scoring window."""
        self._probe_streak = self._probe_streak + 1 if probe_elevated else 0
        self._script_streak = self._script_streak + 1 if script_elevated else 0

        in_probe_cd = (
            self._last_probe_emit_ms is not None
            and (timestamp_ms - self._last_probe_emit_ms) < self.cooldown_ms
        )
        in_script_cd = (
            self._last_script_emit_ms is not None
            and (timestamp_ms - self._last_script_emit_ms) < self.cooldown_ms
        )

        emit_probe = self._probe_streak >= self.required_windows and not in_probe_cd
        emit_script = self._script_streak >= self.required_windows and not in_script_cd

        if emit_probe:
            self._last_probe_emit_ms = timestamp_ms
            self._probe_streak = 0
        if emit_script:
            self._last_script_emit_ms = timestamp_ms
            self._script_streak = 0

        return AlertDecision(
            emit_probe_alert=emit_probe,
            emit_script_alert=emit_script,
            probe_streak=self._probe_streak,
            script_streak=self._script_streak,
            in_probe_cooldown=in_probe_cd,
            in_script_cooldown=in_script_cd,
        )
