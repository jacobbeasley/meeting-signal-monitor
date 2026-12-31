"""Hysteresis and refractory cooldown tests."""

from __future__ import annotations

import pytest

from msm_engine.scoring.hysteresis import HysteresisGate


def test_hysteresis_requires_consecutive_windows_and_cooldown() -> None:
    gate = HysteresisGate(required_windows=3, cooldown_s=12.0)

    # 2 elevated windows followed by nominal -> no alert
    d1 = gate.update(timestamp_ms=1_000, probe_elevated=True, script_elevated=False)
    d2 = gate.update(timestamp_ms=2_000, probe_elevated=True, script_elevated=False)
    d3 = gate.update(timestamp_ms=3_000, probe_elevated=False, script_elevated=False)
    assert not d1.emit_probe_alert and not d2.emit_probe_alert and not d3.emit_probe_alert
    assert d3.probe_streak == 0

    # 3 consecutive elevated windows -> fires on 3rd
    assert not gate.update(timestamp_ms=4_000, probe_elevated=True, script_elevated=False).emit_probe_alert
    assert not gate.update(timestamp_ms=5_000, probe_elevated=True, script_elevated=False).emit_probe_alert
    fired = gate.update(timestamp_ms=6_000, probe_elevated=True, script_elevated=False)
    assert fired.emit_probe_alert is True

    # Inside 12s refractory cooldown (at 10s, 11s, 12s -> only 6s elapsed) -> suppressed
    for ts in (10_000, 11_000, 12_000):
        sup = gate.update(timestamp_ms=ts, probe_elevated=True, script_elevated=False)
        assert sup.emit_probe_alert is False
        assert sup.in_probe_cooldown is True

    # After 12s cooldown (18_000 ms = 6_000 + 12_000) -> fires again
    after = gate.update(timestamp_ms=18_000, probe_elevated=True, script_elevated=False)
    assert after.emit_probe_alert is True


def test_hysteresis_invalid_params() -> None:
    with pytest.raises(ValueError):
        HysteresisGate(required_windows=0)
    with pytest.raises(ValueError):
        HysteresisGate(cooldown_s=-1.0)
