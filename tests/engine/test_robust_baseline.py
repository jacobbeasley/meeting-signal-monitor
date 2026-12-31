"""RobustBaseline unit tests (B-01 to B-05 + serialization)."""

from __future__ import annotations

import numpy as np
import pytest

from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    CueSpec,
    RobustBaseline,
    make_equicorrelated_matrix,
)


def test_b01_outlier_immunity() -> None:
    rng = np.random.default_rng(11)
    base = rng.normal(loc=10.0, scale=1.0, size=60).tolist()
    contaminated = base + [30.0, 32.0, 29.0, 35.0, 31.0]
    spec = CueSpec("rt_latency", raw_d=1.0, reliability_rho=0.8, context_kappa=0.8, direction=1)

    rb_clean = RobustBaseline.fit({"rt_latency": base}, [spec])
    rb_dirty = RobustBaseline.fit({"rt_latency": contaminated}, [spec])

    med_shift = abs(rb_dirty.medians["rt_latency"] - rb_clean.medians["rt_latency"])
    mean_shift = abs(float(np.mean(contaminated)) - float(np.mean(base)))
    mad_shift = abs(rb_dirty.scaled_mads["rt_latency"] - rb_clean.scaled_mads["rt_latency"])
    std_shift = abs(float(np.std(contaminated)) - float(np.std(base)))

    assert med_shift < 0.25 * mean_shift
    assert mad_shift < 0.25 * std_shift


def test_b02_mad_floor_enforcement() -> None:
    spec = CueSpec(
        "pitch_f0_st",
        raw_d=0.21,
        reliability_rho=0.8,
        context_kappa=1.0,
        direction=1,
        mad_floor=0.15,
    )
    rb = RobustBaseline.fit({"pitch_f0_st": [25.0] * 30}, [spec])
    assert rb.scaled_mads["pitch_f0_st"] == pytest.approx(0.15, abs=1e-12)


def test_b03_sign_orientation_negative_direction() -> None:
    rb = RobustBaseline.fit(
        {
            "head_rigidity": [1.0, 1.1, 0.9, 1.0, 1.2, 0.8] * 3,
            "msg_duration_s": [5.0, 5.5, 4.5, 5.2, 4.8, 5.1] * 3,
        },
        [s for s in DEFAULT_DECEPTION_CUES if s.name in {"head_rigidity", "msg_duration_s"}],
    )
    z = rb.orient_and_standardize({"head_rigidity": 0.4, "msg_duration_s": 2.0})
    assert z["head_rigidity"] is not None and z["head_rigidity"] > 0.0
    assert z["msg_duration_s"] is not None and z["msg_duration_s"] > 0.0


def test_b04_ledoit_wolf_identity_fallback() -> None:
    specs = DEFAULT_DECEPTION_CUES[:3]
    samples = {s.name: [float(i) for i in range(5)] for s in specs}
    rb = RobustBaseline.fit(samples, specs, min_samples_for_lw=12)
    assert rb.used_identity_fallback is True
    assert np.allclose(rb.corr_matrix, np.eye(3))


def test_b05_ledoit_wolf_recovery_and_json_roundtrip() -> None:
    rng = np.random.default_rng(2026)
    specs = DEFAULT_DECEPTION_CUES
    names = [s.name for s in specs]
    true_r = make_equicorrelated_matrix(names, 0.45)
    chol = np.linalg.cholesky(true_r)
    draws = rng.standard_normal((500, len(names))) @ chol.T

    raw_samples = {
        s.name: (draws[:, i] * s.direction + 5.0).tolist()
        for i, s in enumerate(specs)
    }
    rb = RobustBaseline.fit(raw_samples, specs, min_samples_for_lw=12)
    assert rb.used_identity_fallback is False
    assert float(np.linalg.eigvalsh(rb.corr_matrix).min()) > 0.0

    # Off-diagonal recovery within +-0.10
    p = len(names)
    off_diag = [rb.corr_matrix[i, j] for i in range(p) for j in range(p) if i != j]
    assert np.mean(off_diag) == pytest.approx(0.45, abs=0.10)

    # JSON roundtrip
    restored = RobustBaseline.from_json(rb.to_json())
    assert restored.cue_names == rb.cue_names
    assert restored.medians == rb.medians
    assert restored.scaled_mads == rb.scaled_mads
    assert np.allclose(restored.corr_matrix, rb.corr_matrix)
