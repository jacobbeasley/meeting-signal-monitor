"""Monte Carlo simulation validation tests (S-01 to S-04)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kstest

from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    MODE_PRESETS,
    ChainedBayesianCalculator,
    benjamini_hochberg_fdr,
    make_equicorrelated_matrix,
)


def test_s01_closed_form_vs_empirical_matrix() -> None:
    rng = np.random.default_rng(42)
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    r_mat = make_equicorrelated_matrix(names, 0.30)
    calc = ChainedBayesianCalculator(DEFAULT_DECEPTION_CUES, r_mat)

    preset = MODE_PRESETS["interview_chain"]
    matrix = calc.decision_matrix(
        prior=preset.prior, k_turns=preset.k_turns, target_lr=preset.target_lr
    )
    delta = np.array([s.attenuated_delta for s in DEFAULT_DECEPTION_CUES], dtype=float)
    w = np.linalg.solve(r_mat, delta)
    shift = 0.5 * float(np.dot(w, delta))

    n = 50_000
    k_turns = preset.k_turns
    d_true = rng.random(n) < preset.prior
    chol = np.linalg.cholesky(r_mat)

    # Sum LLR across k_turns independent draws per sample
    total_llr = np.zeros(n, dtype=float)
    for _ in range(k_turns):
        z = rng.standard_normal((n, len(names))) @ chol.T
        z[d_true] += delta
        total_llr += z @ w - shift

    alerts = total_llr >= matrix.required_llr
    emp_sens = float(np.mean(alerts[d_true]))
    emp_miss = 1.0 - emp_sens
    emp_fa = float(np.mean(alerts[~d_true]))
    emp_ppv = float(np.mean(d_true[alerts]))
    emp_for = float(np.mean(d_true[~alerts]))

    assert emp_sens == pytest.approx(matrix.sensitivity, abs=0.01)
    assert emp_miss == pytest.approx(matrix.miss_rate, abs=0.01)
    assert emp_fa == pytest.approx(matrix.false_alarm_rate, abs=0.01)
    assert matrix.ppv is not None and emp_ppv == pytest.approx(matrix.ppv, abs=0.01)
    assert matrix.for_rate is not None and emp_for == pytest.approx(matrix.for_rate, abs=0.01)


def test_s02_global_null_fdr_control() -> None:
    rng = np.random.default_rng(123)
    d_prime = 0.553
    n_sessions = 1_000
    m_turns = 20

    false_discoveries = 0
    for _ in range(n_sessions):
        llrs = rng.normal(loc=-0.5 * d_prime * d_prime, scale=d_prime, size=m_turns)
        p_vals = [ChainedBayesianCalculator.llr_to_null_p_value(float(x), d_prime) for x in llrs]
        rejected = benjamini_hochberg_fdr(p_vals, q=0.05)
        if any(rejected):
            false_discoveries += 1

    fdr_empirical = false_discoveries / n_sessions
    assert fdr_empirical <= 0.06


def test_s03_uniformity_of_null_p_values() -> None:
    rng = np.random.default_rng(7)
    d_prime = 0.75
    llrs = rng.normal(loc=-0.5 * d_prime * d_prime, scale=d_prime, size=10_000)
    p_vals = np.array(
        [ChainedBayesianCalculator.llr_to_null_p_value(float(x), d_prime) for x in llrs]
    )
    stat = kstest(p_vals, "uniform")
    assert stat.pvalue > 0.01


def test_s04_heavy_tail_student_t_stress_test() -> None:
    """Verify heavy-tailed noise remains numerically finite and bounded."""
    rng = np.random.default_rng(99)
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    r_mat = make_equicorrelated_matrix(names, 0.30)
    calc = ChainedBayesianCalculator(DEFAULT_DECEPTION_CUES, r_mat)
    preset = MODE_PRESETS["interview_chain"]
    matrix = calc.decision_matrix(
        prior=preset.prior, k_turns=preset.k_turns, target_lr=preset.target_lr
    )
    delta = np.array([s.attenuated_delta for s in DEFAULT_DECEPTION_CUES], dtype=float)
    w = np.linalg.solve(r_mat, delta)
    shift = 0.5 * float(np.dot(w, delta))
    chol = np.linalg.cholesky(r_mat)

    n = 20_000
    df = 4.0
    # Scale Student-t(df=4) to unit variance: Var(t_df) = df / (df - 2) = 2
    scale = 1.0 / np.sqrt(df / (df - 2.0))
    d_true = rng.random(n) < preset.prior
    total_llr = np.zeros(n, dtype=float)
    for _ in range(preset.k_turns):
        z = (rng.standard_t(df, size=(n, len(names))) * scale) @ chol.T
        z[d_true] += delta
        total_llr += z @ w - shift

    alerts = total_llr >= matrix.required_llr
    emp_sens = float(np.mean(alerts[d_true]))
    emp_fa = float(np.mean(alerts[~d_true]))
    assert 0.35 < emp_sens < 0.70
    assert 0.05 < emp_fa < 0.30
