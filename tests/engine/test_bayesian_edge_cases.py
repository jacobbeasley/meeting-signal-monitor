"""Boundary, edge-case & naming guardrail tests (E-01 to E-09)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    ChainedBayesianCalculator,
    TurnObservation,
    benjamini_hochberg_fdr,
    cov_to_corr_spd,
    logit,
    make_equicorrelated_matrix,
)


def _calc() -> ChainedBayesianCalculator:
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    return ChainedBayesianCalculator(
        DEFAULT_DECEPTION_CUES, make_equicorrelated_matrix(names, 0.30)
    )


def test_e01_invalid_probability_inputs() -> None:
    for bad in (0.0, 1.0, -0.1, 1.2):
        with pytest.raises(ValueError):
            logit(bad)
        with pytest.raises(ValueError):
            _calc().decision_matrix(prior=bad)


def test_e02_both_threshold_and_target_lr_rejected() -> None:
    with pytest.raises(ValueError):
        _calc().decision_matrix(threshold_prob=0.4, target_lr=1.5)


def test_e03_non_pd_equicorrelation_rejected() -> None:
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    with pytest.raises(ValueError):
        make_equicorrelated_matrix(names, -0.5)


def test_e04_empty_or_all_gated_observations() -> None:
    calc = _calc()
    res_empty = calc.score_chain([], prior=0.25)
    assert res_empty.posterior_d == pytest.approx(0.25, abs=1e-12)
    assert res_empty.d_prime_multi == 0.0

    obs_none = TurnObservation("t1", {s.name: None for s in DEFAULT_DECEPTION_CUES})
    res_none = calc.score_chain([obs_none], prior=0.25)
    assert res_none.posterior_d == pytest.approx(0.25, abs=1e-12)
    assert res_none.d_prime_multi == 0.0

    obs_gated = TurnObservation(
        "t2",
        {s.name: 3.0 for s in DEFAULT_DECEPTION_CUES},
        quality_gates={s.name: False for s in DEFAULT_DECEPTION_CUES},
    )
    res_gated = calc.score_chain([obs_gated], prior=0.25)
    assert res_gated.posterior_d == pytest.approx(0.25, abs=1e-12)
    assert res_gated.d_prime_multi == 0.0


def test_e05_nan_and_inf_gated_safely() -> None:
    calc = _calc()
    obs = TurnObservation(
        "t1",
        {
            "rt_latency": math.nan,
            "blink_rebound": math.inf,
            "head_rigidity": -math.inf,
            "pitch_f0_st": 1.0,
        },
    )
    res = calc.score_chain([obs])
    assert math.isfinite(res.total_logit)
    assert res.active_cues_per_turn == (("pitch_f0_st",),)


def test_e06_zero_discriminability_ppv_none() -> None:
    calc = _calc()
    m = calc.decision_matrix(prior=0.25, threshold_prob=0.50, active_cues_per_turn=[[]])
    assert m.d_prime_multi == 0.0
    assert m.sensitivity == 0.0
    assert m.false_alarm_rate == 0.0
    assert m.ppv is None
    assert m.fdr is None


def test_e07_near_singular_corr_lifted_spd() -> None:
    singular = np.ones((3, 3), dtype=float)
    spd = cov_to_corr_spd(singular)
    eigvals = np.linalg.eigvalsh(spd)
    assert float(eigvals.min()) > 0.0
    assert np.allclose(np.diag(spd), 1.0)


def test_e08_bh_fdr_edge_cases() -> None:
    assert benjamini_hochberg_fdr([]) == []
    assert benjamini_hochberg_fdr([0.0, 0.0, 0.0], q=0.05) == [True, True, True]
    assert benjamini_hochberg_fdr([1.0, 1.0, 1.0], q=0.05) == [False, False, False]
    with pytest.raises(ValueError):
        benjamini_hochberg_fdr([-0.01])
    with pytest.raises(ValueError):
        benjamini_hochberg_fdr([1.01])
    with pytest.raises(ValueError):
        benjamini_hochberg_fdr([0.02], q=1.0)


def test_e09_recommendation_label_forbids_lie() -> None:
    """AGENTS.md guardrail: 'lie' must never appear in recommendation_label."""
    calc = _calc()
    cases = [
        (TurnObservation("low", {"rt_latency": -2.0}), 0.10),
        (TurnObservation("high_d", {"rt_latency": 5.0, "blink_rebound": 4.0}), 0.10),
        (TurnObservation("low_d_high_r", {"rt_latency": -2.0}), 0.85),
        (TurnObservation("both_high", {"rt_latency": 5.0, "blink_rebound": 4.0}), 0.85),
    ]
    labels = set()
    for obs, p_script in cases:
        res = calc.score_chain([obs], prior=0.25, target_lr=1.5, posterior_script=p_script)
        assert "lie" not in res.recommendation_label.lower()
        assert "truth" not in res.recommendation_label.lower()
        assert "deceptive" not in res.recommendation_label.lower()
        labels.add(res.recommendation_label)
    assert labels == {
        "Baseline Nominal",
        "Follow-Up Probe Suggested",
        "High Script-Read Pattern",
        "Elevated Combined Integrity Signal",
    }

    # 3-state Uncertain / Insufficient Signal band when |LLR| < margin
    low_ev = calc.score_chain(
        [TurnObservation("weak", {"rt_latency": 0.25})],
        prior=0.25,
        target_lr=1.5,
        uncertainty_llr_margin=0.40,
    )
    assert low_ev.recommendation_label == "Uncertain / Insufficient Signal"
    assert "lie" not in low_ev.recommendation_label.lower()


def test_e10_two_tier_signal_ladder_preserves_raw_probability() -> None:
    """2-tier ladder separates Moderate (Follow-Up Probe) from Strong Elevated Signal without altering P(D|E)."""
    calc = _calc()
    obs_mid = TurnObservation("mid", {"rt_latency": 3.5, "blink_rebound": 1.0})
    obs_high = TurnObservation("high", {"rt_latency": 6.0, "blink_rebound": 4.0, "pitch_f0_st": 3.0})

    # Raw posterior_d must be identical with or without tiered UI thresholds
    base_mid = calc.score_chain([obs_mid], prior=0.25, target_lr=1.5)
    tiered_mid = calc.score_chain(
        [obs_mid],
        prior=0.25,
        target_lr=1.5,
        moderate_threshold_prob=0.55,
        strong_threshold_prob=0.75,
        uncertainty_llr_margin=0.40,
    )
    assert tiered_mid.posterior_d == pytest.approx(base_mid.posterior_d, abs=1e-12)
    assert 0.55 <= tiered_mid.posterior_d < 0.75
    assert tiered_mid.recommendation_label == "Follow-Up Probe Suggested"

    base_high = calc.score_chain([obs_high], prior=0.25, target_lr=1.5)
    tiered_high = calc.score_chain(
        [obs_high],
        prior=0.25,
        target_lr=1.5,
        moderate_threshold_prob=0.55,
        strong_threshold_prob=0.75,
        uncertainty_llr_margin=0.40,
    )
    assert tiered_high.posterior_d == pytest.approx(base_high.posterior_d, abs=1e-12)
    assert tiered_high.posterior_d >= 0.75
    assert tiered_high.recommendation_label == "Strong Elevated Signal"
    assert "lie" not in tiered_high.recommendation_label.lower()
    assert "truth" not in tiered_high.recommendation_label.lower()
    assert "deceptive" not in tiered_high.recommendation_label.lower()
