"""Mathematical identity & algebraic invariant tests (M-01 to M-12)."""

from __future__ import annotations

import math

import pytest

from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    ChainedBayesianCalculator,
    TurnObservation,
    logit,
    make_equicorrelated_matrix,
    norm_cdf,
    sigmoid,
)


def _make_calc(r: float = 0.30) -> ChainedBayesianCalculator:
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    return ChainedBayesianCalculator(
        DEFAULT_DECEPTION_CUES,
        make_equicorrelated_matrix(names, r),
        default_prior=0.25,
    )


def test_m01_sigmoid_logit_roundtrip_and_overflow() -> None:
    for p in (1e-9, 0.05, 0.25, 0.5, 0.999999):
        assert sigmoid(logit(p)) == pytest.approx(p, rel=1e-9, abs=1e-12)
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) == 0.0


def test_m02_norm_cdf_known_quantiles() -> None:
    assert norm_cdf(0.0) == pytest.approx(0.5, abs=1e-12)
    assert norm_cdf(1.9599639845) == pytest.approx(0.975, abs=1e-7)
    for x in (-3.2, -1.0, 0.4, 2.5):
        assert norm_cdf(-x) + norm_cdf(x) == pytest.approx(1.0, abs=1e-12)


def test_m03_naive_bayes_reduction_at_zero_corr() -> None:
    calc = _make_calc(r=0.0)
    obs = TurnObservation(
        turn_id="t1",
        oriented_z={s.name: 1.2 for s in DEFAULT_DECEPTION_CUES},
    )
    res = calc.score_chain([obs])
    assert res.total_llr == pytest.approx(res.naive_total_llr, abs=1e-12)
    assert res.correlation_discount == pytest.approx(0.0, abs=1e-12)
    assert res.d_prime_multi == pytest.approx(res.d_prime_naive, abs=1e-12)


def test_m04_exact_additive_decomposition() -> None:
    calc = _make_calc(r=0.35)
    obs1 = TurnObservation(
        turn_id="t1",
        oriented_z={
            "rt_latency": 2.1,
            "blink_rebound": None,
            "head_rigidity": 0.9,
            "pitch_f0_st": -0.4,
            "vocal_tension": 1.3,
            "msg_duration_s": 0.5,
        },
    )
    obs2 = TurnObservation(
        turn_id="t2",
        oriented_z={"rt_latency": 0.7, "pitch_f0_st": 1.5, "msg_duration_s": -0.2},
    )
    res = calc.score_chain([obs1, obs2], posterior_script=0.72, script_coupling_lambda=0.4)
    reconstructed = (
        res.prior_logit + sum(res.cue_contributions.values()) + res.script_coupling_logit
    )
    assert reconstructed == pytest.approx(res.total_logit, abs=1e-12)


def test_m05_posterior_complement_and_union() -> None:
    calc = _make_calc(r=0.30)
    obs = TurnObservation(turn_id="t1", oriented_z={"rt_latency": 2.0, "vocal_tension": 1.0})
    res = calc.score_chain([obs], posterior_script=0.60)
    assert res.posterior_d + res.posterior_truth == pytest.approx(1.0, abs=1e-12)
    expected_union = 0.60 + (1.0 - 0.60) * res.posterior_d
    assert res.integrity_union == pytest.approx(expected_union, abs=1e-12)
    assert max(res.posterior_d, 0.60) <= res.integrity_union <= min(1.0, res.posterior_d + 0.60)


def test_m06_symmetry_of_zero_evidence_llr() -> None:
    calc = _make_calc(r=0.30)
    midpoint = {s.name: 0.5 * s.attenuated_delta for s in DEFAULT_DECEPTION_CUES}
    res = calc.score_chain([TurnObservation(turn_id="mid", oriented_z=midpoint)], prior=0.25)
    assert res.total_llr == pytest.approx(0.0, abs=1e-12)
    assert res.posterior_d == pytest.approx(0.25, abs=1e-12)


def test_m07_turn_order_invariance_iid_chain() -> None:
    calc = _make_calc(r=0.30)
    o1 = TurnObservation(turn_id="1", oriented_z={"rt_latency": 1.4, "pitch_f0_st": 0.3})
    o2 = TurnObservation(turn_id="2", oriented_z={"head_rigidity": 2.0, "msg_duration_s": 0.8})
    o3 = TurnObservation(turn_id="3", oriented_z={"blink_rebound": -0.5, "vocal_tension": 1.1})
    r_a = calc.score_chain([o1, o2, o3])
    r_b = calc.score_chain([o3, o1, o2])
    assert r_a.total_llr == pytest.approx(r_b.total_llr, abs=1e-12)
    assert r_a.posterior_d == pytest.approx(r_b.posterior_d, abs=1e-12)
    assert r_a.d_prime_multi == pytest.approx(r_b.d_prime_multi, abs=1e-12)


def test_m08_matrix_probability_conservation() -> None:
    calc = _make_calc(r=0.30)
    m = calc.decision_matrix(prior=0.25, k_turns=3, target_lr=1.5)
    assert m.sensitivity + m.miss_rate == pytest.approx(1.0, abs=1e-12)
    assert m.false_alarm_rate + m.specificity == pytest.approx(1.0, abs=1e-12)
    assert m.unconditional_hit + m.unconditional_miss + m.unconditional_fa + m.unconditional_cr == pytest.approx(
        1.0, abs=1e-12
    )
    assert m.unconditional_hit + m.unconditional_miss == pytest.approx(m.prior, abs=1e-12)
    assert m.ppv is not None and m.fdr is not None
    assert m.ppv + m.fdr == pytest.approx(1.0, abs=1e-12)
    assert m.for_rate is not None and m.npv is not None
    assert m.for_rate + m.npv == pytest.approx(1.0, abs=1e-12)


def test_m09_monotonic_threshold_and_prior() -> None:
    calc = _make_calc(r=0.30)
    m_low = calc.decision_matrix(prior=0.25, k_turns=3, threshold_prob=0.20)
    m_high = calc.decision_matrix(prior=0.25, k_turns=3, threshold_prob=0.60)
    assert m_high.sensitivity < m_low.sensitivity
    assert m_high.false_alarm_rate < m_low.false_alarm_rate
    assert m_high.miss_rate > m_low.miss_rate
    assert m_high.specificity > m_low.specificity

    # Raising prior at fixed target_lr keeps sens/fa fixed and raises PPV
    m_p1 = calc.decision_matrix(prior=0.10, k_turns=3, target_lr=1.5)
    m_p2 = calc.decision_matrix(prior=0.40, k_turns=3, target_lr=1.5)
    assert m_p1.ppv is not None and m_p2.ppv is not None
    assert m_p2.ppv > m_p1.ppv


def test_m10_monotonic_k_turn_chaining() -> None:
    calc = _make_calc(r=0.30)
    d1 = calc.decision_matrix(k_turns=1).d_prime_multi
    d3 = calc.decision_matrix(k_turns=3).d_prime_multi
    d5 = calc.decision_matrix(k_turns=5).d_prime_multi
    assert d3 == pytest.approx(math.sqrt(3.0) * d1, rel=1e-12)
    assert d5 == pytest.approx(math.sqrt(5.0) * d1, rel=1e-12)


def test_m11_roc_endpoints_and_monotonicity() -> None:
    pts_zero = ChainedBayesianCalculator.roc_curve_points(0.0, n_points=51)
    assert pts_zero[0] == (0.0, 0.0)
    assert pts_zero[-1] == (1.0, 1.0)
    for fa, sens in pts_zero:
        assert sens == pytest.approx(fa, abs=1e-12)

    pts_low = ChainedBayesianCalculator.roc_curve_points(0.6, n_points=51)
    pts_high = ChainedBayesianCalculator.roc_curve_points(1.5, n_points=51)
    for (fa1, s1), (fa2, s2) in zip(pts_low, pts_low[1:], strict=False):
        assert fa2 >= fa1 - 1e-12
        assert s2 >= s1 - 1e-12
    for (_, sl), (_, sh) in zip(pts_low[1:-1], pts_high[1:-1], strict=True):
        assert sh > sl


def test_m12_null_p_value_calibration_exact() -> None:
    dp = 0.95
    assert ChainedBayesianCalculator.llr_to_null_p_value(-0.5 * dp * dp, dp) == pytest.approx(
        0.5, abs=1e-12
    )
    assert ChainedBayesianCalculator.llr_to_null_p_value(20.0, dp) < 1e-6
    assert ChainedBayesianCalculator.llr_to_null_p_value(1.0, 0.0) == 1.0
