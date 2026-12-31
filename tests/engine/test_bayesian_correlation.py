"""Correlation penalty & missing-cue marginalization tests (C-01 to C-06)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    ChainedBayesianCalculator,
    CueSpec,
    TurnObservation,
    make_equicorrelated_matrix,
)


def test_c01_positive_equicorrelation_reduces_d_prime() -> None:
    # Equal-weight positive cues strictly decrease across r = 0.0 -> 0.3 -> 0.6
    eq_specs = [
        CueSpec(f"cue_{i}", raw_d=0.4, reliability_rho=1.0, context_kappa=1.0, direction=1)
        for i in range(6)
    ]
    eq_names = [s.name for s in eq_specs]
    e0, _ = ChainedBayesianCalculator(eq_specs, make_equicorrelated_matrix(eq_names, 0.0)).turn_d_prime()
    e3, _ = ChainedBayesianCalculator(eq_specs, make_equicorrelated_matrix(eq_names, 0.3)).turn_d_prime()
    e6, _ = ChainedBayesianCalculator(eq_specs, make_equicorrelated_matrix(eq_names, 0.6)).turn_d_prime()
    assert e0 > e3 > e6

    # Heterogeneous DEFAULT_DECEPTION_CUES are also strictly discounted vs. Naive Bayes (r=0)
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    d0, _ = ChainedBayesianCalculator(
        DEFAULT_DECEPTION_CUES, make_equicorrelated_matrix(names, 0.0)
    ).turn_d_prime()
    d3, _ = ChainedBayesianCalculator(
        DEFAULT_DECEPTION_CUES, make_equicorrelated_matrix(names, 0.3)
    ).turn_d_prime()
    d6, _ = ChainedBayesianCalculator(
        DEFAULT_DECEPTION_CUES, make_equicorrelated_matrix(names, 0.6)
    ).turn_d_prime()
    assert d0 > d3 and d0 > d6


def test_c02_high_redundancy_duplicate_cue() -> None:
    c1 = CueSpec("pitch_a", raw_d=0.4, reliability_rho=0.8, context_kappa=1.0, direction=1)
    c2 = CueSpec("pitch_b", raw_d=0.4, reliability_rho=0.8, context_kappa=1.0, direction=1)
    single = ChainedBayesianCalculator([c1], np.array([[1.0]])).turn_d_prime()[0]
    dup = ChainedBayesianCalculator(
        [c1, c2], np.array([[1.0, 0.99], [0.99, 1.0]])
    ).turn_d_prime()[0]
    assert dup - single < 0.005


def test_c03_exact_missing_cue_marginalization() -> None:
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    corr = make_equicorrelated_matrix(names, 0.35)
    calc_full = ChainedBayesianCalculator(DEFAULT_DECEPTION_CUES, corr)

    # Drop blink_rebound (None) and vocal_tension (quality_gate=False)
    obs_full = TurnObservation(
        turn_id="t1",
        oriented_z={
            "rt_latency": 1.8,
            "blink_rebound": None,
            "head_rigidity": 0.6,
            "pitch_f0_st": 1.1,
            "vocal_tension": 5.0,
            "msg_duration_s": -0.3,
        },
        quality_gates={"vocal_tension": False},
    )
    res_full = calc_full.score_chain([obs_full])

    kept = [s for s in DEFAULT_DECEPTION_CUES if s.name not in {"blink_rebound", "vocal_tension"}]
    calc_sub = ChainedBayesianCalculator(
        kept, make_equicorrelated_matrix([s.name for s in kept], 0.35)
    )
    obs_sub = TurnObservation(
        turn_id="t1",
        oriented_z={
            "rt_latency": 1.8,
            "head_rigidity": 0.6,
            "pitch_f0_st": 1.1,
            "msg_duration_s": -0.3,
        },
    )
    res_sub = calc_sub.score_chain([obs_sub])
    assert res_full.total_llr == pytest.approx(res_sub.total_llr, abs=1e-12)
    assert res_full.d_prime_multi == pytest.approx(res_sub.d_prime_multi, abs=1e-12)

    # Confirm it does NOT match zero-imputation
    obs_zero = TurnObservation(
        turn_id="t1",
        oriented_z={
            "rt_latency": 1.8,
            "blink_rebound": 0.0,
            "head_rigidity": 0.6,
            "pitch_f0_st": 1.1,
            "vocal_tension": 0.0,
            "msg_duration_s": -0.3,
        },
    )
    res_zero = calc_full.score_chain([obs_zero])
    assert abs(res_full.total_llr - res_zero.total_llr) > 1e-3


def test_c04_sherman_morrison_analytical_check() -> None:
    r = 0.37
    p = len(DEFAULT_DECEPTION_CUES)
    deltas = np.array([s.attenuated_delta for s in DEFAULT_DECEPTION_CUES], dtype=float)
    d2_analytic = (1.0 / (1.0 - r)) * (
        float(np.sum(deltas * deltas))
        - (r / (1.0 + (p - 1) * r)) * (float(np.sum(deltas)) ** 2)
    )
    calc = ChainedBayesianCalculator(
        DEFAULT_DECEPTION_CUES,
        make_equicorrelated_matrix([s.name for s in DEFAULT_DECEPTION_CUES], r),
    )
    d_multi, _ = calc.turn_d_prime()
    assert d_multi == pytest.approx(math.sqrt(d2_analytic), abs=1e-12)


def test_c05_mixed_availability_across_turns() -> None:
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    calc = ChainedBayesianCalculator(
        DEFAULT_DECEPTION_CUES, make_equicorrelated_matrix(names, 0.30)
    )
    # Turn 1: audio cues only; Turn 2: video cues only
    t1 = TurnObservation(
        turn_id="audio_only",
        oriented_z={"rt_latency": 1.0, "pitch_f0_st": 0.8, "vocal_tension": 0.5, "msg_duration_s": 0.9},
    )
    t2 = TurnObservation(
        turn_id="video_only",
        oriented_z={"blink_rebound": 1.2, "head_rigidity": 0.7},
    )
    res = calc.score_chain([t1, t2])
    d1, _ = calc.turn_d_prime(("rt_latency", "pitch_f0_st", "vocal_tension", "msg_duration_s"))
    d2, _ = calc.turn_d_prime(("blink_rebound", "head_rigidity"))
    assert res.d_prime_multi ** 2 == pytest.approx(d1 * d1 + d2 * d2, abs=1e-12)


def test_c06_script_coupling_off_vs_on() -> None:
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    calc = ChainedBayesianCalculator(
        DEFAULT_DECEPTION_CUES, make_equicorrelated_matrix(names, 0.30)
    )
    obs = [TurnObservation("t1", {"rt_latency": 1.0})]
    r_low = calc.score_chain(obs, posterior_script=0.10, script_coupling_lambda=0.0)
    r_high = calc.score_chain(obs, posterior_script=0.90, script_coupling_lambda=0.0)
    assert r_low.posterior_d == pytest.approx(r_high.posterior_d, abs=1e-12)

    r_coupled = calc.score_chain(obs, posterior_script=0.90, script_coupling_lambda=0.8)
    assert r_coupled.total_logit - r_high.total_logit == pytest.approx(0.8 * (0.90 - 0.5), abs=1e-12)
