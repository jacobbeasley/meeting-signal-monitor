"""Worked literature numbers & preset verification tests (P-01 to P-06)."""

from __future__ import annotations

import pytest

from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    DEFAULT_SCRIPT_CUES,
    EXCLUDED_CUES,
    MODE_PRESETS,
    ChainedBayesianCalculator,
    TurnObservation,
    make_equicorrelated_matrix,
)


def _deception_calc() -> ChainedBayesianCalculator:
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    return ChainedBayesianCalculator(
        DEFAULT_DECEPTION_CUES, make_equicorrelated_matrix(names, 0.30)
    )


def _script_calc() -> ChainedBayesianCalculator:
    names = [s.name for s in DEFAULT_SCRIPT_CUES]
    return ChainedBayesianCalculator(
        DEFAULT_SCRIPT_CUES, make_equicorrelated_matrix(names, 0.20)
    )


def test_p01_per_turn_d_prime() -> None:
    calc = _deception_calc()
    d_multi, d_naive = calc.turn_d_prime()
    assert d_naive == pytest.approx(0.737, abs=0.002)
    assert d_multi == pytest.approx(0.553, abs=0.002)


def test_p02_general_strict_preset() -> None:
    calc = _deception_calc()
    p = MODE_PRESETS["general_strict"]
    m = calc.decision_matrix(prior=p.prior, k_turns=p.k_turns, threshold_prob=p.threshold_prob)
    assert m.sensitivity < 1e-5
    assert m.miss_rate > 0.99999
    assert m.for_rate is not None and m.for_rate == pytest.approx(0.050, abs=0.001)


def test_p03_general_probe_preset() -> None:
    calc = _deception_calc()
    p = MODE_PRESETS["general_probe"]
    m = calc.decision_matrix(prior=p.prior, k_turns=p.k_turns, target_lr=p.target_lr)
    assert m.threshold_prob == pytest.approx(0.073, abs=0.003)
    assert m.sensitivity == pytest.approx(0.324, abs=0.003)
    assert m.miss_rate == pytest.approx(0.676, abs=0.003)
    assert m.false_alarm_rate == pytest.approx(0.156, abs=0.003)
    assert m.ppv == pytest.approx(0.098, abs=0.003)
    assert m.for_rate == pytest.approx(0.040, abs=0.003)


def test_p04_interview_chain_preset() -> None:
    calc = _deception_calc()
    p = MODE_PRESETS["interview_chain"]
    m = calc.decision_matrix(prior=p.prior, k_turns=p.k_turns, target_lr=p.target_lr)
    assert m.d_prime_multi == pytest.approx(0.958, abs=0.003)
    assert m.sensitivity == pytest.approx(0.522, abs=0.003)
    assert m.miss_rate == pytest.approx(0.478, abs=0.003)
    assert m.false_alarm_rate == pytest.approx(0.183, abs=0.003)
    assert m.ppv == pytest.approx(0.487, abs=0.003)
    assert m.for_rate == pytest.approx(0.163, abs=0.003)


def test_p05_script_read_preset() -> None:
    calc = _script_calc()
    p = MODE_PRESETS["script_read"]
    m = calc.decision_matrix(prior=p.prior, k_turns=p.k_turns, threshold_prob=p.threshold_prob)
    assert m.d_prime_multi == pytest.approx(1.988, abs=0.01)
    assert m.sensitivity == pytest.approx(0.715, abs=0.01)
    assert m.false_alarm_rate == pytest.approx(0.078, abs=0.01)
    assert m.ppv == pytest.approx(0.797, abs=0.01)


def test_p06_excluded_cues_zero_contribution() -> None:
    all_specs = list(DEFAULT_DECEPTION_CUES) + list(EXCLUDED_CUES.values())
    corr = make_equicorrelated_matrix([s.name for s in all_specs], 0.25)
    calc_all = ChainedBayesianCalculator(all_specs, corr)
    calc_base = ChainedBayesianCalculator(
        DEFAULT_DECEPTION_CUES,
        make_equicorrelated_matrix([s.name for s in DEFAULT_DECEPTION_CUES], 0.25),
    )

    z_base = {s.name: 1.0 for s in DEFAULT_DECEPTION_CUES}
    z_with_excluded = dict(z_base)
    for ex_name in EXCLUDED_CUES:
        z_with_excluded[ex_name] = 10.0

    r_base = calc_base.score_chain([TurnObservation("t1", z_base)])
    r_all = calc_all.score_chain([TurnObservation("t1", z_with_excluded)])
    assert r_all.total_llr == pytest.approx(r_base.total_llr, abs=1e-12)
    assert r_all.d_prime_multi == pytest.approx(r_base.d_prime_multi, abs=1e-12)
    for ex_name in EXCLUDED_CUES:
        assert r_all.cue_contributions[ex_name] == 0.0
        assert EXCLUDED_CUES[ex_name].enabled is False
        assert EXCLUDED_CUES[ex_name].reliability_rho == 0.0
