"""Tests for Fact vs. Opinion statement classification and per-statement Bayesian grading."""

from __future__ import annotations

from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    ChainedBayesianCalculator,
    RobustBaseline,
    make_equicorrelated_matrix,
)
from msm_engine.scoring.statement_analyzer import (
    StatementType,
    classify_statement_text,
    grade_statements,
    split_and_classify_statements,
)


def test_classify_fact_opinion_and_filler() -> None:
    st_fact, _ = classify_statement_text("I graduated from MIT in May 2021 and led 4 engineers.")
    st_op, _ = classify_statement_text("I think it probably feels like a good idea.")
    st_fill, _ = classify_statement_text("Yeah, okay.")

    assert st_fact == StatementType.FACT
    assert st_op == StatementType.OPINION
    assert st_fill == StatementType.FILLER


def test_split_and_grade_statements_guardrails() -> None:
    spans = split_and_classify_statements(
        [
            (0, 6000, "I worked at Acme in 2022. I think the team was probably great."),
            (6500, 9000, "Okay."),
            (9500, 14000, "I never sent that email on Friday."),
        ]
    )
    assert len(spans) == 4
    assert spans[0].statement_type == StatementType.FACT
    assert spans[1].statement_type == StatementType.OPINION
    assert spans[2].statement_type == StatementType.FILLER
    assert spans[3].statement_type == StatementType.FACT
    assert spans[0].end_ms <= spans[1].start_ms

    cues = [s for s in DEFAULT_DECEPTION_CUES if s.name in {"pitch_f0_st", "vocal_tension"}]
    rb = RobustBaseline.fit(
        {"pitch_f0_st": [25.0, 25.2, 24.9, 25.1, 25.0], "vocal_tension": [0.2, 0.22, 0.19, 0.21, 0.2]},
        cues,
    )
    calc = ChainedBayesianCalculator(cues, make_equicorrelated_matrix([s.name for s in cues], 0.3))
    raw_feats = [
        {"pitch_f0_st": 25.1, "vocal_tension": 0.20},  # nominal fact
        {"pitch_f0_st": 31.0, "vocal_tension": 0.90},  # high-load opinion -> muted label
        {"pitch_f0_st": 25.0, "vocal_tension": 0.20},  # filler
        {"pitch_f0_st": 31.5, "vocal_tension": 0.95},  # elevated factual claim
    ]
    grades = grade_statements(spans, raw_feats, baseline=rb, calculator=calc)
    assert len(grades) == 4
    assert grades[1].recommendation_label == "Opinion / Non-Factual"
    assert grades[3].posterior_d > grades[0].posterior_d
    # Scientific naming guardrail: never emit 'lie' or 'truth'
    for g in grades:
        assert "lie" not in g.recommendation_label.lower()
        assert "truth" not in g.recommendation_label.lower()


def test_word_disfluency_metrics() -> None:
    from msm_engine.scoring.statement_analyzer import compute_word_disfluency_metrics

    words = [
        (0, 300, "Um"),
        (700, 1000, "I"),
        (1050, 1400, "actually"),
        (1800, 2200, "went"),
        (2250, 2600, "home"),
    ]
    m = compute_word_disfluency_metrics(words, pause_threshold_ms=250)
    assert m.word_count == 5
    assert m.speech_rate_wps is not None and 1.5 < m.speech_rate_wps < 3.0
    assert m.mid_clause_pause_ratio == 0.5  # 2 of 4 gaps >= 250ms
    assert m.filler_density == 0.4  # "um" and "actually"
