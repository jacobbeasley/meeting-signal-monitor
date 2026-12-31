"""Tests for linguistic CBCA/Reality-Monitoring cues, cross-turn consistency, speaker isolation, and temperature calibration."""

from __future__ import annotations

import numpy as np
import pytest

from msm_engine.capture.diarizer import isolate_dominant_speaker_audio
from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    RobustBaseline,
    fit_temperature_scale,
)
from msm_engine.scoring.linguistic_metrics import (
    check_cross_turn_consistency,
    compute_linguistic_metrics,
)
from msm_engine.scoring.statement_analyzer import StatementGrade, StatementType


def test_linguistic_metrics_cbca_and_pronouns() -> None:
    rich = (
        "Yesterday morning at 8:30 I walked inside the kitchen and saw the red folder "
        "on the table, but I left it there because my phone rang."
    )
    sparse = "The report was submitted and the files were archived and the files were archived."

    m_rich = compute_linguistic_metrics(rich)
    m_sparse = compute_linguistic_metrics(sparse)
    assert m_rich.first_person_ratio is not None and m_sparse.first_person_ratio is not None
    assert m_rich.first_person_ratio > m_sparse.first_person_ratio
    assert m_rich.detail_specificity is not None and m_sparse.detail_specificity is not None
    assert m_rich.detail_specificity > m_sparse.detail_specificity
    assert m_rich.lexical_diversity is not None and m_sparse.lexical_diversity is not None
    assert m_rich.lexical_diversity > m_sparse.lexical_diversity
    assert m_rich.cognitive_complexity is not None and m_rich.cognitive_complexity > 0.0


def test_cross_turn_consistency_detects_negation_and_number_conflicts() -> None:
    def _fact(sid: str, text: str) -> StatementGrade:
        return StatementGrade(
            statement_id=sid,
            start_ms=0,
            end_ms=2000,
            speaker="CANDIDATE",
            text=text,
            statement_type=StatementType.FACT,
            posterior_d=0.5,
            posterior_r=0.2,
            llr=0.0,
            tail_p_value=0.5,
            bh_fdr_pass=False,
            recommendation_label="Baseline Nominal",
        )

    stmts = [
        _fact("S01", "I never met Grant at the Austin hotel."),
        _fact("S02", "I met Grant at the Austin hotel on Tuesday."),
        _fact("S03", "We deployed 3 production clusters in March."),
        _fact("S04", "We deployed 12 production clusters in March."),
    ]
    flags = check_cross_turn_consistency(stmts)
    pairs = {(f.stmt_a_id, f.stmt_b_id) for f in flags}
    assert ("S01", "S02") in pairs
    assert ("S03", "S04") in pairs


def test_isolate_dominant_speaker_audio_separates_bimodal_pitch() -> None:
    sr = 16000
    t_short = np.arange(int(0.6 * sr), dtype=np.float32) / sr
    t_long = np.arange(int(1.2 * sr), dtype=np.float32) / sr
    sil = np.zeros(int(0.5 * sr), dtype=np.float32)

    # Speaker A (interviewer, 110 Hz, shorter) vs Speaker B (witness, 240 Hz, longer)
    spk_a = (0.25 * np.sin(2.0 * np.pi * 110.0 * t_short)).astype(np.float32)
    spk_b = (0.25 * np.sin(2.0 * np.pi * 240.0 * t_long)).astype(np.float32)
    mixed = np.concatenate([spk_a, sil, spk_b, sil, spk_a, sil, spk_b, sil])

    isolated = isolate_dominant_speaker_audio(mixed, sample_rate=sr)
    # Dominant speaker (2.4s total) should be cleanly isolated (< total 3.6s speech)
    assert int(1.8 * sr) <= isolated.size <= int(2.8 * sr)


def test_z_clip_and_temperature_scaling() -> None:
    spec = DEFAULT_DECEPTION_CUES[0]
    rb = RobustBaseline.fit({spec.name: [1.0, 1.1, 0.9, 1.0, 1.05]}, [spec])
    z_unclipped = rb.orient_and_standardize({spec.name: 50.0})[spec.name]
    z_clipped = rb.orient_and_standardize({spec.name: 50.0}, z_clip=3.0)[spec.name]
    assert z_unclipped is not None and z_unclipped > 10.0
    assert z_clipped == pytest.approx(3.0)

    # Overconfident logits -> temperature alpha < 1.0
    alpha = fit_temperature_scale([8.0, 6.0, -7.0, -5.0, 5.0, -6.0], [True, False, False, True, True, False])
    assert 0.15 <= alpha < 0.8
