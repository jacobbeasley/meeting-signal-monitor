"""Tests for RAM-only LiveStatementBuffer, audio clip slicing, and StatementGrade waterfall math."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from msm_engine.capture.file_source import extract_audio_clip
from msm_engine.capture.live_statements import LiveStatementBuffer, LiveStatementClip
from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    ChainedBayesianCalculator,
    RobustBaseline,
    make_equicorrelated_matrix,
)
from msm_engine.scoring.statement_analyzer import (
    StatementGrade,
    StatementType,
    grade_statements,
    split_and_classify_statements,
)


def test_live_statement_buffer_bounded_ram_only(tmp_path: Path) -> None:
    buf = LiveStatementBuffer(max_items=3)
    for i in range(5):
        g = StatementGrade(
            statement_id=f"L{i:02d}",
            start_ms=i * 1000,
            end_ms=(i + 1) * 1000,
            speaker="LIVE",
            text=f"Statement {i}.",
            statement_type=StatementType.FACT,
            posterior_d=0.4,
            posterior_r=0.2,
            llr=0.5,
            tail_p_value=0.1,
            bh_fdr_pass=False,
            recommendation_label="Baseline Nominal",
        )
        buf.push(LiveStatementClip(grade=g, audio_samples=np.zeros(1600, dtype=np.float32)))

    assert len(buf) == 3
    assert buf.get("L00") is None  # evicted oldest
    assert buf.get("L04") is not None
    assert [g.statement_id for g in buf.list_grades()] == ["L02", "L03", "L04"]
    assert list(tmp_path.iterdir()) == []  # zero disk writes


def test_extract_audio_clip_slicing(tmp_path: Path) -> None:
    sr = 16000
    wav = tmp_path / "clip_test.wav"
    audio = np.linspace(-0.5, 0.5, sr * 2, dtype=np.float32)
    sf.write(str(wav), audio, sr)

    sliced, out_sr = extract_audio_clip(wav, start_ms=500, end_ms=1500, target_sr=16000)
    assert out_sr == 16000
    assert sliced.size == 16000


def test_statement_grade_exact_waterfall_identity() -> None:
    spans = split_and_classify_statements(
        [(0, 4000, "I graduated in 2021. Did you lead the team? I think it was probably fine.")]
    )
    assert [s.statement_type for s in spans] == [
        StatementType.FACT,
        StatementType.QUESTION,
        StatementType.OPINION,
    ]

    cues = [s for s in DEFAULT_DECEPTION_CUES if s.name in {"pitch_f0_st", "vocal_tension"}]
    rb = RobustBaseline.fit(
        {"pitch_f0_st": [25.0, 25.1, 24.9, 25.2], "vocal_tension": [0.2, 0.21, 0.19, 0.22]},
        cues,
    )
    calc = ChainedBayesianCalculator(cues, make_equicorrelated_matrix([c.name for c in cues], 0.3))
    grades = grade_statements(
        spans,
        [{"pitch_f0_st": 28.0, "vocal_tension": 0.6} for _ in spans],
        baseline=rb,
        calculator=calc,
    )
    for g in grades:
        assert g.evaluation is not None
        assert g.classification_reason != ""
        reconstructed = g.prior_logit + sum(g.cue_contributions.values())
        assert reconstructed == pytest.approx(g.total_logit, abs=1e-12)
