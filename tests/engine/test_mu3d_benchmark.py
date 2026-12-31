"""MU3D benchmark harness, filename parsing, zero-leakage within-speaker scoring, and LOSO tuning tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from msm_engine.science.mu3d_benchmark import (
    Mu3dClipFeatures,
    Mu3dClipMeta,
    compute_roc_auc,
    discover_mu3d_clips,
    evaluate_mu3d_corpus,
    parse_mu3d_filename,
    tune_mu3d_parameters,
)
from msm_engine.scoring.bayesian_model import DEFAULT_DECEPTION_CUES, make_equicorrelated_matrix


def test_mu3d_filename_parsing_and_discovery(tmp_path: Path) -> None:
    m1 = parse_mu3d_filename("BF001_1PT.wmv")
    m2 = parse_mu3d_filename("WM014_NL.mp4")
    m3 = parse_mu3d_filename("random_notes.txt")

    assert m1 is not None
    assert m1.speaker_id == "BF001" and m1.valence == "positive" and m1.is_target is False
    assert m2 is not None
    assert m2.speaker_id == "WM014" and m2.valence == "negative" and m2.is_target is True
    assert m3 is None

    for name in ("BF001_1PT.wmv", "BF001_2PL.wmv", "BF001_3NT.wmv", "BF001_4NL.wmv", "ignore.mp4"):
        (tmp_path / name).write_bytes(b"")
    found = discover_mu3d_clips(tmp_path)
    assert len(found) == 4
    assert {c.speaker_id for c in found} == {"BF001"}


def _build_synthetic_mu3d_corpus(
    *, n_speakers: int = 20, signal_strength: float = 1.0, seed: int = 42
) -> list[Mu3dClipFeatures]:
    """Generate a realistic MU3D-structured corpus (4 clips per speaker: PT, PL, NT, NL)
    with large between-speaker baseline differences and correlated within-speaker shifts."""
    rng = np.random.default_rng(seed)
    names = [s.name for s in DEFAULT_DECEPTION_CUES]
    corr = make_equicorrelated_matrix(names, 0.30)
    chol = np.linalg.cholesky(corr)

    clips: list[Mu3dClipFeatures] = []
    for spk_idx in range(n_speakers):
        spk_id = f"BF{spk_idx + 1:03d}"
        # Large speaker-specific baseline offsets (proves within-speaker standardization works!)
        spk_base = rng.uniform(-5.0, 5.0, size=len(names))
        for val_code, valence in (("P", "positive"), ("N", "negative")):
            for ver_code, is_target in (("T", False), ("L", True)):
                noise = rng.standard_normal(len(names)) @ chol.T
                feats: dict[str, float | None] = {}
                for i, spec in enumerate(DEFAULT_DECEPTION_CUES):
                    shift = (
                        signal_strength * spec.direction * spec.attenuated_delta * 1.4
                        if is_target
                        else 0.0
                    )
                    feats[spec.name] = float(spk_base[i] + noise[i] * 0.6 + shift)
                clips.append(
                    Mu3dClipFeatures(
                        meta=Mu3dClipMeta(
                            clip_id=f"{spk_id}_{val_code}{ver_code}",
                            speaker_id=spk_id,
                            valence=valence,
                            is_target=is_target,
                        ),
                        features=feats,
                    )
                )
    return clips


def test_mu3d_within_speaker_evaluation_and_loso_tuning() -> None:
    # 1. Realistic literature single-clip strength (d' ~ 0.55 -> theoretical AUC ~ 0.65)
    lit_corpus = _build_synthetic_mu3d_corpus(n_speakers=25, signal_strength=1.0, seed=42)
    lit_report = tune_mu3d_parameters(lit_corpus, prior=0.50)
    assert lit_report.baseline_metrics.n_speakers == 25
    assert lit_report.baseline_metrics.n_clips_evaluated == 100
    assert lit_report.baseline_metrics.roc_auc > 0.58

    # 2. Strong within-speaker signal despite huge [-5, +5] between-speaker offsets
    strong_corpus = _build_synthetic_mu3d_corpus(n_speakers=25, signal_strength=2.2, seed=42)
    strong_report = tune_mu3d_parameters(strong_corpus, prior=0.50)
    assert strong_report.baseline_metrics.roc_auc > 0.80
    assert strong_report.tuned_metrics.roc_auc > 0.80
    assert strong_report.tuned_metrics.brier_score < 0.22


def test_mu3d_null_corpus_has_no_leakage_chance_auc() -> None:
    """When true signal_strength == 0, leak-free within-speaker evaluation must stay near chance (AUC ~ 0.5)."""
    null_corpus = _build_synthetic_mu3d_corpus(n_speakers=25, signal_strength=0.0, seed=99)
    metrics = evaluate_mu3d_corpus(null_corpus, prior=0.50)
    assert 0.35 <= metrics.roc_auc <= 0.65


def test_compute_roc_auc_exact() -> None:
    assert compute_roc_auc([False, False, True, True], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compute_roc_auc([False, True], [0.5, 0.5]) == pytest.approx(0.5)
