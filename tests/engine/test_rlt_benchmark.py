"""Real-Life Trial (RLT) 121-clip audiovisual benchmark tests.

Fast synthetic tests always run in CI with zero network access.
The full 249 MB external Real-Life Trial download & 121-clip benchmark is gated
behind `MSM_RUN_RLT=1` so contributors and CI do not trigger a 249 MB download
on every `pytest` run.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from msm_engine.science.rlt_benchmark import (
    DEFAULT_RLT_DIR,
    RltClipFeatures,
    RltClipMeta,
    discover_rlt_clips,
    ensure_rlt_dataset,
    evaluate_rlt_corpus,
    run_rlt_benchmark,
)


def test_rlt_data_directory_is_gitignored() -> None:
    res = subprocess.run(
        ["git", "check-ignore", "-q", "data/rlt/RealLifeDeceptionDetection.2016.zip"],
        check=False,
    )
    assert res.returncode == 0, "data/rlt/ videos MUST remain gitignored!"


def test_rlt_evaluator_synthetic_corpus_offline() -> None:
    """Fast zero-network CI test validating stratified 5-fold CV + nested Platt pipeline."""
    rng = np.random.default_rng(123)
    synthetic: list[RltClipFeatures] = []
    for i in range(40):
        is_dec = i < 20
        shift = 1.2 if is_dec else 0.0
        feats = {
            "rt_latency": None,
            "blink_rebound": float(rng.normal(shift * 0.5, 1.0)),
            "head_rigidity": float(rng.normal(-shift * 0.4, 1.0)),
            "pitch_f0_st": float(rng.normal(25.0 + shift * 1.1, 1.0)),
            "vocal_tension": float(rng.normal(0.3 + shift * 0.4, 0.3)),
            "msg_duration_s": float(rng.normal(8.0 - shift * 1.0, 1.5)),
        }
        synthetic.append(
            RltClipFeatures(
                meta=RltClipMeta(clip_id=f"syn_{i:02d}", is_deceptive=is_dec, path=Path(f"syn_{i}.mp4")),
                features=feats,
                face_tracked_ratio=1.0,
            )
        )
    metrics = evaluate_rlt_corpus(synthetic, empirical_fit=True, n_folds=5)
    assert metrics.n_clips == 40
    assert metrics.roc_auc > 0.70
    assert 0.0 <= metrics.brier_score <= 0.30


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("MSM_RUN_RLT", "").strip() not in {"1", "true", "TRUE", "yes"},
    reason="249 MB external Real-Life Trial benchmark gated behind MSM_RUN_RLT=1",
)
def test_rlt_121_clips_end_to_end_benchmark() -> None:
    try:
        ensure_rlt_dataset(DEFAULT_RLT_DIR)
    except Exception as exc:
        pytest.skip(f"Real-Life Trial dataset unavailable offline: {exc}")

    clips = discover_rlt_clips(DEFAULT_RLT_DIR)
    assert len(clips) == 121
    assert sum(1 for c in clips if c.is_deceptive) == 61
    assert sum(1 for c in clips if not c.is_deceptive) == 60

    report = run_rlt_benchmark(DEFAULT_RLT_DIR, enable_video=True)
    assert report.untuned_metrics.n_clips == 121
    assert report.audio_extracted_clips >= 100
    assert 0.0 <= report.untuned_metrics.roc_auc <= 1.0
    assert 0.0 <= report.cv_tuned_metrics.roc_auc <= 1.0
    assert (Path(DEFAULT_RLT_DIR) / "features_cache.json").is_file()
