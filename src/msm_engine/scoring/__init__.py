"""Statistical scoring, baseline calibration, hysteresis, and changepoint analysis."""

from __future__ import annotations

from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    DEFAULT_SCRIPT_CUES,
    EXCLUDED_CUES,
    MAD_TO_SIGMA,
    MODE_PRESETS,
    ChainedBayesianCalculator,
    CueSpec,
    DecisionMatrix,
    EvaluationResult,
    ModePreset,
    RobustBaseline,
    TurnObservation,
    benjamini_hochberg_fdr,
    cov_to_corr_spd,
    logit,
    make_equicorrelated_matrix,
    norm_cdf,
    sigmoid,
)
from msm_engine.scoring.hysteresis import AlertDecision, HysteresisGate

__all__ = [
    "AlertDecision",
    "ChainedBayesianCalculator",
    "CueSpec",
    "DEFAULT_DECEPTION_CUES",
    "DEFAULT_SCRIPT_CUES",
    "DecisionMatrix",
    "EXCLUDED_CUES",
    "EvaluationResult",
    "HysteresisGate",
    "MAD_TO_SIGMA",
    "MODE_PRESETS",
    "ModePreset",
    "RobustBaseline",
    "TurnObservation",
    "benjamini_hochberg_fdr",
    "cov_to_corr_spd",
    "logit",
    "make_equicorrelated_matrix",
    "norm_cdf",
    "sigmoid",
]
