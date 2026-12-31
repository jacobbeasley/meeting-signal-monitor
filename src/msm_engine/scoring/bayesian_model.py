"""Multivariate Chained Bayesian Calculator for Meeting Signal Monitor v2.0.

Implements:
- Robust within-speaker baseline estimation (Median, scaled MAD, Ledoit-Wolf
  shrunk correlation matrix on oriented Modified Z-scores).
- Exact multivariate Gaussian log-likelihood ratio (LLR) with missing-cue
  marginalization across sequential K-turn follow-up probes.
- Closed-form Detection (Sensitivity), Miss (FNR), False Alarm (FPR), Correct
  Rejection (Specificity), PPV, FOR, NPV, FDR, and unconditional probabilities.
- Parallel Script-Reading / AI-Assist branch and Integrity-Risk Union P(D U R).
- ROC curve generator and Benjamini-Hochberg FDR screening for offline review.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.covariance import LedoitWolf

MAD_TO_SIGMA = 1.4826  # 1 / Phi^-1(0.75) for Gaussian consistency
_SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# Pure numerical helpers (avoid heavy scipy.stats runtime dependency)
# ---------------------------------------------------------------------------


def norm_cdf(x: float) -> float:
    """Standard normal CDF Phi(x) via math.erf."""
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def sigmoid(x: float) -> float:
    """Numerically stable logistic function sigma(x)."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def logit(p: float) -> float:
    """Log-odds transform ln(p / (1 - p)) with strict open-interval guard."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability must lie strictly in (0, 1), got {p!r}.")
    return math.log(p / (1.0 - p))


def make_equicorrelated_matrix(names: Sequence[str], r: float) -> np.ndarray:
    """Build an equicorrelated (p x p) correlation matrix for simulation/theory."""
    p = len(names)
    if p == 0:
        return np.empty((0, 0), dtype=float)
    min_r = -1.0 / max(p - 1, 1)
    if not (min_r < r < 1.0):
        raise ValueError(
            f"Correlation r={r} violates positive definiteness for p={p} "
            f"(must lie strictly in ({min_r:.4f}, 1.0))."
        )
    mat = np.full((p, p), r, dtype=float)
    np.fill_diagonal(mat, 1.0)
    return mat


def cov_to_corr_spd(cov: np.ndarray, min_eig: float = 1e-6) -> np.ndarray:
    """Normalize a covariance matrix to a symmetric positive-definite correlation matrix."""
    cov = np.asarray(cov, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError("Covariance matrix must be square 2-D.")
    diag = np.maximum(np.diag(cov), 1e-12)
    std = np.sqrt(diag)
    corr = cov / np.outer(std, std)
    corr = 0.5 * (corr + corr.T)
    corr = np.clip(corr, -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)

    # Guard against near-singular edge cases with minimal eigenvalue lifting
    eigvals = np.linalg.eigvalsh(corr)
    if eigvals.min() < min_eig:
        jitter = (min_eig - float(eigvals.min())) + 1e-6
        corr = corr + jitter * np.eye(corr.shape[0])
        std_j = np.sqrt(np.diag(corr))
        corr = corr / np.outer(std_j, std_j)
        np.fill_diagonal(corr, 1.0)
    return np.asarray(corr, dtype=np.float64)


# ---------------------------------------------------------------------------
# Cue & Preset Specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CueSpec:
    """Specification for a single behavioral/acoustic/oculomotor cue."""

    name: str
    raw_d: float  # Published Cohen's d (sign recorded for documentation)
    reliability_rho: float  # [0, 1] channel SNR / webcam / VoIP fidelity
    context_kappa: float  # [0, 1] decline-effect & moderator discount
    direction: int  # +1: higher raw = more load; -1: lower raw = more load
    mad_floor: float = 1e-3  # Prevents division-by-near-zero on flat baseline windows
    enabled: bool = True
    citation: str = ""
    is_empirical: bool = True  # False for illustrative engineering targets

    def __post_init__(self) -> None:
        if not (0.0 <= self.reliability_rho <= 1.0):
            raise ValueError(f"{self.name}: reliability_rho must be in [0, 1].")
        if not (0.0 <= self.context_kappa <= 1.0):
            raise ValueError(f"{self.name}: context_kappa must be in [0, 1].")
        if self.direction not in (-1, 1):
            raise ValueError(f"{self.name}: direction must be -1 or +1.")
        if self.mad_floor <= 0.0:
            raise ValueError(f"{self.name}: mad_floor must be strictly positive.")

    @property
    def attenuated_delta(self) -> float:
        """Non-negative attenuated effect size along the oriented load axis."""
        if not self.enabled:
            return 0.0
        return self.reliability_rho * self.context_kappa * abs(self.raw_d)


# Active real-time cognitive/deception-load cues (literature meta-analytic effect
# sizes; rho*kappa are conservative engineering attenuation estimates for video calls).
DEFAULT_DECEPTION_CUES: tuple[CueSpec, ...] = (
    CueSpec(
        name="rt_latency",
        raw_d=1.049,
        reliability_rho=0.715,  # VoIP jitter ~50-300 ms
        context_kappa=0.700,  # Unplanned vs. rehearsed moderator + decline shrinkage
        direction=1,
        mad_floor=0.08,
        citation="Suchotzki et al. (2017); Brennan & Hutchison (2025)",
        is_empirical=True,
    ),
    CueSpec(
        name="blink_rebound",
        raw_d=0.640,
        reliability_rho=0.900,  # High webcam eyelid tracking reliability
        context_kappa=0.500,  # Heavy small-sample shrinkage (n=26)
        direction=1,
        mad_floor=0.50,
        citation="Leal & Vrij (2008)",
        is_empirical=True,
    ),
    CueSpec(
        name="head_rigidity",
        raw_d=-0.360,
        reliability_rho=0.800,
        context_kappa=0.695,  # Mixed findings vs. DePaulo (2003)
        direction=-1,  # Lower RMS movement = greater rigidity load
        mad_floor=0.02,
        citation="Sporer & Schwandt (2007)",
        is_empirical=True,
    ),
    CueSpec(
        name="pitch_f0_st",
        raw_d=0.210,
        reliability_rho=0.800,
        context_kappa=1.000,
        direction=1,
        mad_floor=0.15,
        citation="DePaulo et al. (2003)",
        is_empirical=True,
    ),
    CueSpec(
        name="vocal_tension",
        raw_d=0.260,
        reliability_rho=0.750,
        context_kappa=1.000,
        direction=1,
        mad_floor=0.05,
        citation="DePaulo et al. (2003); Eyben et al. (2016) eGeMAPSv02",
        is_empirical=True,
    ),
    CueSpec(
        name="msg_duration_s",
        raw_d=-0.350,
        reliability_rho=0.800,
        context_kappa=1.000,
        direction=-1,  # Shorter talking time = higher load
        mad_floor=0.30,
        citation="DePaulo et al. (2003)",
        is_empirical=True,
    ),
)

# Extended multimodal signal set promoting empirically validated v2.1/v2.2 cues
# (MediaPipe 52 blendshapes, openSMILE eGeMAPSv02, Whisper disfluencies, and
# Hauch et al., 2015 CBCA linguistic metrics) into live & offline statement scoring.
EXTENDED_SIGNAL_CUES: tuple[CueSpec, ...] = DEFAULT_DECEPTION_CUES + (
    CueSpec(
        name="facial_tension",
        raw_d=0.440,
        reliability_rho=0.800,
        context_kappa=0.750,
        direction=1,
        mad_floor=0.03,
        citation="MediaPipe 52 ARKit blendshapes (browDown / mouthPress / jawForward)",
        is_empirical=True,
    ),
    CueSpec(
        name="hnr_db",
        raw_d=0.450,
        reliability_rho=0.750,
        context_kappa=0.750,
        direction=1,
        mad_floor=0.50,
        citation="Eyben et al. (2016) eGeMAPSv02 HNRdBACF",
        is_empirical=True,
    ),
    CueSpec(
        name="shimmer_db",
        raw_d=0.270,
        reliability_rho=0.750,
        context_kappa=0.750,
        direction=1,
        mad_floor=0.08,
        citation="Eyben et al. (2016) eGeMAPSv02 shimmerLocaldB",
        is_empirical=True,
    ),
    CueSpec(
        name="speech_rate_wps",
        raw_d=-0.420,
        reliability_rho=0.850,
        context_kappa=0.700,
        direction=-1,
        mad_floor=0.25,
        citation="Whisper word-timestamp speaking rate (cognitive load)",
        is_empirical=True,
    ),
    CueSpec(
        name="filler_density",
        raw_d=-0.380,
        reliability_rho=0.800,
        context_kappa=0.700,
        direction=-1,
        mad_floor=0.02,
        citation="Whisper word-level filler/hesitation density",
        is_empirical=True,
    ),
    CueSpec(
        name="first_person_ratio",
        raw_d=-0.450,
        reliability_rho=0.900,
        context_kappa=0.700,
        direction=-1,
        mad_floor=0.02,
        citation="Hauch et al. (2015) — reduced first-person singular pronoun rate",
        is_empirical=True,
    ),
    CueSpec(
        name="detail_specificity",
        raw_d=-0.280,
        reliability_rho=0.850,
        context_kappa=0.700,
        direction=-1,
        mad_floor=0.03,
        citation="Hauch et al. (2015) — Reality Monitoring contextual detail ratio",
        is_empirical=True,
    ),
    CueSpec(
        name="lexical_diversity",
        raw_d=-0.480,
        reliability_rho=0.900,
        context_kappa=0.700,
        direction=-1,
        mad_floor=0.04,
        citation="Hauch et al. (2015) — Moving-Average Type-Token Ratio (MATTR)",
        is_empirical=True,
    ),
    CueSpec(
        name="cognitive_complexity",
        raw_d=-0.220,
        reliability_rho=0.800,
        context_kappa=0.650,
        direction=-1,
        mad_floor=0.02,
        citation="Hauch et al. (2015) — exclusive & causal complexity markers",
        is_empirical=True,
    ),
)

CUE_PLAIN_LABELS: dict[str, str] = {
    "rt_latency": "response delay",
    "blink_rebound": "blink-rate shift",
    "head_rigidity": "reduced head movement",
    "pitch_f0_st": "elevated vocal pitch",
    "vocal_tension": "vocal tension",
    "msg_duration_s": "shorter answer length",
    "facial_tension": "facial tension",
    "gaze_aversion_proxy": "gaze shift",
    "jitter_local": "voice jitter",
    "shimmer_db": "voice amplitude shimmer",
    "hnr_db": "voice harmonic shift",
    "speech_rate_wps": "slower speaking pace",
    "mid_clause_pause_ratio": "mid-clause pauses",
    "filler_density": "filler cadence shift",
    "first_person_ratio": "fewer 'I/me' pronouns",
    "detail_specificity": "lower contextual detail",
    "lexical_diversity": "lower lexical variety",
    "cognitive_complexity": "lower syntactic complexity",
    "pitch_f0_slope": "rising pitch slope",
    "return_sweep_periodicity": "reading eye sweeps",
    "rt_uniformity_low_cv": "uniform response timing",
    "boundary_pause_ratio": "scripted pause placement",
    "read_prosody_slope": "read-speech prosody",
    "pre_onset_keyclicks": "pre-onset keyclicks",
}


def format_top_drivers(
    cue_contributions: Mapping[str, float],
    *,
    max_items: int = 3,
    min_llr: float = 0.05,
) -> str:
    """Return a concise, plain-English summary of the top positive signal drivers."""
    ranked = [
        (name, float(val))
        for name, val in cue_contributions.items()
        if math.isfinite(val) and val >= min_llr
    ]
    if not ranked:
        return ""
    ranked.sort(key=lambda kv: kv[1], reverse=True)
    parts: list[str] = []
    for name, val in ranked[:max_items]:
        label = CUE_PLAIN_LABELS.get(name, name.replace("_", " "))
        parts.append(f"{label} ({val:+.2f})")
    return " · ".join(parts)


class BaselineDriftMonitor:
    """Slow exponential-moving-average monitor detecting long-call baseline drift."""

    def __init__(
        self,
        *,
        ema_alpha: float = 0.03,
        drift_z_threshold: float = 1.35,
        min_samples: int = 45,
    ) -> None:
        self.ema_alpha = ema_alpha
        self.drift_z_threshold = drift_z_threshold
        self.min_samples = min_samples
        self._ema_by_cue: dict[str, float] = {}
        self._count = 0

    def reset(self) -> None:
        self._ema_by_cue.clear()
        self._count = 0

    def update(self, oriented_z: Mapping[str, float | None]) -> tuple[bool, float]:
        """Update drift EMA; return `(drift_detected, mean_abs_ema_z)`."""
        active = [
            (k, float(v))
            for k, v in oriented_z.items()
            if v is not None and math.isfinite(v)
        ]
        if not active:
            return False, 0.0
        self._count += 1
        a = self.ema_alpha
        for k, v in active:
            prev = self._ema_by_cue.get(k, 0.0)
            self._ema_by_cue[k] = (1.0 - a) * prev + a * float(np.clip(v, -4.0, 4.0))

        mean_abs = float(np.mean([abs(val) for val in self._ema_by_cue.values()]))
        detected = (self._count >= self.min_samples) and (mean_abs >= self.drift_z_threshold)
        return detected, mean_abs

# Documented zero-weight exclusions kept explicit for auditability.
EXCLUDED_CUES: dict[str, CueSpec] = {
    "pupillometry": CueSpec(
        name="pupillometry",
        raw_d=0.390,
        reliability_rho=0.0,  # Unviable on uncalibrated webcams (light reflex dominates)
        context_kappa=1.0,
        direction=1,
        enabled=False,
        citation="DePaulo et al. (2003); excluded for webcam SNR",
        is_empirical=True,
    ),
    "nlp_gaze_direction": CueSpec(
        name="nlp_gaze_direction",
        raw_d=0.0,
        reliability_rho=0.0,
        context_kappa=0.0,
        direction=1,
        enabled=False,
        citation="Wiseman et al. (2012); refuted",
        is_empirical=True,
    ),
    "vsa_microtremor": CueSpec(
        name="vsa_microtremor",
        raw_d=0.0,
        reliability_rho=0.0,
        context_kappa=0.0,
        direction=1,
        enabled=False,
        citation="Eriksson & Lacerda (2007); unvalidated",
        is_empirical=True,
    ),
}

# Script-reading / AI-assist branch (ILLUSTRATIVE ENGINEERING TARGETS summing
# to d'_script ~ 2.0 at r=0.20; calibrate empirically before operational reliance).
DEFAULT_SCRIPT_CUES: tuple[CueSpec, ...] = (
    CueSpec(
        name="return_sweep_periodicity",
        raw_d=2.20,
        reliability_rho=0.70,
        context_kappa=1.0,
        direction=1,
        mad_floor=0.05,
        citation="Illustrative target — oral reading return-sweep cadence (Rayner, 1998)",
        is_empirical=False,
    ),
    CueSpec(
        name="rt_uniformity_low_cv",
        raw_d=1.60,
        reliability_rho=0.80,
        context_kappa=1.0,
        direction=-1,  # Lower CV(RT) across mixed prompts = AI streaming delay
        mad_floor=0.05,
        citation="Illustrative target — uniform LLM latency signature",
        is_empirical=False,
    ),
    CueSpec(
        name="boundary_pause_ratio",
        raw_d=1.50,
        reliability_rho=0.75,
        context_kappa=1.0,
        direction=1,
        mad_floor=0.05,
        citation="Illustrative target — syntactic-boundary pausing in read speech",
        is_empirical=False,
    ),
    CueSpec(
        name="read_prosody_slope",
        raw_d=1.20,
        reliability_rho=0.75,
        context_kappa=1.0,
        direction=1,
        mad_floor=0.05,
        citation="Illustrative target — read vs. spontaneous pitch slope",
        is_empirical=False,
    ),
    CueSpec(
        name="pre_onset_keyclicks",
        raw_d=1.10,
        reliability_rho=0.65,
        context_kappa=1.0,
        direction=1,
        mad_floor=0.10,
        citation="Illustrative target — 2-8 kHz spectral flux pre-onset bursts",
        is_empirical=False,
    ),
)


@dataclass(frozen=True)
class ModePreset:
    name: str
    prior: float
    k_turns: int
    threshold_prob: float | None = None
    target_lr: float | None = None
    description: str = ""


MODE_PRESETS: dict[str, ModePreset] = {
    "general_strict": ModePreset(
        name="general_strict",
        prior=0.05,
        k_turns=1,
        threshold_prob=0.50,
        description="Single-turn meeting with strict 50% posterior gate.",
    ),
    "general_probe": ModePreset(
        name="general_probe",
        prior=0.05,
        k_turns=1,
        target_lr=1.5,
        description="Single-turn meeting using low-threshold probe cue (LR* = 1.5).",
    ),
    "interview_chain": ModePreset(
        name="interview_chain",
        prior=0.25,
        k_turns=3,
        target_lr=1.5,
        description="3 unscripted follow-up probes on one interview claim (LR* = 1.5).",
    ),
    "script_read": ModePreset(
        name="script_read",
        prior=0.30,
        k_turns=1,
        threshold_prob=0.50,
        description="Parallel script-reading / AI-assist detector preset.",
    ),
}


# ---------------------------------------------------------------------------
# Robust Within-Speaker Baseline (Median / MAD + Ledoit-Wolf Shrinkage)
# ---------------------------------------------------------------------------


@dataclass
class RobustBaseline:
    """Stores speaker-calibrated robust location, scale, and shrunk correlation."""

    cue_names: tuple[str, ...]
    medians: dict[str, float]
    scaled_mads: dict[str, float]
    directions: dict[str, int]
    corr_matrix: np.ndarray
    sample_count: int
    shrinkage_alpha: float
    used_identity_fallback: bool

    def orient_and_standardize(
        self,
        raw_values: Mapping[str, float | None],
        *,
        z_clip: float | None = None,
    ) -> dict[str, float | None]:
        """Convert raw feature readings to load-oriented Modified Z-scores (with optional winsorization)."""
        out: dict[str, float | None] = {}
        for name in self.cue_names:
            val = raw_values.get(name)
            if val is None or not math.isfinite(val):
                out[name] = None
                continue
            z_raw = (float(val) - self.medians[name]) / self.scaled_mads[name]
            z_oriented = float(self.directions[name] * z_raw)
            if z_clip is not None and z_clip > 0.0:
                z_oriented = max(-z_clip, min(z_clip, z_oriented))
            out[name] = z_oriented
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize baseline parameters to a JSON-compatible dictionary."""
        return {
            "cue_names": list(self.cue_names),
            "medians": dict(self.medians),
            "scaled_mads": dict(self.scaled_mads),
            "directions": dict(self.directions),
            "corr_matrix": self.corr_matrix.tolist(),
            "sample_count": self.sample_count,
            "shrinkage_alpha": self.shrinkage_alpha,
            "used_identity_fallback": self.used_identity_fallback,
        }

    def to_json(self) -> str:
        """Serialize baseline parameters to JSON."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RobustBaseline:
        """Reconstruct a RobustBaseline from a serialized dictionary."""
        return cls(
            cue_names=tuple(str(n) for n in data["cue_names"]),
            medians={str(k): float(v) for k, v in data["medians"].items()},
            scaled_mads={str(k): float(v) for k, v in data["scaled_mads"].items()},
            directions={str(k): int(v) for k, v in data["directions"].items()},
            corr_matrix=cov_to_corr_spd(np.asarray(data["corr_matrix"], dtype=float)),
            sample_count=int(data["sample_count"]),
            shrinkage_alpha=float(data["shrinkage_alpha"]),
            used_identity_fallback=bool(data["used_identity_fallback"]),
        )

    @classmethod
    def from_json(cls, payload: str) -> RobustBaseline:
        """Reconstruct a RobustBaseline from a JSON string."""
        return cls.from_dict(json.loads(payload))

    @classmethod
    def fit(
        cls,
        raw_samples: Mapping[str, Sequence[float | None]],
        cue_specs: Sequence[CueSpec],
        min_samples_for_lw: int = 12,
    ) -> RobustBaseline:
        """Fit per-cue Median/MAD and Ledoit-Wolf shrunk correlation matrix."""
        active = [s for s in cue_specs if s.enabled and s.attenuated_delta > 0.0]
        if not active:
            raise ValueError("At least one enabled cue with delta > 0 is required.")

        names = tuple(s.name for s in active)
        medians: dict[str, float] = {}
        scaled_mads: dict[str, float] = {}
        directions: dict[str, int] = {s.name: s.direction for s in active}

        max_len = 0
        for s in active:
            seq = raw_samples.get(s.name, ())
            max_len = max(max_len, len(seq))
            vals = np.array(
                [float(v) for v in seq if v is not None and math.isfinite(v)],
                dtype=float,
            )
            if vals.size == 0:
                raise ValueError(f"Cue '{s.name}' has no valid finite calibration samples.")
            med = float(np.median(vals))
            raw_mad = float(np.median(np.abs(vals - med)))
            medians[s.name] = med
            scaled_mads[s.name] = max(MAD_TO_SIGMA * raw_mad, s.mad_floor)

        # Build complete-case oriented Z matrix for Ledoit-Wolf estimation
        complete_rows: list[list[float]] = []
        for idx in range(max_len):
            row: list[float] = []
            valid = True
            for s in active:
                seq = raw_samples.get(s.name, ())
                if idx >= len(seq):
                    valid = False
                    break
                val = seq[idx]
                if val is None or not math.isfinite(val):
                    valid = False
                    break
                z_oriented = s.direction * ((float(val) - medians[s.name]) / scaled_mads[s.name])
                row.append(z_oriented)
            if valid:
                complete_rows.append(row)

        p = len(active)
        if len(complete_rows) >= min_samples_for_lw and p >= 2:
            x_mat = np.asarray(complete_rows, dtype=float)
            if np.any(np.std(x_mat, axis=0) > 1e-12):
                lw = LedoitWolf(assume_centered=False).fit(x_mat)
                corr = cov_to_corr_spd(lw.covariance_)
                alpha = float(lw.shrinkage_)
                fallback = False
            else:
                corr = np.eye(p, dtype=float)
                alpha = 1.0
                fallback = True
        else:
            corr = np.eye(p, dtype=float)
            alpha = 1.0
            fallback = True

        return cls(
            cue_names=names,
            medians=medians,
            scaled_mads=scaled_mads,
            directions=directions,
            corr_matrix=corr,
            sample_count=len(complete_rows),
            shrinkage_alpha=alpha,
            used_identity_fallback=fallback,
        )


# ---------------------------------------------------------------------------
# Observation & Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TurnObservation:
    """Quality-gated, already-oriented Modified Z-scores for one turn/probe."""

    turn_id: str
    oriented_z: Mapping[str, float | None]
    quality_gates: Mapping[str, bool] = field(default_factory=dict)
    timestamp_ms: int = 0


@dataclass(frozen=True)
class DecisionMatrix:
    """Closed-form Gaussian 2x2 detection/miss matrix and derived metrics."""

    prior: float
    threshold_prob: float
    required_llr: float
    k_turns: int
    d_prime_naive: float
    d_prime_multi: float
    sensitivity: float  # P(Alert | D=1)  — Signal Detected
    miss_rate: float  # P(~Alert | D=1) — Signal Missed (beta)
    false_alarm_rate: float  # P(Alert | D=0)  — False Alarm (alpha)
    specificity: float  # P(~Alert | D=0) — Correct Rejection
    unconditional_hit: float  # pi * Sens
    unconditional_miss: float  # pi * Miss
    unconditional_fa: float  # (1 - pi) * FA
    unconditional_cr: float  # (1 - pi) * Spec
    ppv: float | None  # P(D=1 | Alert)
    for_rate: float | None  # P(D=1 | ~Alert)
    npv: float | None  # P(D=0 | ~Alert)
    fdr: float | None  # P(D=0 | Alert) = 1 - PPV


@dataclass(frozen=True)
class EvaluationResult:
    """Full output payload for UI rendering, SQLite logging, and audit exports."""

    prior_d: float
    prior_logit: float
    per_turn_llr: tuple[float, ...]
    per_turn_d_prime: tuple[float, ...]
    total_llr: float
    naive_total_llr: float
    correlation_discount: float
    script_coupling_logit: float
    total_logit: float
    posterior_d: float
    posterior_baseline: float
    posterior_script: float | None
    integrity_union: float
    d_prime_multi: float
    d_prime_naive: float
    cue_contributions: dict[str, float]
    active_cues_per_turn: tuple[tuple[str, ...], ...]
    decision_matrix: DecisionMatrix
    flag_triggered: bool
    recommendation_label: str

    @property
    def posterior_truth(self) -> float:
        """Backward-compatible alias for 1 - posterior_d."""
        return self.posterior_baseline


# ---------------------------------------------------------------------------
# Chained Multivariate Bayesian Calculator
# ---------------------------------------------------------------------------


class ChainedBayesianCalculator:
    """Computes chained posteriors, exact error matrices, ROC curves, and FDR."""

    def __init__(
        self,
        cue_specs: Sequence[CueSpec],
        corr_matrix: np.ndarray,
        default_prior: float = 0.25,
        default_target_lr: float = 1.5,
        ridge_lambda: float = 0.0,
    ) -> None:
        if not cue_specs:
            raise ValueError("cue_specs cannot be empty.")
        if ridge_lambda < 0.0:
            raise ValueError("ridge_lambda must be non-negative.")
        self.cue_specs: tuple[CueSpec, ...] = tuple(cue_specs)
        self._spec_by_name: dict[str, CueSpec] = {s.name: s for s in self.cue_specs}
        self._idx_by_name: dict[str, int] = {s.name: i for i, s in enumerate(self.cue_specs)}

        p = len(self.cue_specs)
        corr = np.asarray(corr_matrix, dtype=float)
        if corr.shape != (p, p):
            raise ValueError(f"corr_matrix shape {corr.shape} does not match {p} cues.")
        self.corr_matrix: np.ndarray = cov_to_corr_spd(corr)
        self.ridge_lambda: float = float(ridge_lambda)

        _ = logit(default_prior)
        if default_target_lr <= 0.0:
            raise ValueError("default_target_lr must be strictly positive.")
        self.default_prior = default_prior
        self.default_target_lr = default_target_lr

    def _active_names(self, obs: TurnObservation | None = None) -> tuple[str, ...]:
        names: list[str] = []
        for s in self.cue_specs:
            if not s.enabled or s.attenuated_delta <= 0.0:
                continue
            if obs is not None:
                z_val = obs.oriented_z.get(s.name)
                if z_val is None or not math.isfinite(z_val):
                    continue
                if not obs.quality_gates.get(s.name, True):
                    continue
            names.append(s.name)
        return tuple(names)

    def _sub_weights(self, active_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return (delta_vec, w_vec = R_AA^-1 * delta_vec) for active cues."""
        if not active_names:
            empty = np.empty(0, dtype=float)
            return empty, empty
        idx = [self._idx_by_name[name] for name in active_names]
        delta = np.array(
            [self._spec_by_name[name].attenuated_delta for name in active_names],
            dtype=float,
        )
        r_aa = self.corr_matrix[np.ix_(idx, idx)]
        if self.ridge_lambda > 0.0:
            r_aa = r_aa + self.ridge_lambda * np.eye(r_aa.shape[0], dtype=float)
        w = np.linalg.solve(r_aa, delta)
        return delta, w

    def turn_d_prime(self, active_names: Sequence[str] | None = None) -> tuple[float, float]:
        """Return (d_prime_multi, d_prime_naive) for one turn's active cue subset."""
        names = tuple(active_names) if active_names is not None else self._active_names()
        if not names:
            return 0.0, 0.0
        delta, w = self._sub_weights(names)
        d2_multi = max(float(np.dot(delta, w)), 0.0)
        d2_naive = float(np.dot(delta, delta))
        return math.sqrt(d2_multi), math.sqrt(d2_naive)

    def decision_matrix(
        self,
        prior: float | None = None,
        k_turns: int = 1,
        threshold_prob: float | None = None,
        target_lr: float | None = None,
        active_cues_per_turn: Sequence[Sequence[str]] | None = None,
    ) -> DecisionMatrix:
        """Compute closed-form Gaussian 2x2 matrix for single or chained K turns."""
        if k_turns < 1:
            raise ValueError("k_turns must be >= 1.")
        pi = self.default_prior if prior is None else prior
        prior_logit = logit(pi)

        if threshold_prob is not None and target_lr is not None:
            raise ValueError("Specify either threshold_prob OR target_lr, not both.")
        if threshold_prob is not None:
            tau = threshold_prob
            lam = logit(tau) - prior_logit
        else:
            lr = self.default_target_lr if target_lr is None else target_lr
            if lr <= 0.0:
                raise ValueError("target_lr must be strictly positive.")
            lam = math.log(lr)
            tau = sigmoid(prior_logit + lam)

        if active_cues_per_turn is not None:
            d2_multi = 0.0
            d2_naive = 0.0
            for names in active_cues_per_turn:
                dm, dn = self.turn_d_prime(names)
                d2_multi += dm * dm
                d2_naive += dn * dn
            d_multi = math.sqrt(d2_multi)
            d_naive = math.sqrt(d2_naive)
            eff_k = len(active_cues_per_turn)
        else:
            dm, dn = self.turn_d_prime()
            d_multi = math.sqrt(k_turns) * dm
            d_naive = math.sqrt(k_turns) * dn
            eff_k = k_turns

        if d_multi <= 1e-12:
            alert_all = lam <= 0.0
            sens = 1.0 if alert_all else 0.0
            fa = 1.0 if alert_all else 0.0
        else:
            sens = norm_cdf(d_multi / 2.0 - lam / d_multi)
            fa = norm_cdf(-d_multi / 2.0 - lam / d_multi)

        miss = 1.0 - sens
        spec = 1.0 - fa

        u_hit = pi * sens
        u_miss = pi * miss
        u_fa = (1.0 - pi) * fa
        u_cr = (1.0 - pi) * spec

        p_alert = u_hit + u_fa
        p_silent = u_miss + u_cr
        ppv = (u_hit / p_alert) if p_alert > 1e-15 else None
        for_rate = (u_miss / p_silent) if p_silent > 1e-15 else None
        npv = (u_cr / p_silent) if p_silent > 1e-15 else None
        fdr = (1.0 - ppv) if ppv is not None else None

        return DecisionMatrix(
            prior=pi,
            threshold_prob=tau,
            required_llr=lam,
            k_turns=eff_k,
            d_prime_naive=d_naive,
            d_prime_multi=d_multi,
            sensitivity=sens,
            miss_rate=miss,
            false_alarm_rate=fa,
            specificity=spec,
            unconditional_hit=u_hit,
            unconditional_miss=u_miss,
            unconditional_fa=u_fa,
            unconditional_cr=u_cr,
            ppv=ppv,
            for_rate=for_rate,
            npv=npv,
            fdr=fdr,
        )

    def score_chain(
        self,
        observations: Sequence[TurnObservation],
        prior: float | None = None,
        threshold_prob: float | None = None,
        target_lr: float | None = None,
        posterior_script: float | None = None,
        script_coupling_lambda: float = 0.0,
        script_alert_threshold: float = 0.50,
        uncertainty_llr_margin: float = 0.0,
        moderate_threshold_prob: float | None = None,
        strong_threshold_prob: float | None = None,
    ) -> EvaluationResult:
        """Apply the single chained multivariate Bayesian formula across K turns."""
        pi = self.default_prior if prior is None else prior
        p_logit = logit(pi)

        if posterior_script is not None and not (0.0 <= posterior_script <= 1.0):
            raise ValueError("posterior_script must be in [0, 1].")

        per_turn_llr: list[float] = []
        per_turn_dp: list[float] = []
        active_per_turn: list[tuple[str, ...]] = []
        cue_contribs: dict[str, float] = {s.name: 0.0 for s in self.cue_specs}

        total_llr = 0.0
        naive_total_llr = 0.0
        d2_multi_total = 0.0
        d2_naive_total = 0.0

        for obs in observations:
            names = self._active_names(obs)
            active_per_turn.append(names)
            if not names:
                per_turn_llr.append(0.0)
                per_turn_dp.append(0.0)
                continue

            delta, w = self._sub_weights(names)
            z = np.asarray(
                [float(v) for n in names if (v := obs.oriented_z[n]) is not None],
                dtype=np.float64,
            )

            # Exact additive decomposition: sum_j (w_j*z_j - 0.5*w_j*delta_j) == L_k
            turn_terms = w * z - 0.5 * w * delta
            turn_llr = float(np.sum(turn_terms))
            turn_naive = float(np.sum(delta * z - 0.5 * delta * delta))
            turn_d2 = max(float(np.dot(delta, w)), 0.0)
            turn_dn2 = float(np.dot(delta, delta))

            for name, val in zip(names, turn_terms, strict=True):
                cue_contribs[name] += float(val)

            per_turn_llr.append(turn_llr)
            per_turn_dp.append(math.sqrt(turn_d2))
            total_llr += turn_llr
            naive_total_llr += turn_naive
            d2_multi_total += turn_d2
            d2_naive_total += turn_dn2

        corr_discount = total_llr - naive_total_llr
        coupling = (
            script_coupling_lambda * (posterior_script - 0.5)
            if (posterior_script is not None and script_coupling_lambda != 0.0)
            else 0.0
        )
        total_logit = p_logit + total_llr + coupling
        post_d = sigmoid(total_logit)
        post_baseline = 1.0 - post_d

        if posterior_script is not None:
            integrity_union = posterior_script + (1.0 - posterior_script) * post_d
        else:
            integrity_union = post_d

        mat_turns = active_per_turn if observations else None
        matrix = self.decision_matrix(
            prior=pi,
            k_turns=max(len(observations), 1),
            threshold_prob=threshold_prob,
            target_lr=target_lr,
            active_cues_per_turn=mat_turns,
        )

        eff_mod_thr = (
            moderate_threshold_prob
            if moderate_threshold_prob is not None
            else matrix.threshold_prob
        )
        d_flag = post_d >= eff_mod_thr
        d_strong = (strong_threshold_prob is not None) and (post_d >= strong_threshold_prob)
        r_flag = (posterior_script is not None) and (posterior_script >= script_alert_threshold)
        flag = d_flag or d_strong or r_flag

        if (d_flag or d_strong) and r_flag:
            label = "Elevated Combined Integrity Signal"
        elif r_flag:
            label = "High Script-Read Pattern"
        elif d_strong:
            label = "Strong Elevated Signal"
        elif d_flag:
            label = "Follow-Up Probe Suggested"
        elif uncertainty_llr_margin > 0.0 and (
            abs(total_llr) < uncertainty_llr_margin or d2_multi_total <= 1e-12
        ):
            label = "Uncertain / Insufficient Signal"
        else:
            label = "Baseline Nominal"

        return EvaluationResult(
            prior_d=pi,
            prior_logit=p_logit,
            per_turn_llr=tuple(per_turn_llr),
            per_turn_d_prime=tuple(per_turn_dp),
            total_llr=total_llr,
            naive_total_llr=naive_total_llr,
            correlation_discount=corr_discount,
            script_coupling_logit=coupling,
            total_logit=total_logit,
            posterior_d=post_d,
            posterior_baseline=post_baseline,
            posterior_script=posterior_script,
            integrity_union=integrity_union,
            d_prime_multi=math.sqrt(d2_multi_total),
            d_prime_naive=math.sqrt(d2_naive_total),
            cue_contributions=cue_contribs,
            active_cues_per_turn=tuple(active_per_turn),
            decision_matrix=matrix,
            flag_triggered=flag,
            recommendation_label=label,
        )

    @staticmethod
    def llr_to_null_p_value(llr: float, d_prime: float) -> float:
        """One-sided upper-tail p-value under H0 (D=0) for BH-FDR screening."""
        if d_prime <= 1e-12:
            return 1.0
        z_null = (llr + 0.5 * d_prime * d_prime) / d_prime
        return max(min(1.0 - norm_cdf(z_null), 1.0), 0.0)

    @staticmethod
    def roc_curve_points(d_prime: float, n_points: int = 101) -> list[tuple[float, float]]:
        """Generate (false_alarm_rate, sensitivity) points for ROC plotting."""
        if d_prime < 0.0:
            raise ValueError("d_prime must be non-negative.")
        if n_points < 2:
            raise ValueError("n_points must be >= 2.")
        pts: list[tuple[float, float]] = [(0.0, 0.0)]
        for z in np.linspace(5.0, -5.0, max(n_points - 2, 0)):
            fa = norm_cdf(-float(z))
            sens = norm_cdf(d_prime - float(z))
            pts.append((fa, sens))
        pts.append((1.0, 1.0))
        return pts


def fit_temperature_scale(
    logits: Sequence[float],
    y_true: Sequence[bool],
    *,
    min_temp: float = 0.15,
    max_temp: float = 3.0,
) -> float:
    """Fit 1-D log-odds temperature multiplier `alpha` minimizing binary log-loss (Platt scaling).

    Returns scalar `alpha` such that calibrated probability is `sigmoid(alpha * logit)`.
    """
    if len(logits) != len(y_true) or len(logits) < 4:
        return 1.0
    xs = np.asarray(logits, dtype=float)
    ys = np.asarray([1.0 if y else 0.0 for y in y_true], dtype=float)
    if np.all(ys == 0.0) or np.all(ys == 1.0):
        return 1.0

    best_alpha = 1.0
    best_loss = float("inf")
    for alpha in np.linspace(min_temp, max_temp, 58):
        p = np.array([sigmoid(float(alpha * x)) for x in xs], dtype=float)
        p = np.clip(p, 1e-9, 1.0 - 1e-9)
        loss = -float(np.mean(ys * np.log(p) + (1.0 - ys) * np.log(1.0 - p)))
        if loss < best_loss:
            best_loss = loss
            best_alpha = float(alpha)
    return best_alpha


def fit_platt_calibration(
    logits: Sequence[float],
    y_true: Sequence[bool],
) -> tuple[float, float]:
    """Fit 2-parameter Platt scaling `(scale, intercept)` minimizing L2-regularized log-loss.

    Returns `(a, b)` such that calibrated probability is `sigmoid(a * logit + b)`.
    Uses lightweight L2-regularized Newton-Raphson with zero external solver dependency.
    """
    if len(logits) != len(y_true) or len(logits) < 6:
        return 1.0, 0.0
    xs = np.asarray(logits, dtype=float)
    ys = np.asarray([1.0 if y else 0.0 for y in y_true], dtype=float)
    if np.all(ys == 0.0) or np.all(ys == 1.0):
        return 1.0, 0.0

    # Design matrix [x, 1] with gentle L2 prior toward a=1.0, b=0.0
    a, b = 1.0, 0.0
    reg = 1.0 / max(len(xs), 1)
    for _ in range(25):
        z = np.clip(a * xs + b, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-6)
        err = p - ys
        g0 = float(np.mean(err * xs)) + reg * (a - 1.0)
        g1 = float(np.mean(err)) + reg * b
        h00 = float(np.mean(w * xs * xs)) + reg
        h01 = float(np.mean(w * xs))
        h11 = float(np.mean(w)) + reg
        det = h00 * h11 - h01 * h01
        if abs(det) < 1e-12:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (-h01 * g0 + h00 * g1) / det
        a = float(np.clip(a - da, 0.05, 4.0))
        b = float(np.clip(b - db, -3.0, 3.0))
        if abs(da) < 1e-6 and abs(db) < 1e-6:
            break
    return a, b


def benjamini_hochberg_fdr(p_values: Sequence[float], q: float = 0.05) -> list[bool]:
    """Return boolean mask of hypotheses rejected at Benjamini-Hochberg FDR q."""
    m = len(p_values)
    if m == 0:
        return []
    if not (0.0 < q < 1.0):
        raise ValueError("q must lie strictly in (0, 1).")
    for p in p_values:
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"Invalid p-value {p!r}; expected [0, 1].")

    order = np.argsort(p_values)
    sorted_p = np.asarray(p_values, dtype=float)[order]
    thresholds = (np.arange(1, m + 1, dtype=float) / m) * q
    passing = np.where(sorted_p <= thresholds)[0]
    rejected = [False] * m
    if passing.size > 0:
        cutoff = int(passing[-1])
        for idx in order[: cutoff + 1]:
            rejected[int(idx)] = True
    return rejected


# ---------------------------------------------------------------------------
# Quick CLI sanity readout
# ---------------------------------------------------------------------------


def format_preset_summary() -> str:
    """Return formatted worked preset table for CLI and verification."""
    d_names = [s.name for s in DEFAULT_DECEPTION_CUES]
    calc_d = ChainedBayesianCalculator(
        DEFAULT_DECEPTION_CUES, make_equicorrelated_matrix(d_names, 0.30)
    )
    s_names = [s.name for s in DEFAULT_SCRIPT_CUES]
    calc_s = ChainedBayesianCalculator(
        DEFAULT_SCRIPT_CUES, make_equicorrelated_matrix(s_names, 0.20)
    )

    lines: list[str] = []
    for key, preset in MODE_PRESETS.items():
        c = calc_s if key == "script_read" else calc_d
        m = c.decision_matrix(
            prior=preset.prior,
            k_turns=preset.k_turns,
            threshold_prob=preset.threshold_prob,
            target_lr=preset.target_lr,
        )
        ppv_txt = f"{m.ppv * 100:5.1f}%" if m.ppv is not None else "  N/A "
        for_txt = f"{m.for_rate * 100:5.1f}%" if m.for_rate is not None else "  N/A "
        lines.append(
            f"{key:16s} | d'={m.d_prime_multi:.3f} (naive {m.d_prime_naive:.3f}) "
            f"| Det={m.sensitivity * 100:6.2f}% | Miss={m.miss_rate * 100:6.2f}% "
            f"| FA={m.false_alarm_rate * 100:5.2f}% | PPV={ppv_txt} | FOR={for_txt}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_preset_summary())
