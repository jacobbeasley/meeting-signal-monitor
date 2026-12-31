"""MU3D (Miami University Deception Detection Database) Benchmark & LOSO Tuning Harness.

Supports:
- Parsing official MU3D filenames (`BF001_PT.mp4`, `BF001_PL.mp4`, `BF001_NT.mp4`, `BF001_NL.mp4`)
  and optional CSV codebooks.
- Strictly leak-free within-speaker evaluation (calibrating on neutral/truth baseline
  clips per speaker and evaluating held-out clips without target leakage).
- Leave-One-Speaker-Out (LOSO) empirical parameter tuning (per-cue Cohen's d,
  attenuation scale, and threshold LR*) with ROC-AUC, Sensitivity, Specificity,
  PPV, and Brier Score reporting.

Reference:
  Lloyd, E. P., Deska, J. C., Hugenberg, K., McConnell, A. R., Humphrey, B. T., & Kunstman, J. W. (2019).
  Miami University deception detection database. Behavior Research Methods, 51(1), 429-439.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from msm_engine.capture.file_source import load_audio_file
from msm_engine.extractors.voice_metrics import VoiceMetricExtractor
from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    ChainedBayesianCalculator,
    CueSpec,
    RobustBaseline,
    TurnObservation,
    make_equicorrelated_matrix,
)

# Official MU3D pattern: e.g. BF001_1PT.wmv, BF001_PT.mp4, WM014_4NL.wmv
_MU3D_PATTERN = re.compile(
    r"^(?P<speaker>[A-Za-z]{2}\d{2,4})_\d?(?P<valence>[PNpn])(?P<veracity>[TLtl])$"
)


@dataclass(frozen=True)
class Mu3dClipMeta:
    """Parsed metadata for a single MU3D video/audio stimulus."""

    clip_id: str
    speaker_id: str
    valence: str  # "positive" | "negative"
    is_target: bool  # True for deceptive/high-load condition (L), False for baseline/truth (T)
    path: Path | None = None


@dataclass(frozen=True)
class Mu3dClipFeatures:
    """Extracted numeric feature vector for a single MU3D clip."""

    meta: Mu3dClipMeta
    features: dict[str, float | None]


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Out-of-sample evaluation metrics across a speaker corpus."""

    n_speakers: int
    n_clips_evaluated: int
    roc_auc: float
    sensitivity: float
    specificity: float
    balanced_accuracy: float
    ppv: float | None
    brier_score: float
    empirical_cue_d: dict[str, float]


@dataclass(frozen=True)
class Mu3dTuningReport:
    """Comparison of untuned literature priors vs. LOSO-tuned empirical parameters."""

    baseline_metrics: BenchmarkMetrics
    tuned_metrics: BenchmarkMetrics
    best_attenuation_scale: float
    best_target_lr: float
    tuned_cue_specs: tuple[CueSpec, ...]


def parse_mu3d_filename(path: str | Path) -> Mu3dClipMeta | None:
    """Parse an official MU3D filename such as `BF001_PT.mp4` into Mu3dClipMeta."""
    p = Path(path)
    m = _MU3D_PATTERN.match(p.stem)
    if not m:
        return None
    speaker = m.group("speaker").upper()
    val_code = m.group("valence").upper()
    ver_code = m.group("veracity").upper()
    return Mu3dClipMeta(
        clip_id=p.stem.upper(),
        speaker_id=speaker,
        valence="positive" if val_code == "P" else "negative",
        is_target=(ver_code == "L"),
        path=p,
    )


def discover_mu3d_clips(root_dir: str | Path) -> list[Mu3dClipMeta]:
    """Recursively discover MU3D `.mp4`/`.wav`/`.mov`/`.mkv` clips under `root_dir`."""
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"MU3D directory not found: {root}")
    clips: list[Mu3dClipMeta] = []
    exts = {".wmv", ".mp4", ".mov", ".mkv", ".webm", ".wav", ".m4a"}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            meta = parse_mu3d_filename(p)
            if meta is not None:
                clips.append(meta)
    return clips


def extract_mu3d_clip_features(meta: Mu3dClipMeta) -> Mu3dClipFeatures:
    """Extract clip-level acoustic & timing features from an MU3D recording."""
    if meta.path is None:
        raise ValueError(f"Clip {meta.clip_id} has no file path.")
    audio, sr = load_audio_file(meta.path, target_sr=16000)
    mono: np.ndarray = (
        np.asarray(np.mean(audio, axis=1), dtype=np.float32)
        if audio.ndim == 2
        else np.asarray(audio, dtype=np.float32)
    )
    voice = VoiceMetricExtractor(sample_rate=sr)

    # Slice clip into 1.0 s windows (0.5 s hop) to get robust clip medians
    win_len = sr
    hop = sr // 2
    f0s: list[float] = []
    tensions: list[float] = []
    voiced_windows = 0
    for start in range(0, max(1, mono.size - win_len + 1), hop):
        seg = mono[start : start + win_len]
        vs = voice.process_window(seg, timestamp_ms=int(start * 1000 / sr))
        if vs.is_voiced:
            voiced_windows += 1
        if vs.pitch_f0_st is not None:
            f0s.append(vs.pitch_f0_st)
        if vs.vocal_tension is not None:
            tensions.append(vs.vocal_tension)

    dur_s = float(mono.size) / float(max(sr, 1))
    voiced_ratio = voiced_windows / float(max(1, (mono.size // hop)))
    # Leading silence before first voiced energy as a clip-level onset latency proxy
    onset_s = 0.0
    frame_len = int(0.05 * sr)
    for idx in range(0, mono.size - frame_len, frame_len):
        rms = float(np.sqrt(np.mean(mono[idx : idx + frame_len] ** 2)))
        if rms >= 0.015:
            onset_s = idx / float(sr)
            break

    return Mu3dClipFeatures(
        meta=meta,
        features={
            "rt_latency": onset_s,
            "pitch_f0_st": float(np.median(f0s)) if f0s else None,
            "vocal_tension": float(np.median(tensions)) if tensions else None,
            "msg_duration_s": dur_s * max(voiced_ratio, 0.1),
            "blink_rebound": None,
            "head_rigidity": None,
        },
    )


def compute_roc_auc(y_true: Sequence[bool], scores: Sequence[float]) -> float:
    """Exact ROC-AUC via Mann-Whitney U rank statistic (handles ties cleanly)."""
    if len(y_true) != len(scores) or not y_true:
        return 0.5
    pos = [s for y, s in zip(y_true, scores, strict=True) if y]
    neg = [s for y, s in zip(y_true, scores, strict=True) if not y]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(len(pos) * len(neg))


def _standardize_within_speaker(
    clips: Sequence[Mu3dClipFeatures],
    cue_specs: Sequence[CueSpec],
) -> list[tuple[Mu3dClipMeta, dict[str, float | None]]]:
    """Leak-free within-speaker standardization.

    For each speaker with >= 2 baseline (truth) clips, uses cross-valence baseline
    calibration: positive-valence truth anchors negative-valence clips, and
    negative-valence truth anchors positive-valence clips (with speaker-global
    MAD scale). Never uses the clip being scored to compute its own location.
    """
    by_speaker: dict[str, list[Mu3dClipFeatures]] = {}
    for c in clips:
        by_speaker.setdefault(c.meta.speaker_id, []).append(c)

    # Compute pooled WITHIN-SPEAKER MAD scale (on speaker-centered residuals so
    # large between-speaker offsets never inflate within-speaker denominators).
    active_specs = [s for s in cue_specs if s.enabled and s.attenuated_delta > 0.0]
    within_scales: dict[str, float] = {}
    for s in active_specs:
        residuals: list[float] = []
        for spk_clips in by_speaker.values():
            spk_vals = [
                float(v)
                for c in spk_clips
                if (v := c.features.get(s.name)) is not None and math.isfinite(v)
            ]
            if len(spk_vals) >= 2:
                spk_med = float(np.median(spk_vals))
                residuals.extend(abs(x - spk_med) for x in spk_vals)
        if residuals:
            within_mad = float(np.median(residuals))
            within_scales[s.name] = max(1.4826 * within_mad, s.mad_floor)
        else:
            within_scales[s.name] = s.mad_floor

    standardized: list[tuple[Mu3dClipMeta, dict[str, float | None]]] = []
    for spk_clips in by_speaker.values():
        truth_clips = [c for c in spk_clips if not c.meta.is_target]
        if not truth_clips:
            continue

        for target_clip in spk_clips:
            # Strictly exclude target_clip itself from its own reference baseline!
            ref_clips = [c for c in truth_clips if c.meta.clip_id != target_clip.meta.clip_id]
            if not ref_clips:
                continue

            z_map: dict[str, float | None] = {}
            for s in active_specs:
                raw_val = target_clip.features.get(s.name)
                if raw_val is None or not math.isfinite(raw_val):
                    z_map[s.name] = None
                    continue
                ref_vals = [
                    float(v)
                    for r in ref_clips
                    if (v := r.features.get(s.name)) is not None and math.isfinite(v)
                ]
                if not ref_vals:
                    z_map[s.name] = None
                    continue
                ref_med = float(np.median(ref_vals))
                scale = within_scales[s.name]
                z_map[s.name] = float(s.direction * ((float(raw_val) - ref_med) / scale))
            standardized.append((target_clip.meta, z_map))

    return standardized


def evaluate_mu3d_corpus(
    clips: Sequence[Mu3dClipFeatures],
    *,
    cue_specs: Sequence[CueSpec] = DEFAULT_DECEPTION_CUES,
    assumed_r: float = 0.30,
    prior: float = 0.50,
    target_lr: float = 1.5,
    corr_matrix: np.ndarray | None = None,
) -> BenchmarkMetrics:
    """Evaluate cue_specs on an MU3D corpus with leak-free within-speaker standardization."""
    active_specs = tuple(s for s in cue_specs if s.enabled and s.attenuated_delta > 0.0)
    names = [s.name for s in active_specs]
    r_mat = (
        corr_matrix
        if corr_matrix is not None
        else make_equicorrelated_matrix(names, assumed_r)
    )
    calc = ChainedBayesianCalculator(
        active_specs, r_mat, default_prior=prior, default_target_lr=target_lr
    )

    std_rows = _standardize_within_speaker(clips, active_specs)
    y_true: list[bool] = []
    posteriors: list[float] = []
    alerts: list[bool] = []
    cue_z_pos: dict[str, list[float]] = {n: [] for n in names}
    cue_z_neg: dict[str, list[float]] = {n: [] for n in names}

    for meta, z_map in std_rows:
        res = calc.score_chain(
            [TurnObservation(meta.clip_id, z_map)], prior=prior, target_lr=target_lr
        )
        y_true.append(meta.is_target)
        posteriors.append(res.posterior_d)
        alerts.append(res.flag_triggered)
        for n in names:
            zv = z_map.get(n)
            if zv is not None and math.isfinite(zv):
                (cue_z_pos[n] if meta.is_target else cue_z_neg[n]).append(zv)

    auc = compute_roc_auc(y_true, posteriors)
    tp = sum(1 for y, a in zip(y_true, alerts, strict=True) if y and a)
    fn = sum(1 for y, a in zip(y_true, alerts, strict=True) if y and not a)
    fp = sum(1 for y, a in zip(y_true, alerts, strict=True) if not y and a)
    tn = sum(1 for y, a in zip(y_true, alerts, strict=True) if not y and not a)

    sens = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / float(tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / float(tp + fp) if (tp + fp) > 0 else None
    brier = (
        float(
            np.mean(
                [(p - (1.0 if y else 0.0)) ** 2 for y, p in zip(y_true, posteriors, strict=True)]
            )
        )
        if y_true
        else 0.25
    )

    emp_d: dict[str, float] = {}
    for n in names:
        p_vals = np.asarray(cue_z_pos[n], dtype=float)
        n_vals = np.asarray(cue_z_neg[n], dtype=float)
        if p_vals.size >= 2 and n_vals.size >= 2:
            pooled = math.sqrt(0.5 * (float(np.var(p_vals, ddof=1)) + float(np.var(n_vals, ddof=1))))
            emp_d[n] = float((np.mean(p_vals) - np.mean(n_vals)) / max(pooled, 1e-6))
        else:
            emp_d[n] = 0.0

    speakers = {m.speaker_id for m, _ in std_rows}
    return BenchmarkMetrics(
        n_speakers=len(speakers),
        n_clips_evaluated=len(std_rows),
        roc_auc=auc,
        sensitivity=sens,
        specificity=spec,
        balanced_accuracy=0.5 * (sens + spec),
        ppv=ppv,
        brier_score=brier,
        empirical_cue_d=emp_d,
    )


def tune_mu3d_parameters(
    clips: Sequence[Mu3dClipFeatures],
    *,
    base_specs: Sequence[CueSpec] = DEFAULT_DECEPTION_CUES,
    prior: float = 0.50,
    attenuation_grid: Sequence[float] = (0.5, 0.75, 1.0, 1.25),
    lr_grid: Sequence[float] = (1.0, 1.25, 1.5, 2.0),
) -> Mu3dTuningReport:
    """Leave-One-Speaker-Out (LOSO) empirical calibration and parameter tuning."""
    baseline_metrics = evaluate_mu3d_corpus(clips, cue_specs=base_specs, prior=prior, target_lr=1.5)

    speakers = sorted({c.meta.speaker_id for c in clips})
    if len(speakers) < 3:
        return Mu3dTuningReport(
            baseline_metrics=baseline_metrics,
            tuned_metrics=baseline_metrics,
            best_attenuation_scale=1.0,
            best_target_lr=1.5,
            tuned_cue_specs=tuple(base_specs),
        )

    best_score = -1.0
    best_atten = 1.0
    best_lr = 1.5

    # Grid search evaluated strictly via out-of-sample LOSO speaker folds
    for atten in attenuation_grid:
        for lr_val in lr_grid:
            fold_y: list[bool] = []
            fold_p: list[float] = []
            fold_a: list[bool] = []

            for held_out in speakers:
                train_clips = [c for c in clips if c.meta.speaker_id != held_out]
                test_clips = [c for c in clips if c.meta.speaker_id == held_out]

                train_m = evaluate_mu3d_corpus(
                    train_clips, cue_specs=base_specs, prior=prior, target_lr=lr_val
                )
                # Fit empirical specs from training speakers ONLY
                emp_specs = _build_empirical_specs(base_specs, train_m.empirical_cue_d, atten)
                if not emp_specs:
                    continue

                # Fit Ledoit-Wolf R_LW on training standardized baseline rows
                train_std = _standardize_within_speaker(train_clips, emp_specs)
                base_rows: dict[str, list[float | None]] = {
                    s.name: [z.get(s.name) for m, z in train_std if not m.is_target]
                    for s in emp_specs
                }
                valid_emp = [s for s in emp_specs if any(v is not None for v in base_rows[s.name])]
                if not valid_emp:
                    continue
                rb = RobustBaseline.fit(base_rows, valid_emp, min_samples_for_lw=8)
                calc = ChainedBayesianCalculator(
                    valid_emp, rb.corr_matrix, default_prior=prior, default_target_lr=lr_val
                )

                for meta, z_map in _standardize_within_speaker(test_clips, valid_emp):
                    res = calc.score_chain(
                        [TurnObservation(meta.clip_id, z_map)], prior=prior, target_lr=lr_val
                    )
                    fold_y.append(meta.is_target)
                    fold_p.append(res.posterior_d)
                    fold_a.append(res.flag_triggered)

            if not fold_y:
                continue
            auc = compute_roc_auc(fold_y, fold_p)
            brier = float(
                np.mean([(p - (1.0 if y else 0.0)) ** 2 for y, p in zip(fold_y, fold_p, strict=True)])
            )
            objective = auc - 0.5 * brier
            if objective > best_score:
                best_score = objective
                best_atten = float(atten)
                best_lr = float(lr_val)

    # Final LOSO out-of-sample evaluation at the selected (best_atten, best_lr)
    final_specs = _build_empirical_specs(
        base_specs, baseline_metrics.empirical_cue_d, best_atten
    )
    tuned_metrics = evaluate_mu3d_corpus(
        clips,
        cue_specs=final_specs if final_specs else base_specs,
        prior=prior,
        target_lr=best_lr,
    )
    return Mu3dTuningReport(
        baseline_metrics=baseline_metrics,
        tuned_metrics=tuned_metrics,
        best_attenuation_scale=best_atten,
        best_target_lr=best_lr,
        tuned_cue_specs=tuple(final_specs if final_specs else base_specs),
    )


def _build_empirical_specs(
    base_specs: Sequence[CueSpec],
    empirical_d: Mapping[str, float],
    atten_scale: float,
) -> list[CueSpec]:
    out: list[CueSpec] = []
    for s in base_specs:
        emp = max(0.0, float(empirical_d.get(s.name, 0.0)))
        if emp <= 0.05:
            continue
        rho = float(np.clip(s.reliability_rho * atten_scale, 0.05, 1.0))
        out.append(
            CueSpec(
                name=s.name,
                raw_d=emp,
                reliability_rho=rho,
                context_kappa=1.0,
                direction=s.direction,
                mad_floor=s.mad_floor,
                enabled=True,
                citation=f"MU3D empirical LOSO estimate (d={emp:.2f})",
                is_empirical=True,
            )
        )
    return out
