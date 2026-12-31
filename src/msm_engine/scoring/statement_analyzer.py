"""Statement-level Fact vs. Opinion segmentation and calibrated signal grading.

Splits timestamped transcripts into individual sentence-level statements,
classifies each as FACT, OPINION, or FILLER using fast local rules, and grades
each statement's audiovisual feature subset with correlation-corrected Bayesian
log-odds and Benjamini-Hochberg FDR (q = 0.05).

AGENTS.md guardrail: NEVER emits 'Truth', 'Lie', or 'Lie Detected' labels.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from msm_engine.scoring.bayesian_model import (
    ChainedBayesianCalculator,
    EvaluationResult,
    RobustBaseline,
    TurnObservation,
    benjamini_hochberg_fdr,
)


class StatementType(StrEnum):
    FACT = "fact"
    OPINION = "opinion"
    QUESTION = "question"
    FILLER = "filler"


@dataclass(frozen=True)
class StatementSpan:
    """A single timestamped sentence/clause classified as FACT, OPINION, or FILLER."""

    statement_id: str
    start_ms: int
    end_ms: int
    speaker: str
    text: str
    statement_type: StatementType
    classification_reason: str = ""


@dataclass(frozen=True)
class StatementGrade:
    """Calibrated audiovisual signal grade for a single timestamped statement clip."""

    statement_id: str
    start_ms: int
    end_ms: int
    speaker: str
    text: str
    statement_type: StatementType
    posterior_d: float
    posterior_r: float
    llr: float
    tail_p_value: float
    bh_fdr_pass: bool
    recommendation_label: str
    classification_reason: str = ""
    prior_d: float = 0.25
    prior_logit: float = -1.0986122886681098
    correlation_discount: float = 0.0
    total_logit: float = -1.0986122886681098
    cue_contributions: dict[str, float] = field(default_factory=dict)
    oriented_z: dict[str, float | None] = field(default_factory=dict)
    evaluation: EvaluationResult | None = None


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_OPINION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bi\s+(?:think|believe|feel|guess|suppose|assume|suspect|imagine)\b",
        r"\bin\s+my\s+(?:opinion|view|mind)\b",
        r"\b(?:probably|maybe|perhaps|possibly|seemingly|presumably)\b",
        r"\b(?:it\s+seems|it\s+feels|looks\s+like|sounds\s+like|kind\s+of|sort\s+of)\b",
        r"\b(?:should|could\s+be|might\s+be|may\s+be|hopefully)\b",
    )
)

_FACT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b\d+(?:[.,:/-]\d+)*\b",  # dates, numbers, times, dollar amounts
        r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
        r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|yesterday|last\s+week|last\s+year)\b",
        r"\b(?:i|we|he|she|they)\s+(?:was|were|did|didn't|never|went|saw|wrote|built|led|graduated|worked|told|called|sent|left|arrived|met|paid|bought|took|gave|had|have\s+never)\b",
        r"\b(?:never|always|specifically|exactly|definitely|actually)\b",
    )
)

_FILLER_RE = re.compile(
    r"^(?:um+|uh+|yeah|yes|no|okay|ok|right|sure|well|so|thanks|thank\s+you|hello|hi|good\s+morning)[.!?,\s]*$",
    re.IGNORECASE,
)


def classify_statement_text(text: str) -> tuple[StatementType, str]:
    """Classify a single sentence into FACT, OPINION, QUESTION, or FILLER."""
    cleaned = text.strip()
    if cleaned.endswith("?"):
        return StatementType.QUESTION, "Interviewer / speaker question"
    words = cleaned.split()
    if len(words) <= 2 or _FILLER_RE.match(cleaned):
        return StatementType.FILLER, "Short acknowledgement / filler"

    opinion_hits = sum(1 for pat in _OPINION_PATTERNS if pat.search(cleaned))
    fact_hits = sum(1 for pat in _FACT_PATTERNS if pat.search(cleaned))

    if opinion_hits > 0 and fact_hits == 0:
        return StatementType.OPINION, "Hedged or subjective phrasing"
    if opinion_hits > fact_hits:
        return StatementType.OPINION, "Predominantly hedged/opinion language"
    if fact_hits > 0:
        return StatementType.FACT, "Concrete assertion / verifiable detail"
    if len(words) >= 5:
        return StatementType.FACT, "Declarative proposition"
    return StatementType.FILLER, "Brief conversational remark"


def split_and_classify_statements(
    segments: Sequence[tuple[int, int, str]],
    *,
    speaker: str = "CANDIDATE",
) -> list[StatementSpan]:
    """Split (start_ms, end_ms, text) segments into sentence-level StatementSpans."""
    spans: list[StatementSpan] = []
    idx = 0
    for seg_start, seg_end, raw_text in segments:
        text = raw_text.strip()
        if not text:
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if not sentences:
            continue

        total_chars = sum(len(s) for s in sentences)
        dur = max(1, seg_end - seg_start)
        cursor = seg_start

        for s_i, sent in enumerate(sentences):
            frac = len(sent) / float(max(total_chars, 1))
            s_end = seg_end if s_i == len(sentences) - 1 else int(round(cursor + dur * frac))
            s_end = max(cursor + 100, min(s_end, max(seg_end, cursor + 100)))
            stype, reason = classify_statement_text(sent)
            idx += 1
            spans.append(
                StatementSpan(
                    statement_id=f"S{idx:02d}",
                    start_ms=cursor,
                    end_ms=s_end,
                    speaker=speaker,
                    text=sent,
                    statement_type=stype,
                    classification_reason=reason,
                )
            )
            cursor = s_end
    return spans


def grade_statements(
    spans: Sequence[StatementSpan],
    raw_features_per_span: Sequence[Mapping[str, float | None]],
    *,
    baseline: RobustBaseline | None,
    calculator: ChainedBayesianCalculator,
    prior: float = 0.25,
    target_lr: float = 1.5,
    fdr_q: float = 0.05,
    uncertainty_llr_margin: float = 0.40,
    moderate_threshold_prob: float | None = 0.60,
    strong_threshold_prob: float | None = 0.75,
    posterior_r_per_span: Sequence[float] | None = None,
) -> list[StatementGrade]:
    """Grade each StatementSpan's audiovisual features with BH-FDR across factual claims."""
    if len(spans) != len(raw_features_per_span):
        raise ValueError("spans and raw_features_per_span must have identical length.")

    raw_grades: list[
        tuple[
            StatementSpan,
            EvaluationResult,
            float,
            float,
            str,
            dict[str, float | None],
        ]
    ] = []
    fact_indices: list[int] = []
    fact_p_values: list[float] = []

    for i, (span, raw_feat) in enumerate(zip(spans, raw_features_per_span, strict=True)):
        z_map = (
            baseline.orient_and_standardize(raw_feat, z_clip=3.0)
            if baseline is not None
            else {k: None for k in raw_feat}
        )
        post_r = (
            float(posterior_r_per_span[i])
            if posterior_r_per_span is not None and i < len(posterior_r_per_span)
            else 0.20
        )
        obs = TurnObservation(turn_id=span.statement_id, oriented_z=z_map, timestamp_ms=span.start_ms)
        res = calculator.score_chain(
            [obs],
            prior=prior,
            target_lr=target_lr,
            posterior_script=post_r,
            uncertainty_llr_margin=uncertainty_llr_margin,
            moderate_threshold_prob=moderate_threshold_prob,
            strong_threshold_prob=strong_threshold_prob,
        )
        p_val = ChainedBayesianCalculator.llr_to_null_p_value(res.total_llr, res.d_prime_multi)

        if span.statement_type == StatementType.OPINION:
            label = "Opinion / Non-Factual"
        elif span.statement_type == StatementType.QUESTION:
            label = "Question / Prompt"
        elif span.statement_type == StatementType.FILLER:
            label = "Baseline Nominal"
        else:
            label = res.recommendation_label
            fact_indices.append(i)
            fact_p_values.append(p_val)

        raw_grades.append((span, res, post_r, p_val, label, dict(z_map)))

    fdr_pass_by_idx: dict[int, bool] = {}
    if fact_p_values:
        mask = benjamini_hochberg_fdr(fact_p_values, q=fdr_q)
        for idx, passed in zip(fact_indices, mask, strict=True):
            fdr_pass_by_idx[idx] = bool(passed)

    return [
        StatementGrade(
            statement_id=span.statement_id,
            start_ms=span.start_ms,
            end_ms=span.end_ms,
            speaker=span.speaker,
            text=span.text,
            statement_type=span.statement_type,
            posterior_d=res.posterior_d,
            posterior_r=pr,
            llr=res.total_llr,
            tail_p_value=pval,
            bh_fdr_pass=fdr_pass_by_idx.get(i, False),
            recommendation_label=label,
            classification_reason=span.classification_reason,
            prior_d=res.prior_d,
            prior_logit=res.prior_logit,
            correlation_discount=res.correlation_discount,
            total_logit=res.total_logit,
            cue_contributions=dict(res.cue_contributions),
            oriented_z=z_map,
            evaluation=res,
        )
        for i, (span, res, pr, pval, label, z_map) in enumerate(raw_grades)
    ]


def retier_statement_grades(
    grades: Sequence[StatementGrade],
    *,
    moderate_threshold_prob: float,
    strong_threshold_prob: float,
    uncertainty_llr_margin: float = 0.40,
    script_alert_threshold: float = 0.50,
) -> list[StatementGrade]:
    """Instantly re-tier existing StatementGrades under new UI sensitivity thresholds.

    Raw `posterior_d`, `llr`, `tail_p_value`, and `bh_fdr_pass` remain strictly unchanged.
    """
    out: list[StatementGrade] = []
    for g in grades:
        if g.statement_type in (
            StatementType.OPINION,
            StatementType.QUESTION,
            StatementType.FILLER,
        ):
            out.append(g)
            continue

        d_mod = g.posterior_d >= moderate_threshold_prob
        d_strong = g.posterior_d >= strong_threshold_prob
        r_flag = g.posterior_r >= script_alert_threshold

        if (d_mod or d_strong) and r_flag:
            new_label = "Elevated Combined Integrity Signal"
        elif r_flag:
            new_label = "High Script-Read Pattern"
        elif d_strong:
            new_label = "Strong Elevated Signal"
        elif d_mod:
            new_label = "Follow-Up Probe Suggested"
        elif uncertainty_llr_margin > 0.0 and abs(g.llr) < uncertainty_llr_margin:
            new_label = "Uncertain / Insufficient Signal"
        else:
            new_label = "Baseline Nominal"

        out.append(
            StatementGrade(
                statement_id=g.statement_id,
                start_ms=g.start_ms,
                end_ms=g.end_ms,
                speaker=g.speaker,
                text=g.text,
                statement_type=g.statement_type,
                posterior_d=g.posterior_d,
                posterior_r=g.posterior_r,
                llr=g.llr,
                tail_p_value=g.tail_p_value,
                bh_fdr_pass=g.bh_fdr_pass,
                recommendation_label=new_label,
                classification_reason=g.classification_reason,
                prior_d=g.prior_d,
                prior_logit=g.prior_logit,
                correlation_discount=g.correlation_discount,
                total_logit=g.total_logit,
                cue_contributions=dict(g.cue_contributions),
                oriented_z=dict(g.oriented_z),
                evaluation=g.evaluation,
            )
        )
    return out


@dataclass(frozen=True)
class DisfluencyMetrics:
    """Word-timestamped cognitive-load speech planning metrics."""

    speech_rate_wps: float | None
    mid_clause_pause_ratio: float | None
    filler_density: float | None
    word_count: int


_FILLER_TOKENS = {
    "um",
    "uh",
    "er",
    "erm",
    "ah",
    "hmm",
    "like",
    "well",
    "actually",
    "basically",
    "literally",
    "honestly",
    "probably",
    "maybe",
}


def compute_word_disfluency_metrics(
    words: Sequence[tuple[int, int, str]],
    *,
    pause_threshold_ms: int = 250,
) -> DisfluencyMetrics:
    """Compute speaking rate (WPS), mid-utterance pause ratio, and filler density from Whisper words."""
    if len(words) < 3:
        return DisfluencyMetrics(None, None, None, len(words))

    span_s = max(0.25, (words[-1][1] - words[0][0]) / 1000.0)
    wps = len(words) / span_s

    gaps = [max(0, words[i][0] - words[i - 1][1]) for i in range(1, len(words))]
    pauses = sum(1 for g in gaps if g >= pause_threshold_ms)
    pause_ratio = pauses / float(max(len(gaps), 1))

    cleaned = [re.sub(r"[^a-zA-Z']", "", w[2]).lower() for w in words]
    fillers = sum(1 for tok in cleaned if tok in _FILLER_TOKENS)
    filler_density = fillers / float(len(words))

    return DisfluencyMetrics(
        speech_rate_wps=float(wps),
        mid_clause_pause_ratio=float(pause_ratio),
        filler_density=float(filler_density),
        word_count=len(words),
    )
