"""Verbal / Linguistic CBCA & Reality-Monitoring Cues + Cross-Turn Factual Consistency.

Grounded in:
- DePaulo et al. (2003), Psychological Bulletin, 129(1), 74-118.
- Hauch, Blandon-Gitlin, Masip, & Sporer (2015), Personality and Social Psychology Review,
  19(4), 307-342 (meta-analysis of linguistic cues to deception).

100% local, zero-cloud, deterministic NLP with an optional pluggable local-LLM hook.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from msm_engine.scoring.statement_analyzer import StatementGrade, StatementType

_WORD_RE = re.compile(r"[A-Za-z']+")
_NUM_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b")

_FIRST_PERSON_SINGULAR = {"i", "me", "my", "mine", "myself", "i'm", "i've", "i'd", "i'll"}
_TEMPORAL_SPATIAL_SENSORY = {
    "before", "after", "during", "when", "then", "yesterday", "today", "morning",
    "afternoon", "evening", "night", "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday", "january", "february", "march", "april", "may",
    "june", "july", "august", "september", "october", "november", "december",
    "inside", "outside", "behind", "beside", "under", "above", "kitchen", "office",
    "car", "house", "room", "street", "door", "window", "saw", "heard", "felt",
    "smelled", "looked", "watched", "noticed", "remember", "red", "blue", "black",
    "white", "loud", "quiet", "cold", "hot",
}
_COGNITIVE_COMPLEXITY = {
    "but", "except", "without", "however", "although", "though", "unless",
    "because", "since", "therefore", "instead", "rather", "until", "whether",
}
_NEGATIONS = {
    "no", "not", "never", "neither", "nor", "nothing", "nobody", "nowhere",
    "didn't", "don't", "doesn't", "wasn't", "weren't", "haven't", "hasn't",
    "hadn't", "couldn't", "wouldn't", "shouldn't", "can't", "won't",
}
_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "at", "for", "with",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "it",
    "he", "she", "they", "we", "you", "his", "her", "their", "our", "your",
    "sir", "ma'am", "yes", "yeah", "okay", "ok", "did", "do", "does", "have",
    "has", "had", "just", "very", "really", "about", "from", "into", "over",
} | _FIRST_PERSON_SINGULAR | _NEGATIONS


@dataclass(frozen=True)
class LinguisticMetrics:
    """Psycholinguistic cognitive-load & Reality-Monitoring features for a transcript."""

    first_person_ratio: float | None
    detail_specificity: float | None
    lexical_diversity: float | None
    cognitive_complexity: float | None
    word_count: int


@dataclass(frozen=True)
class ConsistencyFlag:
    """Potential cross-turn factual contradiction between two FACT statements."""

    stmt_a_id: str
    stmt_b_id: str
    shared_terms: tuple[str, ...]
    summary: str
    severity: str = "probe"


def compute_linguistic_metrics(text: str, *, mattr_window: int = 25) -> LinguisticMetrics:
    """Compute first-person ratio, detail specificity, MATTR diversity, and cognitive complexity."""
    tokens = [m.group(0).lower() for m in _WORD_RE.finditer(text)]
    n = len(tokens)
    if n < 5:
        return LinguisticMetrics(None, None, None, None, n)

    fp_count = sum(1 for t in tokens if t in _FIRST_PERSON_SINGULAR)
    num_count = len(_NUM_RE.findall(text))
    detail_count = sum(1 for t in tokens if t in _TEMPORAL_SPATIAL_SENSORY) + num_count
    cog_count = sum(1 for t in tokens if t in _COGNITIVE_COMPLEXITY)

    # Moving-Average Type-Token Ratio (MATTR) — length-invariant lexical diversity
    if n <= mattr_window:
        mattr = len(set(tokens)) / float(n)
    else:
        win_ttrs = [
            len(set(tokens[i : i + mattr_window])) / float(mattr_window)
            for i in range(n - mattr_window + 1)
        ]
        mattr = sum(win_ttrs) / float(len(win_ttrs))

    return LinguisticMetrics(
        first_person_ratio=fp_count / float(n),
        detail_specificity=detail_count / float(n),
        lexical_diversity=float(mattr),
        cognitive_complexity=cog_count / float(n),
        word_count=n,
    )


def _content_terms(text: str) -> set[str]:
    return {
        m.group(0).lower()
        for m in _WORD_RE.finditer(text)
        if len(m.group(0)) >= 3 and m.group(0).lower() not in _STOPWORDS
    }


def _has_negation(text: str) -> bool:
    return any(m.group(0).lower() in _NEGATIONS for m in _WORD_RE.finditer(text))


def check_cross_turn_consistency(statements: Sequence[StatementGrade]) -> list[ConsistencyFlag]:
    """Detect potential negation or numeric contradictions across FACT statements."""
    facts = [s for s in statements if s.statement_type == StatementType.FACT]
    flags: list[ConsistencyFlag] = []

    for i in range(len(facts)):
        a = facts[i]
        terms_a = _content_terms(a.text)
        neg_a = _has_negation(a.text)
        nums_a = set(_NUM_RE.findall(a.text))
        if not terms_a:
            continue

        for j in range(i + 1, len(facts)):
            b = facts[j]
            terms_b = _content_terms(b.text)
            shared = sorted(terms_a & terms_b)
            if len(shared) < 2:
                continue

            neg_b = _has_negation(b.text)
            nums_b = set(_NUM_RE.findall(b.text))

            if neg_a != neg_b:
                flags.append(
                    ConsistencyFlag(
                        stmt_a_id=a.statement_id,
                        stmt_b_id=b.statement_id,
                        shared_terms=tuple(shared[:5]),
                        summary=(
                            f"Potential polarity conflict between {a.statement_id} and {b.statement_id} "
                            f"on shared terms ({', '.join(shared[:4])})"
                        ),
                    )
                )
            elif nums_a and nums_b and nums_a.isdisjoint(nums_b):
                flags.append(
                    ConsistencyFlag(
                        stmt_a_id=a.statement_id,
                        stmt_b_id=b.statement_id,
                        shared_terms=tuple(shared[:5]),
                        summary=(
                            f"Different figures ({', '.join(sorted(nums_a))} vs. {', '.join(sorted(nums_b))}) "
                            f"between {a.statement_id} and {b.statement_id} on ({', '.join(shared[:3])})"
                        ),
                    )
                )
    return flags
