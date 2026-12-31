"""Academic citations and scientific guardrail metadata registry."""

from __future__ import annotations

from msm_engine.science.citations import (
    ACADEMIC_CITATIONS,
    CITATION_CATEGORIES,
    SCIENTIFIC_GUARDRAILS_SUMMARY,
    AcademicCitation,
    citations_by_category,
    search_citations,
)

__all__ = [
    "ACADEMIC_CITATIONS",
    "CITATION_CATEGORIES",
    "SCIENTIFIC_GUARDRAILS_SUMMARY",
    "AcademicCitation",
    "citations_by_category",
    "search_citations",
]
