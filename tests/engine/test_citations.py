"""Tests for the shared academic citation registry."""

from __future__ import annotations

from msm_engine.science.citations import (
    ACADEMIC_CITATIONS,
    CITATION_CATEGORIES,
    SCIENTIFIC_GUARDRAILS_SUMMARY,
    citations_by_category,
    search_citations,
)


def test_citations_registry_completeness() -> None:
    assert len(ACADEMIC_CITATIONS) >= 15
    keys = [c.key for c in ACADEMIC_CITATIONS]
    assert len(keys) == len(set(keys))
    for cit in ACADEMIC_CITATIONS:
        assert cit.url.startswith("https://")
        assert cit.category in CITATION_CATEGORIES
        if cit.doi is not None:
            assert cit.doi in cit.url

    grouped = citations_by_category()
    for cat in CITATION_CATEGORIES:
        assert len(grouped[cat]) >= 2


def test_citations_search() -> None:
    assert len(search_citations("")) == len(ACADEMIC_CITATIONS)
    matches = search_citations("ledoit")
    assert any(c.key == "ledoit_wolf_2004" for c in matches)
    refuted = search_citations("wiseman")
    assert any(c.status == "refuted_excluded" for c in refuted)
    assert "veracity" in SCIENTIFIC_GUARDRAILS_SUMMARY.lower()
