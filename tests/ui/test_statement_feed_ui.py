"""pytest-qt tests for StatementFeedWidget filter pills and click-to-inspect behavior."""

from __future__ import annotations

from pytestqt.qtbot import QtBot

from msm_engine.scoring.statement_analyzer import StatementGrade, StatementType
from msm_ui.statement_feed import StatementFeedWidget


def _sample_grades() -> list[StatementGrade]:
    return [
        StatementGrade(
            statement_id="S01",
            start_ms=0,
            end_ms=2000,
            speaker="CANDIDATE",
            text="I built the Kubernetes cluster in 2023.",
            statement_type=StatementType.FACT,
            posterior_d=0.68,
            posterior_r=0.20,
            llr=1.8,
            tail_p_value=0.01,
            bh_fdr_pass=True,
            recommendation_label="Follow-Up Probe Suggested",
            classification_reason="Concrete assertion / verifiable detail",
        ),
        StatementGrade(
            statement_id="S02",
            start_ms=2500,
            end_ms=4500,
            speaker="CANDIDATE",
            text="I think it probably worked out well.",
            statement_type=StatementType.OPINION,
            posterior_d=0.40,
            posterior_r=0.15,
            llr=0.2,
            tail_p_value=0.40,
            bh_fdr_pass=False,
            recommendation_label="Opinion / Non-Factual",
            classification_reason="Hedged or subjective phrasing",
        ),
        StatementGrade(
            statement_id="S03",
            start_ms=5000,
            end_ms=6500,
            speaker="INTERVIEWER",
            text="Did you write the deployment scripts yourself?",
            statement_type=StatementType.QUESTION,
            posterior_d=0.30,
            posterior_r=0.10,
            llr=0.0,
            tail_p_value=0.50,
            bh_fdr_pass=False,
            recommendation_label="Question / Prompt",
            classification_reason="Interviewer / speaker question",
        ),
    ]


def test_statement_feed_filtering_and_selection(qtbot: QtBot) -> None:
    feed = StatementFeedWidget()
    qtbot.addWidget(feed)
    selected: list[StatementGrade] = []
    feed.statement_selected.connect(selected.append)

    feed.set_statements(_sample_grades())
    assert feed.total_count == 3
    assert feed.visible_count == 3
    assert len(selected) == 1 and selected[0].statement_id == "S01"

    feed.set_filter("fact")
    assert feed.visible_count == 1
    feed.set_filter("flagged")
    assert feed.visible_count == 1
    feed.set_filter("opinion")
    assert feed.visible_count == 1
    feed.set_filter("question")
    assert feed.visible_count == 1
    feed.set_filter("all")
    assert feed.visible_count == 3
