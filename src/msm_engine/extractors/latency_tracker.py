"""Turn-boundary response latency and utterance duration bookkeeper."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CompletedTurn:
    turn_index: int
    question_end_ms: int
    answer_start_ms: int
    answer_end_ms: int
    response_latency_s: float
    msg_duration_s: float
    pre_onset_clicks: float


class LatencyTracker:
    """Tracks [Q] probe mark -> first voiced onset -> utterance completion."""

    def __init__(self, silence_end_ms: int = 1200) -> None:
        self.silence_end_ms = silence_end_ms
        self._turn_index = 0
        self._question_end_ms: int | None = None
        self._answer_start_ms: int | None = None
        self._last_voiced_ms: int | None = None
        self._pre_onset_clicks: float = 0.0
        self.completed_turns: list[CompletedTurn] = []

    @property
    def awaiting_onset(self) -> bool:
        return self._question_end_ms is not None and self._answer_start_ms is None

    def mark_question_end(self, timestamp_ms: int) -> int:
        self._turn_index += 1
        self._question_end_ms = timestamp_ms
        self._answer_start_ms = None
        self._last_voiced_ms = None
        self._pre_onset_clicks = 0.0
        return self._turn_index

    def update(
        self,
        *,
        timestamp_ms: int,
        is_voiced: bool,
        click_bursts: float = 0.0,
    ) -> CompletedTurn | None:
        """Advance turn state machine; returns CompletedTurn when answer finishes."""
        if self._question_end_ms is None:
            return None

        if self._answer_start_ms is None:
            if not is_voiced:
                self._pre_onset_clicks += max(0.0, click_bursts)
                return None
            if timestamp_ms >= self._question_end_ms:
                self._answer_start_ms = timestamp_ms
                self._last_voiced_ms = timestamp_ms
            return None

        if is_voiced:
            self._last_voiced_ms = timestamp_ms
            return None

        if (
            self._last_voiced_ms is not None
            and (timestamp_ms - self._last_voiced_ms) >= self.silence_end_ms
        ):
            rt_s = max(0.0, (self._answer_start_ms - self._question_end_ms) / 1000.0)
            dur_s = max(0.0, (self._last_voiced_ms - self._answer_start_ms) / 1000.0)
            turn = CompletedTurn(
                turn_index=self._turn_index,
                question_end_ms=self._question_end_ms,
                answer_start_ms=self._answer_start_ms,
                answer_end_ms=self._last_voiced_ms,
                response_latency_s=rt_s,
                msg_duration_s=dur_s,
                pre_onset_clicks=self._pre_onset_clicks,
            )
            self.completed_turns.append(turn)
            self._question_end_ms = None
            self._answer_start_ms = None
            self._last_voiced_ms = None
            self._pre_onset_clicks = 0.0
            return turn

        return None
