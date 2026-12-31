"""RAM-only Live Statement Feed Buffer and optional RTX 3090 Whisper Transcriber.

Privacy guardrail (AGENTS.md): Audio snippets stored in `LiveStatementBuffer`
live strictly in bounded RAM (default max 15 statements) and are NEVER written
to disk.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock, Thread
from typing import Any

import numpy as np

from msm_engine.capture.diarizer import detect_compute_device
from msm_engine.core.bus import DropOldestQueue
from msm_engine.scoring.bayesian_model import ChainedBayesianCalculator, RobustBaseline
from msm_engine.scoring.linguistic_metrics import compute_linguistic_metrics
from msm_engine.scoring.statement_analyzer import (
    StatementGrade,
    compute_word_disfluency_metrics,
    grade_statements,
    split_and_classify_statements,
)


@dataclass(frozen=True)
class LiveStatementClip:
    """In-memory-only statement grade paired with its RAM audio snippet for instant replay."""

    grade: StatementGrade
    audio_samples: np.ndarray  # 1-D float32, RAM only
    sample_rate: int = 16000


class LiveStatementBuffer:
    """Thread-safe bounded RAM ring buffer of recent live statements (zero disk writes)."""

    def __init__(self, max_items: int = 15) -> None:
        if max_items < 1:
            raise ValueError("max_items must be >= 1.")
        self._max_items = max_items
        self._items: deque[LiveStatementClip] = deque(maxlen=max_items)
        self._lock = Lock()

    @property
    def max_items(self) -> int:
        return self._max_items

    def push(self, clip: LiveStatementClip) -> None:
        with self._lock:
            self._items.append(clip)

    def get(self, statement_id: str) -> LiveStatementClip | None:
        with self._lock:
            for item in self._items:
                if item.grade.statement_id == statement_id:
                    return item
        return None

    def list_grades(self) -> list[StatementGrade]:
        with self._lock:
            return [item.grade for item in self._items]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


@dataclass(frozen=True)
class _UtteranceJob:
    start_ms: int
    end_ms: int
    audio: np.ndarray
    sample_rate: int
    raw_features: dict[str, float | None]


class LiveStatementTranscriber:
    """Background GPU/CPU Whisper transcriber converting completed live turns to StatementGrades."""

    def __init__(
        self,
        *,
        on_statement: Callable[[LiveStatementClip], None],
        get_baseline: Callable[[], RobustBaseline | None],
        get_calculator: Callable[[], ChainedBayesianCalculator],
        get_thresholds: Callable[[], tuple[float, float]] | None = None,
        model_size: str = "base",
        enabled: bool = False,
    ) -> None:
        self._on_statement = on_statement
        self._get_baseline = get_baseline
        self._get_calculator = get_calculator
        self._get_thresholds = get_thresholds
        self._model_size = model_size
        self.enabled = enabled
        self._queue: DropOldestQueue[_UtteranceJob] = DropOldestQueue(maxsize=4)
        self._thread: Thread | None = None
        self._model: Any = None
        self._counter = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = Thread(target=self._run, name="LiveStatementTranscriber", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._queue.close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def submit_utterance(
        self,
        *,
        start_ms: int,
        end_ms: int,
        audio: np.ndarray,
        sample_rate: int = 16000,
        raw_features: dict[str, float | None] | None = None,
    ) -> None:
        if not self.enabled or audio.size < int(0.4 * sample_rate):
            return
        self._queue.put(
            _UtteranceJob(
                start_ms=start_ms,
                end_ms=end_ms,
                audio=np.asarray(audio, dtype=np.float32).copy(),
                sample_rate=sample_rate,
                raw_features=dict(raw_features or {}),
            )
        )

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-untyped]

            hw = detect_compute_device()
            device = "cuda" if hw.cuda_ct2_ready else "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            self._model = WhisperModel(self._model_size, device=device, compute_type=compute_type)
            return self._model
        except Exception:
            return None

    def _run(self) -> None:
        while True:
            job = self._queue.get(timeout=0.5)
            if job is None:
                if self._queue._closed:
                    break
                continue
            if not self.enabled:
                continue
            model = self._ensure_model()
            if model is None:
                continue
            try:
                segs, _ = model.transcribe(job.audio, word_timestamps=True)
                seg_list = list(segs)
                raw_segs = [
                    (
                        job.start_ms + int(s.start * 1000),
                        job.start_ms + int(s.end * 1000),
                        str(s.text).strip(),
                    )
                    for s in seg_list
                    if str(s.text).strip()
                ]
                words_all: list[tuple[int, int, str]] = []
                for s in seg_list:
                    for w in getattr(s, "words", None) or []:
                        wt = str(getattr(w, "word", "")).strip()
                        if wt:
                            words_all.append(
                                (
                                    job.start_ms + int(round(float(w.start) * 1000.0)),
                                    job.start_ms + int(round(float(w.end) * 1000.0)),
                                    wt,
                                )
                            )
                spans = split_and_classify_statements(raw_segs, speaker="LIVE")
                if not spans:
                    continue
                rb = self._get_baseline()
                calc = self._get_calculator()
                mod_thr, strong_thr = (
                    self._get_thresholds() if self._get_thresholds is not None else (0.60, 0.75)
                )
                enriched_feats: list[dict[str, float | None]] = []
                for sp in spans:
                    feat = dict(job.raw_features)
                    sp_words = [
                        w for w in words_all if w[1] >= sp.start_ms and w[0] <= sp.end_ms
                    ]
                    disf = compute_word_disfluency_metrics(sp_words)
                    ling = compute_linguistic_metrics(sp.text)
                    feat["speech_rate_wps"] = disf.speech_rate_wps
                    feat["filler_density"] = disf.filler_density
                    feat["first_person_ratio"] = ling.first_person_ratio
                    feat["detail_specificity"] = ling.detail_specificity
                    feat["lexical_diversity"] = ling.lexical_diversity
                    feat["cognitive_complexity"] = ling.cognitive_complexity
                    enriched_feats.append(feat)

                grades = grade_statements(
                    spans,
                    enriched_feats,
                    baseline=rb,
                    calculator=calc,
                    moderate_threshold_prob=mod_thr,
                    strong_threshold_prob=strong_thr,
                )
                for g in grades:
                    self._counter += 1
                    labeled_g = StatementGrade(
                        statement_id=f"L{self._counter:02d}",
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
                        recommendation_label=g.recommendation_label,
                        classification_reason=g.classification_reason,
                        prior_d=g.prior_d,
                        prior_logit=g.prior_logit,
                        correlation_discount=g.correlation_discount,
                        total_logit=g.total_logit,
                        cue_contributions=g.cue_contributions,
                        oriented_z=g.oriented_z,
                        evaluation=g.evaluation,
                    )
                    self._on_statement(
                        LiveStatementClip(
                            grade=labeled_g,
                            audio_samples=job.audio,
                            sample_rate=job.sample_rate,
                        )
                    )
            except Exception:
                continue
