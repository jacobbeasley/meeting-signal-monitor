"""Hands-free interviewer microphone VAD watcher for automatic turn-boundary (`[Q]`) stamping.

Privacy guardrail: Processes microphone audio strictly in RAM for speech-offset
timestamps (`question_end_ms`) and NEVER writes audio to disk.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from threading import Event, Thread

import numpy as np

from msm_engine.capture.protocols import AudioSource
from msm_engine.extractors.voice_metrics import VoiceMetricExtractor


class TurnBoundaryDetector:
    """Pure state machine detecting interviewer speech -> silence transitions."""

    def __init__(
        self,
        *,
        min_speech_ms: int = 350,
        end_silence_ms: int = 450,
        cooldown_ms: int = 1500,
    ) -> None:
        self.min_speech_ms = min_speech_ms
        self.end_silence_ms = end_silence_ms
        self.cooldown_ms = cooldown_ms

        self._in_speech = False
        self._speech_start_ms: int | None = None
        self._last_voiced_ms: int | None = None
        self._last_emitted_ms: int | None = None

    def reset(self) -> None:
        self._in_speech = False
        self._speech_start_ms = None
        self._last_voiced_ms = None
        self._last_emitted_ms = None

    def update(self, *, timestamp_ms: int, is_voiced: bool) -> int | None:
        """Feed a VAD decision; return `question_end_ms` when a completed turn ends."""
        if is_voiced:
            if not self._in_speech:
                self._in_speech = True
                self._speech_start_ms = timestamp_ms
            self._last_voiced_ms = timestamp_ms
            return None

        if not self._in_speech or self._speech_start_ms is None or self._last_voiced_ms is None:
            return None

        silence_dur = timestamp_ms - self._last_voiced_ms
        if silence_dur < self.end_silence_ms:
            return None

        speech_dur = self._last_voiced_ms - self._speech_start_ms
        end_ms = self._last_voiced_ms
        self._in_speech = False
        self._speech_start_ms = None
        self._last_voiced_ms = None

        if speech_dur < self.min_speech_ms:
            return None
        if self._last_emitted_ms is not None and (end_ms - self._last_emitted_ms) < self.cooldown_ms:
            return None
        self._last_emitted_ms = end_ms
        return end_ms


class InterviewerMicWatcher:
    """Background VAD monitor on the operator's mic that auto-triggers `on_question_end(ts_ms)`."""

    def __init__(
        self,
        *,
        audio_source: AudioSource,
        on_question_end: Callable[[int], None],
        hop_s: float = 0.15,
        vad_threshold: float = 0.50,
    ) -> None:
        self._audio = audio_source
        self._on_question_end = on_question_end
        self._hop_s = max(0.05, hop_s)
        self._voice = VoiceMetricExtractor(
            sample_rate=audio_source.sample_rate,
            vad_threshold=vad_threshold,
            use_opensmile=False,
        )
        self._detector = TurnBoundaryDetector()
        self._stop = Event()
        self._thread: Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._detector.reset()
        self._audio.start()
        self._thread = Thread(target=self._run, name="InterviewerMicWatcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)
            self._thread = None
        try:
            self._audio.stop()
        except Exception:
            pass

    def _run(self) -> None:
        while not self._stop.is_set():
            ts = int(time.time() * 1000)
            win = self._audio.read_window(0.25)
            if win.size >= 320:
                arr = np.asarray(win, dtype=np.float32)
                prob = self._voice._estimate_vad_prob(arr)
                ended = self._detector.update(
                    timestamp_ms=ts, is_voiced=prob >= self._voice.vad_threshold
                )
                if ended is not None:
                    self._on_question_end(ended)
            self._stop.wait(timeout=self._hop_s)
