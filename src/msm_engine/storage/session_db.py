"""SQLite WAL session telemetry storage and background batch writer.

Privacy guardrail: Stores numeric telemetry, timestamps, baselines, and event
metadata ONLY. Never persists raw audio or video frames.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any

from msm_engine.core.types import EngineEvent, TelemetrySnapshot, TurnProbeRecord
from msm_engine.scoring.bayesian_model import RobustBaseline


def _resolve_schema_path() -> Path:
    local = Path(__file__).with_name("schema.sql")
    if local.is_file():
        return local
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass is not None:
        frozen = Path(str(meipass)) / "msm_engine" / "storage" / "schema.sql"
        if frozen.is_file():
            return frozen
    return local


@dataclass(frozen=True)
class SessionSummary:
    session_id: str
    mode: str
    preset_name: str
    started_at_iso: str
    ended_at_iso: str | None
    source_video: str | None
    source_audio: str | None
    prior_deception: float
    prior_script: float
    notes: str | None
    frame_count: int = 0
    probe_count: int = 0
    event_count: int = 0


class SessionDatabase:
    """Thread-safe SQLite WAL repository for telemetry, probes, baselines, and events."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        schema_sql = _resolve_schema_path().read_text(encoding="utf-8")
        with self._lock, self._connect() as conn:
            conn.executescript(schema_sql)

    def create_session(
        self,
        *,
        session_id: str,
        mode: str,
        preset_name: str,
        prior_deception: float,
        prior_script: float,
        source_video: str | None = None,
        source_audio: str | None = None,
        notes: str | None = None,
    ) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, mode, preset_name, started_at_iso,
                    source_video, source_audio, prior_deception, prior_script, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    mode,
                    preset_name,
                    now_iso,
                    source_video,
                    source_audio,
                    prior_deception,
                    prior_script,
                    notes,
                ),
            )

    def end_session(self, session_id: str, notes: str | None = None) -> None:
        now_iso = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            if notes is not None:
                conn.execute(
                    "UPDATE sessions SET ended_at_iso = ?, notes = ? WHERE session_id = ?",
                    (now_iso, notes, session_id),
                )
            else:
                conn.execute(
                    "UPDATE sessions SET ended_at_iso = ? WHERE session_id = ?",
                    (now_iso, session_id),
                )

    def save_baseline(
        self,
        *,
        session_id: str,
        branch: str,
        window_start_ms: int,
        window_end_ms: int,
        baseline: RobustBaseline,
    ) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO baselines (
                    session_id, branch, window_start_ms, window_end_ms,
                    sample_count, shrinkage_alpha, used_identity_fb, profile_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    branch,
                    window_start_ms,
                    window_end_ms,
                    baseline.sample_count,
                    baseline.shrinkage_alpha,
                    1 if baseline.used_identity_fallback else 0,
                    baseline.to_json(),
                ),
            )
            return int(cur.lastrowid or 0)

    def insert_telemetry_batch(self, snapshots: list[TelemetrySnapshot]) -> int:
        if not snapshots:
            return 0
        rows = [
            (
                s.session_id,
                s.timestamp_ms,
                s.confidence,
                s.blink_rate_bpm,
                s.blink_delta,
                s.head_motion_rms,
                s.gaze_x_norm,
                s.f0_semitones,
                s.vocal_tension,
                s.sweep_periodicity,
                s.posterior_d,
                s.posterior_r,
                s.integrity_union,
            )
            for s in snapshots
        ]
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO telemetry_frames (
                    session_id, ts_ms, confidence, blink_rate_bpm, blink_delta,
                    head_motion_rms, gaze_x_norm, f0_semitones, vocal_tension,
                    sweep_periodicity, posterior_d, posterior_r, integrity_union
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def insert_turn_probes(self, session_id: str, probes: list[TurnProbeRecord]) -> int:
        if not probes:
            return 0
        rows = [
            (
                session_id,
                p.turn_index,
                p.question_end_ms,
                p.answer_start_ms,
                p.answer_end_ms,
                p.response_latency_s,
                p.msg_duration_s,
                p.pre_onset_clicks,
                p.boundary_pause_ratio,
                p.turn_llr,
                p.chain_posterior_d,
                p.tail_p_value,
                None if p.bh_fdr_pass is None else (1 if p.bh_fdr_pass else 0),
            )
            for p in probes
        ]
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO turn_probes (
                    session_id, turn_index, question_end_ms, answer_start_ms, answer_end_ms,
                    response_latency_s, msg_duration_s, pre_onset_clicks, boundary_pause_rat,
                    turn_llr, chain_posterior_d, tail_p_value, bh_fdr_pass
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def insert_events(self, events: list[EngineEvent]) -> int:
        if not events:
            return 0
        rows = [
            (
                e.session_id,
                e.timestamp_ms,
                e.event_type,
                e.severity,
                e.score_value,
                json.dumps({"summary": e.summary, **e.payload}),
            )
            for e in events
        ]
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO events (
                    session_id, ts_ms, event_type, severity, score_value, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def list_sessions(self) -> list[SessionSummary]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    s.*,
                    (SELECT COUNT(*) FROM telemetry_frames t WHERE t.session_id = s.session_id) AS frame_count,
                    (SELECT COUNT(*) FROM turn_probes p WHERE p.session_id = s.session_id) AS probe_count,
                    (SELECT COUNT(*) FROM events e WHERE e.session_id = s.session_id) AS event_count
                FROM sessions s
                ORDER BY s.started_at_iso DESC
                """
            ).fetchall()
        return [
            SessionSummary(
                session_id=r["session_id"],
                mode=r["mode"],
                preset_name=r["preset_name"],
                started_at_iso=r["started_at_iso"],
                ended_at_iso=r["ended_at_iso"],
                source_video=r["source_video"],
                source_audio=r["source_audio"],
                prior_deception=float(r["prior_deception"]),
                prior_script=float(r["prior_script"]),
                notes=r["notes"],
                frame_count=int(r["frame_count"]),
                probe_count=int(r["probe_count"]),
                event_count=int(r["event_count"]),
            )
            for r in rows
        ]

    def get_session_telemetry(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM telemetry_frames WHERE session_id = ? ORDER BY ts_ms ASC",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session_probes(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM turn_probes WHERE session_id = ? ORDER BY turn_index ASC",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session_events(self, session_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY ts_ms ASC",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_session(self, session_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def export_session_dict(self, session_id: str) -> dict[str, Any]:
        with self._connect() as conn:
            sess = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
            if sess is None:
                raise KeyError(f"Session '{session_id}' not found.")
            baselines = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM baselines WHERE session_id = ?", (session_id,)
                ).fetchall()
            ]
        return {
            "session": dict(sess),
            "baselines": baselines,
            "turn_probes": self.get_session_probes(session_id),
            "events": self.get_session_events(session_id),
            "telemetry_frames": self.get_session_telemetry(session_id),
        }

    def export_session_json(self, session_id: str, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.export_session_dict(session_id)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    def export_session_csv(self, session_id: str, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        frames = self.get_session_telemetry(session_id)
        fieldnames = [
            "session_id",
            "ts_ms",
            "confidence",
            "blink_rate_bpm",
            "blink_delta",
            "head_motion_rms",
            "gaze_x_norm",
            "f0_semitones",
            "vocal_tension",
            "sweep_periodicity",
            "posterior_d",
            "posterior_r",
            "integrity_union",
        ]
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(frames)
        return out


class SessionDbWriter:
    """Background batch writer flushing queued telemetry & events every `flush_interval_s`."""

    def __init__(self, db: SessionDatabase, flush_interval_s: float = 1.0) -> None:
        self._db = db
        self._flush_interval_s = max(flush_interval_s, 0.05)
        self._lock = Lock()
        self._telemetry_buf: list[TelemetrySnapshot] = []
        self._event_buf: list[EngineEvent] = []
        self._probe_buf: list[tuple[str, TurnProbeRecord]] = []
        self._stop = Event()
        self._thread: Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = Thread(target=self._run, name="SessionDbWriter", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self.flush()

    def enqueue_telemetry(self, snap: TelemetrySnapshot) -> None:
        with self._lock:
            self._telemetry_buf.append(snap)

    def enqueue_event(self, event: EngineEvent) -> None:
        with self._lock:
            self._event_buf.append(event)

    def enqueue_probe(self, session_id: str, probe: TurnProbeRecord) -> None:
        with self._lock:
            self._probe_buf.append((session_id, probe))

    def flush(self) -> None:
        with self._lock:
            telem = self._telemetry_buf
            events = self._event_buf
            probes = self._probe_buf
            self._telemetry_buf = []
            self._event_buf = []
            self._probe_buf = []

        if telem:
            self._db.insert_telemetry_batch(telem)
        if events:
            self._db.insert_events(events)
        if probes:
            by_session: dict[str, list[TurnProbeRecord]] = {}
            for sid, p in probes:
                by_session.setdefault(sid, []).append(p)
            for sid, plist in by_session.items():
                self._db.insert_turn_probes(sid, plist)

    def _run(self) -> None:
        while not self._stop.wait(timeout=self._flush_interval_s):
            self.flush()
