"""Unit tests for v3.0 Accuracy & Engine Upgrades (A1-A5 + U5 headless helpers)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from msm_engine.capture.file_source import (
    OfflineAuditReport,
    rescore_report_with_baseline_window,
)
from msm_engine.capture.interviewer_vad import TurnBoundaryDetector
from msm_engine.controller import EngineController
from msm_engine.core.config import LocalLlmConfig, load_config, save_user_settings
from msm_engine.core.types import FaceSample, SessionMode, VoiceSample
from msm_engine.extractors.face_metrics import (
    FaceMetricExtractor,
    compute_blendshape_details,
    compute_rotation_angular_velocity_dps,
)
from msm_engine.scoring.bayesian_model import (
    EXTENDED_SIGNAL_CUES,
    BaselineDriftMonitor,
    ChainedBayesianCalculator,
    TurnObservation,
    fit_platt_calibration,
    format_top_drivers,
    make_equicorrelated_matrix,
)
from msm_engine.scoring.linguistic_metrics import ConsistencyFlag
from msm_engine.scoring.local_llm import (
    llm_classify_statement,
    llm_detect_semantic_contradictions,
    llm_suggest_followup_probe,
)
from msm_engine.scoring.statement_analyzer import (
    StatementGrade,
    StatementSpan,
    StatementType,
    retier_statement_grades,
)
from msm_engine.storage.report_exporter import (
    export_offline_report_html,
    export_offline_report_markdown,
    export_session_dossier_markdown,
)
from msm_engine.storage.session_db import SessionDatabase


def test_extended_cues_ridge_and_plain_english_drivers() -> None:
    """A1 + A3 + U1: EXTENDED_SIGNAL_CUES, ridge_lambda, and format_top_drivers."""
    names = [c.name for c in EXTENDED_SIGNAL_CUES]
    assert "lexical_diversity" in names
    assert "first_person_ratio" in names
    assert "facial_tension" in names
    assert "hnr_db" in names

    corr = make_equicorrelated_matrix(names, 0.30)
    calc_plain = ChainedBayesianCalculator(EXTENDED_SIGNAL_CUES, corr, ridge_lambda=0.0)
    calc_ridge = ChainedBayesianCalculator(EXTENDED_SIGNAL_CUES, corr, ridge_lambda=1.0)

    obs = TurnObservation(
        "t1",
        {
            "rt_latency": 2.2,
            "pitch_f0_st": 1.8,
            "lexical_diversity": 2.0,
            "facial_tension": 1.5,
        },
    )
    res_plain = calc_plain.score_chain([obs], prior=0.25)
    res_ridge = calc_ridge.score_chain([obs], prior=0.25)
    assert res_ridge.d_prime_multi < res_plain.d_prime_multi
    assert math.isfinite(res_ridge.posterior_d)

    drv = format_top_drivers(res_ridge.cue_contributions, max_items=3)
    assert "response delay" in drv
    assert "lie" not in drv.lower()


def test_platt_calibration_improves_overconfident_logits() -> None:
    """A3: 2-parameter Platt calibration learns sane scale/intercept on synthetic logits."""
    rng = np.random.default_rng(7)
    y = [True] * 30 + [False] * 30
    logits = list(rng.normal(2.5, 1.0, 30)) + list(rng.normal(-2.5, 1.0, 30))
    a, b = fit_platt_calibration(logits, y)
    assert 0.1 <= a <= 4.0
    assert -3.0 <= b <= 3.0


def test_dual_mic_turn_boundary_detector() -> None:
    """A2: TurnBoundaryDetector stamps question_end_ms after speech -> silence transition."""
    det = TurnBoundaryDetector(min_speech_ms=300, end_silence_ms=400, cooldown_ms=1000)
    # Short cough (< 300ms) ignored
    assert det.update(timestamp_ms=100, is_voiced=True) is None
    assert det.update(timestamp_ms=250, is_voiced=True) is None
    assert det.update(timestamp_ms=700, is_voiced=False) is None

    # Real question (1000ms -> 1500ms) followed by 450ms silence -> triggers at 1500ms
    assert det.update(timestamp_ms=1000, is_voiced=True) is None
    assert det.update(timestamp_ms=1500, is_voiced=True) is None
    assert det.update(timestamp_ms=1800, is_voiced=False) is None
    assert det.update(timestamp_ms=1950, is_voiced=False) == 1500


def test_3d_rotation_velocity_and_blendshape_composites() -> None:
    """A5: 3-D rotation velocity is distance-invariant; blendshapes expose lip-press & Duchenne."""
    r0 = np.eye(3)
    theta = math.radians(15.0)
    r1 = np.array(
        [
            [math.cos(theta), 0.0, math.sin(theta)],
            [0.0, 1.0, 0.0],
            [-math.sin(theta), 0.0, math.cos(theta)],
        ]
    )
    vel = compute_rotation_angular_velocity_dps(r0, r1, dt_s=0.5)
    assert vel == pytest.approx(30.0, abs=0.05)

    tension, aversion, lip_peak, duchenne = compute_blendshape_details(
        {
            "browDownLeft": 0.4,
            "browDownRight": 0.4,
            "mouthPressLeft": 0.8,
            "mouthPressRight": 0.6,
            "mouthSmileLeft": 0.6,
            "mouthSmileRight": 0.6,
            "cheekSquintLeft": 0.12,
            "cheekSquintRight": 0.12,
            "eyeLookOutLeft": 0.3,
        }
    )
    assert tension is not None and tension > 0.5
    assert lip_peak == pytest.approx(0.8)
    assert duchenne == pytest.approx(0.2, abs=0.02)
    assert aversion == pytest.approx(0.3)

    # Landmark overlay coordinates populated on FaceSample
    ext = FaceMetricExtractor(auto_discover_model=False)
    pts = np.full((478, 2), 0.5, dtype=float)
    pts[33] = [0.35, 0.45]
    pts[133] = [0.45, 0.45]
    pts[362] = [0.55, 0.45]
    pts[263] = [0.65, 0.45]
    s1 = ext.process_landmarks(timestamp_ms=100, landmarks_xy=pts, rotation_matrix=r0)
    s2 = ext.process_landmarks(timestamp_ms=600, landmarks_xy=pts, rotation_matrix=r1)
    assert s2.head_rot_vel_dps == pytest.approx(30.0, abs=0.1)
    assert s1.iris_left_xy is not None and s1.face_bbox_norm is not None


def test_baseline_drift_monitor_and_complex_question(tmp_path: Path) -> None:
    """A5: BaselineDriftMonitor detects sustained drift & complex_question softens positive load."""
    mon = BaselineDriftMonitor(ema_alpha=0.15, drift_z_threshold=1.2, min_samples=10)
    detected = False
    for _ in range(25):
        detected, mean_z = mon.update({"pitch_f0_st": 2.2, "facial_tension": 2.0})
    assert detected is True
    assert mean_z >= 1.2

    db = SessionDatabase(tmp_path / "drift.sqlite")
    ctrl = EngineController(db=db)
    ctrl.start_session(mode=SessionMode.LIVE)
    ctrl.start_calibration(duration_s=1.0)
    for i in range(15):
        ctrl.ingest_samples(
            timestamp_ms=1000 + i * 100,
            face=FaceSample(
                timestamp_ms=1000 + i * 100,
                confidence=0.95,
                blink_rebound=0.5 + 0.1 * (i % 3),
                head_motion_rms=0.4 + 0.05 * (i % 2),
                facial_tension=0.15 + 0.02 * (i % 2),
                quality_ok=True,
            ),
            voice=VoiceSample(
                timestamp_ms=1000 + i * 100,
                speech_prob=0.9,
                is_voiced=True,
                voiced_frame_count=10,
                pitch_f0_st=25.0 + 0.2 * (i % 3),
                vocal_tension=0.2 + 0.02 * (i % 2),
                hnr_db=14.0 + 0.5 * (i % 2),
                quality_ok=True,
            ),
        )
    ctrl.finish_calibration(now_ms=3000)

    hi_face = FaceSample(
        timestamp_ms=4000,
        confidence=0.95,
        blink_rebound=1.2,
        head_motion_rms=0.25,
        facial_tension=0.26,
        quality_ok=True,
    )
    hi_voice = VoiceSample(
        timestamp_ms=4000,
        speech_prob=0.95,
        is_voiced=True,
        voiced_frame_count=12,
        pitch_f0_st=26.2,
        vocal_tension=0.35,
        hnr_db=16.0,
        quality_ok=True,
    )
    snap_normal = ctrl.ingest_samples(timestamp_ms=4000, face=hi_face, voice=hi_voice)
    ctrl.set_complex_question(True)
    snap_complex = ctrl.ingest_samples(timestamp_ms=4250, face=hi_face, voice=hi_voice)
    assert snap_complex.complex_question_active is True
    assert snap_complex.posterior_d < snap_normal.posterior_d
    assert snap_normal.top_drivers_text != ""
    ctrl.stop_session()


def test_local_llm_mocked_and_guardrail_sanitized() -> None:
    """A4: Local LLM classification, semantic contradictions, and probe suggestions obey guardrails."""
    cfg = LocalLlmConfig(enabled=True, endpoint="http://127.0.0.1:11434", model="qwen2.5:7b")

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._data = json.dumps({"response": json.dumps(payload)}).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResp({"type": "fact", "reason": "Concrete date claim"}),
    ):
        cls_res = llm_classify_statement("I flew to Chicago on March 14.", cfg)
        assert cls_res is not None
        assert cls_res[0] == StatementType.FACT

    st1 = StatementGrade(
        statement_id="S01",
        start_ms=0,
        end_ms=2000,
        speaker="C",
        text="I led a team of 8 engineers in 2022.",
        statement_type=StatementType.FACT,
        posterior_d=0.40,
        posterior_r=0.20,
        llr=-0.2,
        tail_p_value=0.5,
        bh_fdr_pass=False,
        recommendation_label="Baseline Nominal",
    )
    st2 = StatementGrade(
        statement_id="S02",
        start_ms=3000,
        end_ms=5000,
        speaker="C",
        text="I worked solo as a freelancer all of 2022.",
        statement_type=StatementType.FACT,
        posterior_d=0.72,
        posterior_r=0.20,
        llr=1.2,
        tail_p_value=0.04,
        bh_fdr_pass=True,
        recommendation_label="Follow-Up Probe Suggested",
    )
    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResp(
            {
                "contradictions": [
                    {
                        "id_a": "S01",
                        "id_b": "S02",
                        "topic": "2022 role",
                        "explanation": "Claims leading 8 engineers vs working solo in 2022.",
                    }
                ]
            }
        ),
    ):
        flags = llm_detect_semantic_contradictions([st1, st2], cfg)
        assert len(flags) == 1
        assert flags[0].stmt_a_id == "S01" and flags[0].stmt_b_id == "S02"

    # Even if an LLM emits a forbidden word, sanitizer strips it per AGENTS.md
    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResp({"question": "Did you lie about 2022 dates?"}),
    ):
        q = llm_suggest_followup_probe(st2, "elevated vocal pitch", cfg)
        assert q is not None
        assert "lie" not in q.lower()


def test_config_user_persistence_retiering_rescore_and_dossier_exports(tmp_path: Path) -> None:
    """U4 + U5: user.toml persistence, instant re-tiering, manual baseline rescore & HTML/MD dossiers."""
    u_toml = tmp_path / "user.toml"
    save_user_settings(
        {
            "app": {"interviewer_mic_auto_probe": True, "save_debug_av": True},
            "bayesian": {"moderate_signal_threshold": 0.65, "strong_signal_threshold": 0.80},
            "local_llm": {"enabled": True, "model": "llama3.1:8b"},
        },
        user_path=u_toml,
    )
    cfg = load_config(user_path=u_toml)
    assert cfg.app.interviewer_mic_auto_probe is True
    assert cfg.app.save_debug_av is False  # Privacy guardrail enforced!
    assert cfg.bayesian.moderate_signal_threshold == pytest.approx(0.65)
    assert cfg.bayesian.strong_signal_threshold == pytest.approx(0.80)
    assert cfg.local_llm.enabled is True and cfg.local_llm.model == "llama3.1:8b"

    # Retier + manual baseline window rescore + HTML/MD export
    spans = (
        StatementSpan("S01", 0, 2000, "C", "I arrived at nine sharp.", StatementType.FACT),
        StatementSpan("S02", 2500, 4500, "C", "I submitted the contract on Monday.", StatementType.FACT),
        StatementSpan("S03", 5000, 7000, "C", "I never submitted the contract.", StatementType.FACT),
    )
    feats = (
        {"pitch_f0_st": 24.0, "vocal_tension": 0.2, "msg_duration_s": 2.0},
        {"pitch_f0_st": 24.5, "vocal_tension": 0.22, "msg_duration_s": 2.0},
        {"pitch_f0_st": 31.0, "vocal_tension": 0.9, "msg_duration_s": 1.0},
    )
    dummy_grade = StatementGrade(
        statement_id="S03",
        start_ms=5000,
        end_ms=7000,
        speaker="C",
        text="I never submitted the contract.",
        statement_type=StatementType.FACT,
        posterior_d=0.68,
        posterior_r=0.20,
        llr=1.2,
        tail_p_value=0.03,
        bh_fdr_pass=True,
        recommendation_label="Follow-Up Probe Suggested",
        cue_contributions={"pitch_f0_st": 0.9},
    )
    retiered = retier_statement_grades(
        [dummy_grade], moderate_threshold_prob=0.60, strong_threshold_prob=0.65
    )
    assert retiered[0].recommendation_label == "Strong Elevated Signal"
    assert retiered[0].posterior_d == pytest.approx(0.68)

    rep = OfflineAuditReport(
        source_path="demo_interview.mp4",
        duration_ms=7000,
        sample_rate=16000,
        diarization_backend="vad_fallback",
        whisper_available=True,
        baseline_window_ms=(0, 2000),
        segments=(),
        turn_probes=(),
        fdr_q=0.05,
        fdr_flagged_count=1,
        regime_shift_ms=(),
        statements=(dummy_grade,),
        consistency_flags=(
            ConsistencyFlag("S02", "S03", ("contract", "submitted"), "Polarity conflict"),
        ),
        statement_spans=spans,
        statement_raw_features=feats,
    )
    rescored = rescore_report_with_baseline_window(
        rep, 0, 4500, moderate_threshold_prob=0.60, strong_threshold_prob=0.75
    )
    assert rescored.baseline_window_ms == (0, 4500)
    assert len(rescored.statements) == 3

    md_p = export_offline_report_markdown(rescored, tmp_path / "dossier.md")
    html_p = export_offline_report_html(rescored, tmp_path / "dossier.html")
    sess_md = export_session_dossier_markdown(
        {"session": {"session_id": "s1", "mode": "live"}, "events": [], "turn_probes": [], "telemetry_frames": []},
        tmp_path / "sess.md",
    )
    assert "Meeting Signal Monitor" in md_p.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_p.read_text(encoding="utf-8")
    assert "Session Dossier" in sess_md.read_text(encoding="utf-8")
