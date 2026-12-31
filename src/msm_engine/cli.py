"""Headless CLI entrypoint (`msm-engine`) with zero UI/Qt dependencies."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

from msm_engine.capture.audio_source import list_audio_devices
from msm_engine.capture.diarizer import detect_compute_device
from msm_engine.capture.file_source import OfflineFileAnalyzer
from msm_engine.capture.models import (
    ensure_face_landmarker_model,
    ensure_silero_vad_model,
)
from msm_engine.core.config import load_config
from msm_engine.science.mu3d_benchmark import (
    discover_mu3d_clips,
    extract_mu3d_clip_features,
    tune_mu3d_parameters,
)
from msm_engine.science.rlt_benchmark import DEFAULT_RLT_DIR, run_rlt_benchmark
from msm_engine.scoring.bayesian_model import format_preset_summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="msm-engine",
        description="Meeting Signal Monitor — Headless Analysis Engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("presets", help="Print worked literature decision matrix across all 4 presets.")
    sub.add_parser("devices", help="List available WASAPI Loopback and sounddevice audio inputs.")
    sub.add_parser(
        "download-models",
        help="Download MediaPipe face_landmarker.task and ONNX silero_vad.onnx into data/models/.",
    )

    mu3d_p = sub.add_parser(
        "benchmark-mu3d",
        help="Run leak-free within-speaker MU3D benchmark and LOSO parameter tuning.",
    )
    mu3d_p.add_argument("mu3d_dir", type=Path, help="Folder containing extracted MU3D video/audio clips.")
    mu3d_p.add_argument("--export-json", type=Path, default=None, help="Optional JSON report output.")

    rlt_p = sub.add_parser(
        "benchmark-rlt",
        help="Download (if missing) and run 5-fold CV benchmark on the 121-clip Real-Life Trial dataset.",
    )
    rlt_p.add_argument("--rlt-dir", type=Path, default=DEFAULT_RLT_DIR, help="Dataset cache folder.")
    rlt_p.add_argument("--audio-only", action="store_true", help="Skip video face-landmark extraction.")
    rlt_p.add_argument("--export-json", type=Path, default=None, help="Optional JSON report output.")

    audit_p = sub.add_parser("audit", help="Run offline BH-FDR & PELT audit on a recording.")
    audit_p.add_argument("file", type=Path, help="Path to audio/video recording.")
    audit_p.add_argument("--export-json", type=Path, default=None, help="Write JSON report path.")
    audit_p.add_argument("--whisper", action="store_true", help="Enable optional faster-whisper.")
    audit_p.add_argument("--hf-token", type=str, default=None, help="Optional HF token for pyannote.")
    audit_p.add_argument("--save-debug", action="store_true", help="Explicitly allow debug capture.")

    args = parser.parse_args(argv)

    if args.command == "presets":
        print(format_preset_summary())
        return 0

    if args.command == "devices":
        hw = detect_compute_device()
        gpu_txt = hw.gpu_name or "None detected"
        print(
            f"[compute        ] GPU={gpu_txt} | offline-AI device={hw.device} "
            f"(whisper={hw.whisper_compute_type}, torch_cuda={hw.cuda_torch_ready}, ct2_cuda={hw.cuda_ct2_ready})"
        )
        for dev in list_audio_devices():
            tag = " [DEFAULT]" if dev.is_default else ""
            print(f"[{dev.backend:15s}] id={dev.device_id:3d} | {dev.name}{tag}")
        return 0

    if args.command == "download-models":
        fl_path = ensure_face_landmarker_model()
        print(f"Downloaded MediaPipe FaceLandmarker -> {fl_path}")
        vad_path = ensure_silero_vad_model()
        print(f"Downloaded ONNX Silero VAD -> {vad_path}")
        return 0

    if args.command == "benchmark-mu3d":
        metas = discover_mu3d_clips(args.mu3d_dir)
        if not metas:
            print(f"No MU3D-formatted clips found in {args.mu3d_dir} (expected e.g. BF001_PT.mp4).")
            return 1
        print(f"Discovered {len(metas)} MU3D clips across {len({m.speaker_id for m in metas})} speakers.")
        feats = [extract_mu3d_clip_features(m) for m in metas]
        mu3d_report = tune_mu3d_parameters(feats)
        bm = mu3d_report.baseline_metrics
        tm = mu3d_report.tuned_metrics
        print(
            f"Untuned Priors | AUC={bm.roc_auc:.3f} | BalAcc={bm.balanced_accuracy:.3f} | "
            f"Sens={bm.sensitivity:.3f} | Spec={bm.specificity:.3f} | Brier={bm.brier_score:.3f}"
        )
        print(
            f"LOSO Tuned     | AUC={tm.roc_auc:.3f} | BalAcc={tm.balanced_accuracy:.3f} | "
            f"Sens={tm.sensitivity:.3f} | Spec={tm.specificity:.3f} | Brier={tm.brier_score:.3f} "
            f"(atten={mu3d_report.best_attenuation_scale:.2f}, LR*={mu3d_report.best_target_lr:.2f})"
        )
        if args.export_json is not None:
            args.export_json.parent.mkdir(parents=True, exist_ok=True)
            args.export_json.write_text(
                json.dumps(dataclasses.asdict(mu3d_report), indent=2), encoding="utf-8"
            )
            print(f"Exported MU3D benchmark report -> {args.export_json}")
        return 0

    if args.command == "benchmark-rlt":
        rlt_report = run_rlt_benchmark(args.rlt_dir, enable_video=not args.audio_only)
        rlt_um = rlt_report.untuned_metrics
        rlt_tm = rlt_report.cv_tuned_metrics
        print(
            f"RLT Clips={rlt_um.n_clips} (Dec={rlt_um.n_deceptive}, Tru={rlt_um.n_truthful}) | "
            f"Face-tracked={rlt_report.face_tracked_clips} | Audio={rlt_report.audio_extracted_clips}"
        )
        print(
            f"Untuned Priors | AUC={rlt_um.roc_auc:.3f} | Acc={rlt_um.accuracy * 100:.1f}% | "
            f"Sens={rlt_um.sensitivity * 100:.1f}% | Spec={rlt_um.specificity * 100:.1f}% | Brier={rlt_um.brier_score:.3f}"
        )
        print(
            f"5-Fold CV Tuned| AUC={rlt_tm.roc_auc:.3f} | Acc={rlt_tm.accuracy * 100:.1f}% | "
            f"Sens={rlt_tm.sensitivity * 100:.1f}% | Spec={rlt_tm.specificity * 100:.1f}% | Brier={rlt_tm.brier_score:.3f}"
        )
        print(
            f"3-Way [40-60%] | Decided={rlt_tm.decided_count}/{rlt_tm.n_clips} "
            f"(Abstained={rlt_tm.abstained_count}) | Decided Acc={rlt_tm.decided_accuracy * 100:.1f}% "
            f"| TP={rlt_tm.decided_tp} FN={rlt_tm.decided_fn} FP={rlt_tm.decided_fp} TN={rlt_tm.decided_tn}"
        )
        print(
            "Per-cue empirical Cohen's d (extended):",
            {k: round(v, 3) for k, v in rlt_tm.empirical_cue_d.items()},
        )
        if args.export_json is not None:
            args.export_json.parent.mkdir(parents=True, exist_ok=True)
            args.export_json.write_text(
                json.dumps(dataclasses.asdict(rlt_report), indent=2), encoding="utf-8"
            )
            print(f"Exported RLT benchmark report -> {args.export_json}")
        return 0

    if args.command == "audit":
        cfg = load_config(save_debug_av=bool(args.save_debug))
        analyzer = OfflineFileAnalyzer(
            prior_deception=cfg.bayesian.default_prior_deception,
            target_lr=cfg.bayesian.target_lr_probe,
            fdr_q=cfg.bayesian.bh_fdr_q,
        )
        report = analyzer.analyze_file(
            args.file,
            hf_token=args.hf_token,
            enable_whisper=bool(args.whisper),
        )
        print(
            f"Audited {report.source_path} ({report.duration_ms / 1000:.1f}s) | "
            f"backend={report.diarization_backend} | turns={len(report.turn_probes)} | "
            f"BH-FDR flagged (q={report.fdr_q})={report.fdr_flagged_count} | "
            f"PELT shifts={len(report.regime_shift_ms)}"
        )
        if args.export_json is not None:
            payload = dataclasses.asdict(report)
            args.export_json.parent.mkdir(parents=True, exist_ok=True)
            args.export_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Exported JSON report -> {args.export_json}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
