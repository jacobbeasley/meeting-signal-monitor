# Changelog

All notable changes to **Meeting Signal Monitor** are documented in this file.

## [3.0.0] - 2026-12-30

### Open-Source Release & Packaging
- Released under **GNU General Public License v3.0 (`LICENSE`)** with [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md), and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
- Added GitHub Actions CI (`.github/workflows/ci.yml`), tag-triggered Release workflow (`.github/workflows/release.yml`), and standalone PyInstaller + Inno Setup installer builder (`packaging/`).
- Replaced real courtroom screenshot frames with a 100% synthetic mock-interviewee avatar and gated the 249 MB Real-Life Trial dataset download behind `MSM_RUN_RLT=1` in `pytest`.

### Accuracy Upgrades (`msm_engine`)
- Promoted empirically validated extended cues (`facial_tension`, `hnr_db`, `shimmer_db`, `speech_rate_wps`, `filler_density`, `first_person_ratio`, `detail_specificity`, `lexical_diversity`, `cognitive_complexity`) + `z_clip=3.0` winsorization into live monitoring, offline statement grading, and live Whisper statement transcription (`word_timestamps=True`).
- Added hands-free dual-mic interviewer VAD (`InterviewerMicWatcher` / `TurnBoundaryDetector`) for automatic `[Q]` turn-boundary stamping (RAM-only).
- Added ridge-stabilized precision weights (`ridge_lambda`) and nested out-of-fold 2-parameter Platt calibration (`fit_platt_calibration`), lifting Real-Life Trial 121-clip 5-fold CV accuracy to **66.1%** (Specificity **63.3%**, Brier **0.238**).
- Added opt-in 100% local Ollama LLM integration (`local_llm.py`) for semantic Fact/Opinion classification, semantic cross-turn contradiction detection, and Verifiability-Approach follow-up drafting.
- Added camera-distance-invariant 3-D angular head-rotation velocity, peak lip-press / Duchenne blendshape composites, long-call `BaselineDriftMonitor`, and `Complex Question (Soften Load)` mode.

### UX Upgrades (`msm_ui`)
- Added plain-English **Top Drivers** chips beneath gauges and on elevated statement cards.
- Added 2-tier UI Alert Sensitivity ladder (Amber `Follow-Up Probe Suggested` vs. Vibrant Orange `Strong Elevated Signal`, raw `P(D|E)` always visible) with live syncing across Live & Offline views and auto-persistence to gitignored `config/user.toml`.
- Added clickable side-by-side **Cross-Turn Consistency** comparison dialogs (`Compare Sxx ↔ Syy`) with Clip A/B playback.
- Added keyword search, sort (`Chronological` / `Highest Signal`), and instant RAM-only `▶ Replay` on live statement cards.
- Added smooth buffered offline clip playback, click-to-scrub timeline, draggable manual Neutral Baseline Window re-scoring, live Face & Iris overlay toggle, and 1-click **HTML / Markdown Session Dossier** export.

## [2.2.0] - 2026-12-25
- Added verbal CBCA & Reality-Monitoring linguistic cues (`linguistic_metrics.py`, Hauch et al., 2015) and rule-based cross-turn factual consistency checks.
- Added zero-token dominant-speaker pitch-clustering audio isolator (`isolate_dominant_speaker_audio`), voiced $F_0$ slope, `z_clip=3.0` winsorization, and 1-D temperature calibration (RLT 5-fold CV accuracy **64.5%**).

## [2.1.0] - 2026-12-25
- Added 3-state `"Uncertain / Insufficient Signal"` abstention band, MediaPipe 52 ARKit blendshapes, openSMILE `eGeMAPSv02` acoustic quality (`jitter_local`, `shimmer_db`, `hnr_db`), and Whisper word-timestamp disfluencies (RLT 5-fold CV accuracy **61.2%**).
- Added interactive Statement Feed, synced A/V clip playback, and RAM-only Live GPU Statement Feed.

## [2.0.0] - 2026-12-25
- Initial modular architecture (`msm_engine` headless engine + `msm_ui` PyQt6 desktop frontend): robust within-speaker Median/MAD baseline, Ledoit-Wolf shrinkage ($\hat{\mathbf{R}}_{\text{LW}}$), multivariate Gaussian LLR with exact missing-cue marginalization, chained $K$-turn updates, BH-FDR, PELT regime shifts, Compact Pill, Matrix Lab, and About & Science tab.
