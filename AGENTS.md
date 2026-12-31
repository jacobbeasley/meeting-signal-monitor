# AGENTS.md — Engineering & Scientific Guardrails

This file defines mandatory rules for human contributors and AI coding agents working on **Meeting Signal Monitor**.

---

## 1. Scientific & Ethical Naming Guardrails (NON-NEGOTIABLE)

Meta-analytic research demonstrates that no behavioral or contactless physiological cue reliably separates truth from deception in isolation (DePaulo et al., 2003; Bond & DePaulo, 2006; Hartwig & Bond, 2011; Luke, 2019).

- **NEVER** use the labels `"Lie Detected"`, `"Truth"`, `"Lie"`, `"Deceptive"`, or `"Veracity Score"` in any UI string, recommendation label, log message, alert banner, or export column.
- **ALWAYS** use calibrated, descriptive labels:
  - `"Baseline Nominal"`
  - `"Follow-Up Probe Suggested"`
  - `"High Script-Read Pattern"`
  - `"Elevated Combined Integrity Signal"`
- **Unit test enforcement:** `tests/engine/test_bayesian_edge_cases.py` MUST assert that `"lie"` (case-insensitive) never appears in `EvaluationResult.recommendation_label`.
- **Excluded cues MUST remain zero-weighted:** `pupillometry`, `nlp_gaze_direction`, and `vsa_microtremor` must remain explicitly disabled (`enabled=False`, `reliability_rho=0.0`) unless peer-reviewed replication overturns current consensus.
- **Privacy by default:** Raw audio and video frames MUST NEVER be written to disk unless the user explicitly passes `--save-debug`. Telemetry databases store numeric features, timestamps, and metadata only.

---

## 2. Strict Architectural Boundary: Engine vs. UI

The codebase is organized as two strictly separated packages under `src/` so the analysis engine can be reused independently (CLI, notebooks, local API, or future frontends):

```text
src/
├── msm_engine/   # Pure Python, headless, ZERO UI/Qt imports
└── msm_ui/       # PyQt6 + pyqtgraph desktop frontend (presentation only)
```

### Boundary Rules
1. **`msm_engine` MUST NEVER import `PyQt6`, `PySide6`, `pyqtgraph`, or anything from `msm_ui`.**
   - This rule MUST be enforced by an automated architectural test (`tests/test_architecture_boundaries.py`).
2. **`msm_ui` MUST NEVER implement statistical scoring, baseline fitting, signal DSP, or SQL queries directly.**
   - All scoring, capture, extraction, and storage run inside `msm_engine`.
   - `msm_ui` communicates with `msm_engine` exclusively through `EngineController`, typed immutable snapshots (`core/types.py`), and thread-safe observer callbacks / Qt signal adapters.
3. **Single source of truth for citations & presets:**
   - Academic citations live in `src/msm_engine/science/citations.py` (or JSON data loaded by it) and are shared by both the in-app **About & Science** view and documentation generators.
4. **Distinguish empirical vs. illustrative parameters:**
   - `DEFAULT_DECEPTION_CUES` uses literature meta-analytic effect sizes with documented attenuation ($\rho \cdot \kappa$).
   - `DEFAULT_SCRIPT_CUES` uses illustrative engineering targets awaiting empirical calibration; this distinction MUST be surfaced in code comments, docs, and the UI.

---

## 3. Environment & Packaging Guardrails

- **Python version:** Pin `>=3.11,<3.13` in `pyproject.toml` and manage dependencies with `uv`.
- **OpenCV packaging trap (Windows):** `mediapipe` bundles `opencv-contrib-python`. **NEVER** add `opencv-python` to dependencies—pin `opencv-contrib-python` only so the `cv2` namespace does not break on Windows.
- **Lean live install:**
  - Run `silero-vad` via `onnxruntime` (avoid mandatory PyTorch in the base install).
  - Keep heavy offline AI dependencies (`faster-whisper`, `pyannote.audio`, CUDA torch) in an optional `[offline-ai]` extra in `pyproject.toml`.
  - Offline import mode MUST still function without `[offline-ai]` or a Hugging Face token (using VAD / manual speaker segmentation fallback).
- **Audio capture (Windows & macOS):**
  - Windows 11 supports **both** zero-setup **WASAPI Loopback** (`pyaudiowpatch`) and isolated virtual audio (**VB-Cable**).
  - macOS supports **BlackHole 2ch** via Multi-Output Device.

---

## 4. Coding Standards & Threading Discipline

- **Typing:** Full type annotations (`from __future__ import annotations`, strict `mypy` / `ruff` clean). Use frozen `@dataclass` for cross-thread packets and evaluation results.
- **No blocking I/O on the Qt main thread:** All video capture, MediaPipe inference, audio DSP, offline file demuxing, and SQLite writes run on background workers with bounded queues (drop-oldest for frames) and 30 Hz UI refresh caps.
- **Numerical safety:**
  - Guard all `logit(p)` calls to strictly `(0, 1)`.
  - Use `np.linalg.solve(R_aa, delta)` instead of explicit matrix inversion.
  - Treat `None`, `NaN`, and `±inf` as missing cues via exact submatrix marginalization—never impute `0.0`.
  - Enforce `mad_floor > 0` on all cues.
- **Global hotkeys:** Never bind bare `Space` globally at the OS level (collides with Zoom/Teams unmute and typing). Use safe modifier combos for OS-global hotkeys (e.g., `Ctrl+Shift+Q`, `Ctrl+Shift+M`) while supporting single-key shortcuts (`Q`, `Space`, `C`, `M`, `E`) when the app window has focus.

---

## 5. Milestone Verification Gates

Before marking any milestone complete, run the full verification suite:

```bash
uv run ruff check src tests
uv run pytest
```

| Milestone | Scope | Required Gate |
| :--- | :--- | :--- |
| **M1: Math Core & Science Registry** | `msm_engine.scoring`, `msm_engine.science`, `docs/` | All `test_bayesian_*.py`, `test_robust_baseline.py`, and Monte Carlo validation pass; CLI readout matches worked literature table. |
| **M2: Engine Bus, Storage & Boundary** | `msm_engine.core`, `msm_engine.storage`, `EngineController` | `test_session_db.py` (WAL, cascade delete, zero raw A/V) and `test_architecture_boundaries.py` pass. |
| **M3: Live Capture & Extractors** | `msm_engine.capture`, `msm_engine.extractors` (incl. WASAPI + VB-Cable) | `test_script_metrics.py`, `test_audio_capture.py`, `test_face_metrics.py` pass with synthetic fixtures. |
| **M4: Offline Import & Audit** | `file_source.py`, `changepoint.py`, optional `diarizer.py` + `faster-whisper` | `test_file_source.py` + BH-FDR screening tests pass (with and without `[offline-ai]`). |
| **M5: Desktop UI & About/Science** | `msm_ui` (Simple View, Under-the-Covers Inspector, Matrix Lab, Import, Compact Pill, About & Science) | Headless `pytest-qt` smoke tests pass; no Qt main-thread blocking; real screenshots captured for `docs/images/`. |

---

## 6. Open-Source & Documentation Hygiene

- Keep `README.md`, `docs/mathematics.md`, `docs/academic_foundations.md`, and `docs/tutorial.md` updated whenever scoring equations, presets, or UX workflows change.
- Never commit user recordings, SQLite databases, API keys, or Hugging Face tokens (`data/` is gitignored).
- Every PR modifying math or cue weights must update or add corresponding unit tests in `tests/engine/`.
