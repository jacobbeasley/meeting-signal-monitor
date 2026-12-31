# Contributing to Meeting Signal Monitor

Thank you for your interest in contributing to **Meeting Signal Monitor**! Before opening an issue or pull request, please read [`AGENTS.md`](AGENTS.md) and [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

## Core Guardrails (Non-Negotiable)

1. **Scientific & Ethical Naming:**
   - Never introduce veracity labels (`"Lie Detected"`, `"Truth"`, `"Lie"`, `"Deceptive"`, `"Veracity Score"`) in UI strings, recommendation labels, logs, or exports.
   - Use calibrated descriptive labels (`"Baseline Nominal"`, `"Uncertain / Insufficient Signal"`, `"Follow-Up Probe Suggested"`, `"Strong Elevated Signal"`, `"High Script-Read Pattern"`, `"Elevated Combined Integrity Signal"`).
   - Permanently excluded pseudoscientific cues (`pupillometry`, `nlp_gaze_direction`, `vsa_microtremor`) must remain zero-weighted unless peer-reviewed replication overturns scientific consensus.
2. **Strict Engine vs. UI Separation:**
   - `src/msm_engine/` must remain 100% headless with **zero** Qt/UI imports.
   - `src/msm_ui/` must remain presentation-only with **zero** direct SQLite, scikit-learn, MediaPipe, openSMILE, or PyAV imports.
   - Automated architectural tests (`tests/test_architecture_boundaries.py`) enforce this boundary in CI.
3. **Privacy by Default:**
   - Never write raw audio or video frames to disk unless `--save-debug` is explicitly passed on the CLI.
   - Never commit `data/`, recordings, SQLite databases, speaker baseline JSONs, `config/user.toml`, or API/HF tokens.
4. **Evidence for New Cues or Weights:**
   - Any PR adding or modifying a cue, weight, or statistical equation must:
     - Cite peer-reviewed evidence in `src/msm_engine/science/citations.py` and `docs/academic_foundations.md` (or explicitly flag `is_empirical=False` for illustrative engineering targets).
     - Update `docs/mathematics.md` if equations change.
     - Add or update unit tests in `tests/engine/`.

## Local Development Setup

```bash
# Python 3.11 or 3.12 via uv
uv sync --extra desktop --extra voice-dsp --extra dev

# Run lint, strict type-checking, and full headless test suite
uv run ruff check src tests
uv run mypy src
QT_QPA_PLATFORM=offscreen uv run pytest
```

> **Note on the 249 MB Real-Life Trial benchmark:** By default, `uv run pytest` skips the live external dataset download so tests finish quickly offline. To include the full Real-Life Trial integration test, set `MSM_RUN_RLT=1` before running `pytest`.

## Packaging Note (Windows)

`mediapipe` bundles `opencv-contrib-python`. Never add standard `opencv-python` to `pyproject.toml`, as installing both packages breaks the `cv2` namespace on Windows.

## License

By submitting a contribution, you agree that your contributions will be licensed under the **GNU General Public License v3.0 (GPL-3.0)** (see [`LICENSE`](LICENSE)).
