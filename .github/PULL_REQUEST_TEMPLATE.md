## Summary
<!-- Briefly describe what this PR changes and why. -->

## Scientific & Architectural Guardrail Checklist
- [ ] **No veracity / "lie" labels:** No UI string, recommendation label, log message, or export column uses `"Lie Detected"`, `"Truth"`, `"Lie"`, `"Deceptive"`, or `"Veracity Score"`.
- [ ] **Engine vs. UI boundary preserved:** `src/msm_engine/` has zero Qt/UI imports; `src/msm_ui/` has zero direct SQLite, scikit-learn, MediaPipe, openSMILE, or PyAV imports (`tests/test_architecture_boundaries.py` passes).
- [ ] **Privacy by default:** Zero raw audio or video frames written to disk unless `--save-debug` is passed; no `data/` or `config/user.toml` committed.
- [ ] **Citations & tests updated:** Any change to scoring math, cues, or weights updates `src/msm_engine/science/citations.py`, `docs/mathematics.md` / `docs/academic_foundations.md`, and unit tests in `tests/engine/`.
- [ ] **Verification gates passed:**
  - `uv run ruff check src tests`
  - `uv run mypy src`
  - `QT_QPA_PLATFORM=offscreen uv run pytest`
