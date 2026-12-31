# User & Developer Tutorial — Meeting Signal Monitor v3.0

This guide walks through setting up audio routing on Windows 11 and macOS, running a calm live session, inspecting signals "under the covers", auditing an offline recording, and embedding `msm_engine` in your own Python scripts.

---

## 1. Installation

Requires Python 3.11 or 3.12 and [`uv`](https://docs.astral.sh/uv/):

```bash
# Base engine + PyQt6 desktop UI (lean live install)
uv sync --extra desktop

# Optional: add Praat F0 & openSMILE eGeMAPSv02 voice DSP
uv sync --extra desktop --extra voice-dsp

# Optional Tier 2: local offline transcription (no Hugging Face token required)
uv sync --extra desktop --extra whisper

# Optional Tier 3: pyannote.audio speaker diarization (requires HF token)
uv sync --extra desktop --extra offline-ai
```

> **Windows Packaging Note:** `pyproject.toml` pins `opencv-contrib-python` only (never `opencv-python`) so MediaPipe's bundled `cv2` namespace stays intact.

---

## 2. Audio Routing Setup

### Option A: Windows 11 Zero-Setup (WASAPI Loopback)
1. Launch the app: `uv run msm-desktop`.
2. In **Live Monitor**, open the **Audio Source** dropdown and choose your active speaker/headphone `[WASAPI Loopback]` entry (marked with `★`).
3. No virtual audio cable is required—WASAPI Loopback captures meeting audio directly from Windows while excluding your own microphone.

### Option B: Windows 11 Isolated Call Audio (VB-Cable)
If you want to isolate *only* Zoom/Teams/Meet audio (excluding system notification sounds):
1. Install [VB-Cable](https://vb-audio.com/Cable/).
2. In Zoom/Teams/Meet, set **Speaker** to `CABLE Input (VB-Audio Virtual Cable)`.
3. In Windows Sound Control Panel → **Recording** → `CABLE Output` → **Properties → Listen**, check **Listen to this device** and select your headphones.
4. In Meeting Signal Monitor, select `CABLE Output` as the Audio Source.

### Option C: macOS (BlackHole 2ch) & Permissions
1. Install [BlackHole 2ch](https://existential.audio/blackhole/).
2. Open **Audio MIDI Setup**, create a **Multi-Output Device** combining your headphones + `BlackHole 2ch`, and set it as your call app's speaker output.
3. In Meeting Signal Monitor, select `BlackHole 2ch`.
4. **macOS Privacy Permissions:** Grant your terminal/Python app **Screen Recording** (for Screen ROI capture via `mss`) and **Accessibility** (for optional OS-global modifier hotkeys via `pynput`) in *System Settings → Privacy & Security*.

### Option D: Linux Notes (X11 vs. Wayland)
- Audio capture uses PortAudio (`sounddevice` / PipeWire-Pulse monitor sources).
- Screen region capture (`mss`) and OS-global hotkeys (`pynput`) work reliably under **X11 / XWayland**; pure Wayland sessions restrict cross-window screen grabs and global key listeners, so webcam input and offline Import Review are recommended on native Wayland.

---

## 3. Running a Live Session (Simple Mode & Compact Pill)

1. **Follow the 3-step inline banner:**
   - **Step 1:** Pick your Audio Source.
   - **Step 2:** Click **Select Screen Region (ROI)** and drag a box around the remote participant's video tile (or select **Simulated Demo Stream** to test immediately).
   - **Step 3:** Click **Start Monitor**, then click **Calibrate Baseline (60s)** (`C`) during neutral small talk.
2. **Switch to Compact Pill (`M` or `Ctrl+Shift+M`):**
   - Docks a slim always-on-top status pill beside your webcam so you can maintain natural eye contact.
3. **Mark Follow-Up Probes (`Q` or `Ctrl+Shift+Q`):**
   - Press right as you finish asking an unscripted question to stamp `question_end_ms`, measure response latency (`rt_latency`), and monitor `2–8 kHz` pre-onset keyclicks.
4. **Look "Under the Covers" Anytime:**
   - Click **Inspect Under the Covers (Math, Z-Scores & Signals) ▸** inside Live Monitor to reveal live per-cue Modified Z-scores, the exact Log-Odds Waterfall, and 4 real-time sparklines—or open the **Bayesian Matrix Lab** tab to experiment with Prior $\pi$, chained Probes $K$, correlation $\bar{r}$, and $LR^*$.
5. **Tune UI Alert Sensitivity, Hands-Free Mic VAD & Local LLM (Auto-Saved):**
   - Open **Settings** to configure **UI Alert Sensitivity** (`Balanced`, `Conservative — Low False Positives`, or `Sensitive — Research`), enable **Hands-Free Dual-Mic Auto-Probe** (RAM-only VAD on your own mic that auto-stamps `[Q]`), or opt in to a **100% Local Ollama LLM** on your GPU for semantic contradiction detection and neutral probe prompts. All preferences persist automatically to gitignored `config/user.toml`.
   - During Live Monitoring, toggle **Show Face & Iris Tracking Overlay** to confirm tracking lock, use **Complex Question (Soften Load)** during hard technical questions, and click **`Quick 15s Recalibrate`** if the automatic **Baseline Drift** banner appears on a long call.
6. **Save Speaker Baseline (Opt-In Only):**
   - Baselines are ephemeral by default. Click **Save Speaker Baseline Profile (Opt-In)** only when you intentionally want to store a speaker's numeric baseline JSON.

---

## 4. Auditing an Offline Recording (Interactive Statement Feed & Clip Playback)

### In the Desktop UI
1. Open the **Import Recording** tab and keep **Transcribe & Segment Statements (Whisper GPU/CPU)** checked (runs `float16` on NVIDIA GPUs when `--extra gpu` is installed).
2. Select a `.mp4`, `.mkv`, `.mov`, `.webm`, `.wav`, or `.m4a` file (read-only; zero raw copies are written).
3. Search, sort (`Chronological` / `Highest Signal`), and filter the **Statement Feed** (`All | Facts | Probe-Flagged | Opinions | Questions`) — factual claims are tiered into **Vibrant Orange** (`Strong Elevated Signal`, $\ge 75\%$), **Amber** (`Follow-Up Probe Suggested`, $\ge 60\%$), **Muted Slate** (`Uncertain / Insufficient Signal`), and **Emerald** (`Baseline Nominal`), with 1-line **Top drivers** chips and `BH-FDR ✓` badges.
4. Click **`Compare Sxx ↔ Syy`** contradiction pills to compare conflicting quotes side-by-side with Clip A/B playback (and optional Local LLM neutral follow-up drafting), drag the shaded green **Neutral Baseline Window** on the timeline to re-score against any neutral intro range, click anywhere on the timeline to scrub, or switch **Sensitivity** live to re-tier instantly.
5. Click **`▶ Play Clip (Audio + Video)`** for smooth buffered A/V clip playback, and click **`Export Dossier (HTML / MD)`** (or **Export Audit JSON**) to save a self-contained report.

### Live Statement Feed (GPU) & RAM Audio Replay
- During live calls on an NVIDIA GPU (with `--extra whisper --extra gpu`), enable **Live Statement Feed via Whisper** in **Settings**. Completed utterances stream with word-level disfluencies and CBCA linguistic scores into the **Live Statements** tab (RAM-only bounded buffer — zero raw A/V written to disk). Click **`▶ Replay`** on any live card for instant RAM audio replay, or click the card body to inspect its Log-Odds Waterfall in the Inspector Drawer.

### From the Headless CLI (Zero UI Dependencies)
```bash
# Print the worked literature preset table
uv run msm-engine presets

# List detected WASAPI Loopback & sounddevice inputs
uv run msm-engine devices

# Audit a recording and export JSON
uv run msm-engine audit path/to/interview.wav --export-json data/exports/audit.json
```

---

## 5. Reusing `msm_engine` in Your Own Python Code

`msm_engine` has zero Qt/UI dependencies (enforced by `tests/test_architecture_boundaries.py`), so you can import it directly into notebooks, batch scripts, or web APIs:

```python
from msm_engine.controller import EngineController
from msm_engine.core.types import FaceSample, VoiceSample

ctrl = EngineController()
sid = ctrl.start_session(source_video="custom_stream", source_audio="custom_audio")
ctrl.subscribe_telemetry(lambda snap: print(snap.recommendation_label, snap.posterior_d))
```

---

## 6. Building a Standalone Installer (Windows / macOS)

To package the lean live desktop application (`msm_ui` + `msm_engine` + MediaPipe + ONNX Runtime, excluding heavy optional GPU/Whisper weights so the bundle stays ~150–250 MB):

```powershell
# Windows: builds portable ZIP + Inno Setup .exe installer (if Inno Setup 6 is installed)
uv sync --extra desktop --extra packaging
.\packaging\build_installer.ps1
```

Tagging a release (`git tag v3.0.0 && git push origin v3.0.0`) triggers [`.github/workflows/release.yml`](../.github/workflows/release.yml) to build and attach Windows and macOS standalone bundles automatically.
