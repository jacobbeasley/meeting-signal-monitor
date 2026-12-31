# Meeting Signal Monitor (Lie Detector)

**Local-first desktop application & reusable Python signal-analysis engine for real-time cognitive-load, autonomic arousal, and script-reading / AI-assist pattern monitoring (that means it detected likely evidence of lying).**

[![Download](https://img.shields.io/badge/Download-10B981?style=for-the-badge&logo=github&logoColor=white)](https://github.com/jacobbeasley/meeting-signal-monitor/releases)
[![CI](https://github.com/jacobbeasley/meeting-signal-monitor/actions/workflows/ci.yml/badge.svg)](https://github.com/jacobbeasley/meeting-signal-monitor/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-06B6D4.svg?style=flat)](LICENSE)

> **Scientific Guardrail:** This software is **not** a lie detector and does **not** determine veracity. Meta-analytic evidence establishes that no known behavioral or contactless physiological cue reliably separates lies from truths in isolation (DePaulo et al., 2003; Bond & DePaulo, 2006; Hartwig & Bond, 2011; Luke, 2019). Meeting Signal Monitor measures *within-speaker statistical deviations* in cognitive load, turn-boundary latency, self-regulatory freeze, and oral-reading cadence to help interviewers decide when to ask calm, unscripted follow-up questions.

![Meeting Signal Monitor — Live Monitor View](docs/images/live_monitor.png)

---

## Highlights

- **Simple Surface, Deep "Under the Covers" Mode:** Clean, uncluttered live dashboard and always-on-top **Compact Pill** with 1-line **plain-English Top Drivers** chips (`response delay · elevated pitch · lower lexical variety`), live face/iris overlay toggle, and adaptive long-call baseline drift warnings—plus a one-click **Inspect Math & Signals** drawer and **Bayesian Matrix Lab**.
- **Reusable Headless Engine (`msm_engine`):** Strictly decoupled from PyQt6 (`msm_ui`). Import `msm_engine` directly in scripts, notebooks, CLI audits, or future frontends.
- **Extended Multimodal + Linguistic Bayesian Engine (v3.0):** Promotes 15+ empirical cues (MediaPipe 52 blendshapes & 3-D head rotation velocity, openSMILE eGeMAPSv02 `hnr_db`/`shimmer_db`, Whisper word-timestamp disfluencies, and Hauch et al. 2015 CBCA linguistic metrics) into both live & offline statement scoring with `z_clip=3.0` winsorization, ridge-stabilized Ledoit-Wolf shrinkage ($\hat{\mathbf{R}}_{\text{LW}} + \lambda\mathbf{I}$), nested out-of-fold Platt calibration, and BH-FDR ($q = 0.05$).
- **Hands-Free Dual-Mic Auto-Probe & Optional Local LLM (Ollama):** Optional RAM-only VAD on your own microphone automatically stamps `question_end_ms` for hands-free response latency (`rt_latency`), while an opt-in 100% local Ollama LLM tier refines Fact/Opinion classification, detects semantic cross-turn contradictions, and drafts neutral Verifiability-Approach follow-up questions.
- **2-Tier UI Alert Sensitivity Ladder (Raw Probabilities Always Visible):** Keeps exact calibrated $P(D\mid E)$ percentages displayed as-is while separating softer **Amber** (`Follow-Up Probe Suggested`, $\ge 60\%$) cues from high-confidence **Orange** (`Strong Elevated Signal`, $\ge 75\%$) alerts and **Muted Slate** (`Uncertain / Insufficient Signal`) abstentions—synced instantaneously across Live & Offline views and auto-saved to gitignored `config/user.toml`.
- **Interactive Offline Review & 1-Click Dossiers:** Searchable/sortable Statement Feed with clickable **Side-by-Side Contradiction Compare** (`Compare S04 ↔ S17`), smooth buffered A/V clip playback, click-to-scrub timeline, draggable manual neutral-baseline window re-scoring, and 1-click **HTML / Markdown Dossier** export.
- **Parallel Script-Reading / AI-Assist Branch:** Detects horizontal iris return-sweep periodicity ($0.20\text{–}0.60\text{ Hz}$), unnaturally uniform LLM response latencies, syntactic boundary pausing, and pre-onset $2\text{–}8\text{ kHz}$ keyboard clicks.
- **Local-First & Privacy-Preserving:** Zero raw audio or video is written to disk by default. All processing stays on your machine; only numeric telemetry and event logs are stored in a local SQLite WAL database.
- **Built-In "About & Science" Reference:** Inspect the full mathematical formulas and clickable academic citations directly inside the app.

---

## Architecture: Engine vs. UI Separation

```text
┌──────────────────────────────────────────────────────────────────────┐
│                   msm_engine (Headless Python Library)               │
│                  Zero Qt / UI imports — Reusable anywhere            │
│                                                                      │
│  Capture Adapters          Feature Extractors       Scoring & Audit  │
│  ├─ Screen ROI (mss)       ├─ MediaPipe Face/Iris   ├─ RobustBaseline│
│  ├─ Webcam (cv2)           ├─ Silero VAD (ONNX)     ├─ ChainedBayes  │
│  ├─ WASAPI Loopback (Win)  ├─ openSMILE eGeMAPS     ├─ PELT Shifts   │
│  ├─ VB-Cable / BlackHole   ├─ Praat F0 (Parselmouth)└─ BH-FDR Screen │
│  └─ Offline File (PyAV)    └─ Script/Click Metrics                   │
│                                                                      │
│             EngineController + Typed Event Stream + SQLite WAL       │
└───────────────────────────────────┬──────────────────────────────────┘
                                    │  Typed Snapshots & Commands
                                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│                   msm_ui (Desktop Frontend — PyQt6)                  │
│  ├─ Simple Live Monitor + Toggleable "Under-the-Covers" Drawer       │
│  ├─ Always-on-Top Compact Corner Pill                                │
│  ├─ Offline Recording Review & 4-Track Synchronized Scrubber         │
│  ├─ Interactive Bayesian Matrix, ROC Curve & Log-Odds Waterfall      │
│  └─ In-App "About & Science" (Formulas + Clickable Citations)        │
└──────────────────────────────────────────────────────────────────────┘
```

### Using `msm_engine` Standalone (Without the UI)

Because `msm_engine` has zero UI dependencies, you can embed it in your own Python tools or notebooks:

```python
from msm_engine.scoring.bayesian_model import (
    ChainedBayesianCalculator,
    DEFAULT_DECEPTION_CUES,
    TurnObservation,
    make_equicorrelated_matrix,
)

names = [c.name for c in DEFAULT_DECEPTION_CUES]
calc = ChainedBayesianCalculator(
    DEFAULT_DECEPTION_CUES,
    make_equicorrelated_matrix(names, r=0.30),
    default_prior=0.25,
)

result = calc.score_chain([
    TurnObservation(
        turn_id="q1",
        oriented_z={"rt_latency": 1.8, "head_rigidity": 1.1, "pitch_f0_st": 0.6},
    )
])
print(result.recommendation_label, f"P(D|E)={result.posterior_d:.1%}")
```

---

## Screenshots & Interface Tour

| View | Purpose | Preview |
| :--- | :--- | :--- |
| **Live Monitor (Simple + Under-the-Covers Inspector)** | Calm live gauges, ROI preview, Live Statement Feed, live $\hat{\mathbf{R}}_{\text{LW}}$ heatmap, Z-scores & log-odds waterfall | ![Live Monitor](docs/images/live_monitor.png) |
| **Compact Corner Pill** | Always-on-top mini overlay beside your webcam for natural eye contact | ![Compact Pill](docs/images/compact_pill.png) |
| **Offline Statement Feed & Synced Clip Playback** | Filterable Fact/Opinion/Question cards, synced audio+video `[▶ Play Clip]`, per-statement Log-Odds Waterfall & BH-FDR | ![Offline Statement Review](docs/images/import_statements.png) |
| **Bayesian Matrix & ROC Lab** | Interactive prior/correlation/threshold explorer, Naive vs. Shrunk $\hat{\mathbf{R}}_{\text{LW}}$ ROC & waterfall | ![Bayesian Matrix Lab](docs/images/matrix_lab.png) |
| **About & Science** | In-app mathematical derivations, parameter provenance & clickable academic bibliography | ![About and Science](docs/images/about_science.png) |

---

## Quickstart & Setup Tutorial

### Prerequisites
- **OS:** Windows 11 or macOS (desktop-first; live call capture is not permitted by mobile OS sandboxes)
- **Python:** 3.11 or 3.12 managed via [`uv`](https://docs.astral.sh/uv/)
- **Audio Routing (Live Calls):**
  - **Windows 11 (Zero-Setup):** Built-in **WASAPI Loopback** captures meeting audio directly—no extra driver required.
  - **Windows 11 (Isolated Call Audio, Optional):** Install [VB-Cable](https://vb-audio.com/Cable/), route Zoom/Teams/Meet speaker output to `CABLE Input`, enable *"Listen to this device"* to your headphones, and select `CABLE Output` in the app.
  - **macOS:** Install [BlackHole 2ch](https://existential.audio/blackhole/), create a Multi-Output Device (Headphones + BlackHole 2ch) in Audio MIDI Setup, and select `BlackHole 2ch` in the app.

### Installation

```bash
# Clone the repository (rename GitHub repo to meeting-signal-monitor when publishing)
git clone https://github.com/jacobbeasley/meeting-signal-monitor.git
cd meeting-signal-monitor

# Tier 1: Core engine + PyQt6 desktop UI (lean GPL-3.0 live install)
uv sync --extra desktop

# Optional voice DSP extra (Praat GPL-3.0 + openSMILE — see THIRD_PARTY_NOTICES.md for research license)
uv sync --extra desktop --extra voice-dsp

# Tier 2 (optional): Local offline transcription via faster-whisper (no HF token needed)
# Add --extra gpu on NVIDIA GPUs (e.g. RTX 3090) for CUDA float16 acceleration
uv sync --extra desktop --extra voice-dsp --extra whisper --extra gpu

# Tier 3 (optional): Speaker diarization via pyannote.audio (requires HF token)
uv sync --extra desktop --extra voice-dsp --extra offline-ai

# Download open MediaPipe FaceLandmarker & ONNX Silero VAD weights into data/models/
uv run msm-engine download-models
```

> **Standalone Desktop Installer:** Prefer a single installer without installing Python manually? Download a prebuilt lean desktop bundle from **GitHub Releases**, or build one locally via `uv sync --extra desktop --extra packaging` and `.\packaging\build_installer.ps1` (PyInstaller + Inno Setup). Heavy optional GPU/Whisper extras remain opt-in to keep installers compact.

### Running the App & Headless CLI

```bash
# Launch the desktop UI
uv run msm-desktop

# Check detected NVIDIA GPU (CUDA) & WASAPI/VB-Cable audio devices
uv run msm-engine devices

# Print the worked literature preset table
uv run msm-engine presets

# Run offline statement-level audit on a recording
uv run msm-engine audit path/to/recording.mp4 --whisper --export-json data/exports/report.json

# Run the 121-clip Real-Life Trial courtroom benchmark (auto-downloads into gitignored data/rlt/)
uv run msm-engine benchmark-rlt --export-json data/exports/rlt_report.json

# Run fast offline test suite (math invariants, Monte Carlo, UI smoke, architecture boundaries)
uv run pytest

# Opt-in: include the 249 MB external Real-Life Trial dataset integration test
MSM_RUN_RLT=1 uv run pytest -m slow
```

### Step-by-Step Tutorial

#### A. Live Call Monitoring (5-Minute Setup)
1. **Select Sources:** Choose your audio source (**`[WASAPI Loopback]`** on Windows 11 for zero-setup capture, or **VB-Cable / BlackHole** for isolated call audio) and click **Select Screen Region (ROI)** to drag a box over the remote participant's video tile (or select **Simulated Demo Stream** to test immediately).
2. **Calibrate Baseline (60–180 s):** Click **Start Monitor**, then click **Calibrate Baseline (60s)** (`C`) during neutral small talk. The engine fits a speaker-specific `RobustBaseline` (Median, scaled MAD, and Ledoit-Wolf shrunk correlation matrix $\hat{\mathbf{R}}_{\text{LW}}$).
3. **Dock the Compact Pill (`M` or `Ctrl+Shift+M`):** Collapse the dashboard into an always-on-top slim pill beside your webcam so you maintain natural eye contact.
4. **Mark Follow-Up Probes (`Q` or Hands-Free Dual-Mic VAD):** Press `Q` (or enable **Hands-Free Dual-Mic Auto-Probe** in Settings) as you finish asking a question to stamp `question_end_ms`, measure `rt_latency`, and monitor `2–8 kHz` pre-onset keyclicks. Use **Complex Question (Soften Load)** during hard technical questions to avoid false cognitive-load spikes.
5. **Plain-English Drivers, Drift Guard & Live Replay:** Read the 1-line **Top drivers** chip under the gauge, respond to automatic **Baseline Drift** banners with a quick 15s recalibration, and click **`▶ Replay`** on any Live Statement card for instant RAM-only audio replay (zero disk writes).
6. **Inspect "Under the Covers" Anytime:** Click **Inspect Under the Covers ▸** in Live Monitor to view live per-cue oriented Z-scores, the exact Log-Odds Waterfall, your speaker's live $\hat{\mathbf{R}}_{\text{LW}}$ correlation heatmap, and 4 real-time signal sparklines—or open **Bayesian Matrix Lab** to simulate Prior $\pi$, chained probes $K$, correlation $\bar{r}$, and $LR^*$.

#### B. Offline Recording Review — Interactive Statement Feed, Contradictions & Dossiers
1. Open the **Import Recording** tab and keep **Transcribe & Segment Statements (Whisper GPU/CPU)** checked (automatically uses CUDA `float16` on NVIDIA GPUs when `--extra gpu` is installed; optionally enable a local **Ollama LLM** in Settings for semantic contradiction detection & neutral probe drafting).
2. Open any `.mp4`, `.mkv`, `.mov`, `.webm`, `.wav`, or `.m4a` recording (read-only; zero raw copies written).
3. Search, sort (`Chronological` / `Highest Signal`), and filter the **Statement Feed** (`All | Facts | Probe-Flagged | Opinions | Questions`):
   - **Vibrant Orange:** Factual claims with **Strong Elevated Signal** ($\ge 75\%$ default; low false-positive tier) or combined signal, plus `BH-FDR ✓` when statistically significant at $q = 0.05$.
   - **Amber:** Factual claims with **Follow-Up Probe Suggested** ($\ge 60\%$ default; softer cue to ask a clarifying question).
   - **Emerald:** Factual claims within **Baseline Nominal** range.
   - **Muted Slate:** **Uncertain / Insufficient Signal** (low-evidence abstention) plus opinions, questions, and filler.
4. Click **`Compare Sxx ↔ Syy`** pills at the top to open side-by-side **Cross-Turn Consistency** comparisons with Play Clip A/B buttons; drag the green **Neutral Baseline Window** on the timeline to re-score against any neutral intro range; click anywhere on the timeline to scrub; switch **Sensitivity** live to re-tier instantly; and click **`Export Dossier (HTML / MD)`** for a self-contained report.

> For full audio routing instructions (WASAPI, VB-Cable, BlackHole) and standalone Python library examples, see [`docs/tutorial.md`](docs/tutorial.md).

---

## Mathematical & Scientific Foundations

Detailed derivations and the complete annotated bibliography live in:
- [`docs/mathematics.md`](docs/mathematics.md) — Modified Z-scores, Ledoit-Wolf shrinkage, multivariate Gaussian LLR, missing-cue marginalization, Signal Detection Theory ($d'$, Hit/Miss/FA/PPV/FOR), chained $K$-turn updates, BH-FDR, and PELT change-point detection.
- [`docs/academic_foundations.md`](docs/academic_foundations.md) — Full citations, summaries, and links to the peer-reviewed studies that make this system possible (including explicitly excluded pseudoscientific cues like NLP gaze direction and Voice Stress Analysis microtremors).
- [`docs/tutorial.md`](docs/tutorial.md) — Step-by-step walkthrough for Windows 11, macOS, offline review, and headless Python API usage.

### Key References

- **DePaulo, B. M., et al. (2003).** *Cues to deception.* Psychological Bulletin, 129(1), 74–118. [doi:10.1037/0033-2909.129.1.74](https://doi.org/10.1037/0033-2909.129.1.74)
- **Bond, C. F., & DePaulo, B. M. (2006).** *Accuracy of deception judgments.* Personality and Social Psychology Review, 10(3), 214–234. [doi:10.1207/s15327957pspr1003_2](https://doi.org/10.1207/s15327957pspr1003_2)
- **Sporer, S. L., & Schwandt, B. (2007).** *Moderators of nonverbal indicators of deception.* Psychology, Public Policy, and Law, 13(1), 1–34. [doi:10.1037/1076-8971.13.1.1](https://doi.org/10.1037/1076-8971.13.1.1)
- **Leal, S., & Vrij, A. (2008).** *Blinking during and after lying.* Journal of Nonverbal Behavior, 32(4), 187–194. [doi:10.1007/s10919-008-0051-0](https://doi.org/10.1007/s10919-008-0051-0)
- **Hartwig, M., & Bond, C. F. (2011).** *Why do lie-catchers fail? A lens model meta-analysis of human lie judgments.* Psychological Bulletin, 137(4), 643–659. [doi:10.1037/a0023589](https://doi.org/10.1037/a0023589)
- **Hauch, V., Blandón-Gitlin, I., Masip, J., & Sporer, S. L. (2015).** *Are computers effective lie detectors? A meta-analysis of linguistic cues to deception.* Personality and Social Psychology Review, 19(4), 307–342. [doi:10.1177/1088868314556539](https://doi.org/10.1177/1088868314556539)
- **Suchotzki, K., Verschuere, B., Van Bockstaele, B., Ben-Shakhar, G., & Crombez, G. (2017).** *Lying takes time: A meta-analysis on reaction time measures of deception.* Psychological Bulletin, 143(4), 428–453. [doi:10.1037/bul0000087](https://doi.org/10.1037/bul0000087)
- **Luke, T. J. (2019).** *Lessons from Pinocchio: Cues to deception may be highly exaggerated.* Perspectives on Psychological Science, 14(4), 646–671. [doi:10.1177/1745691619838258](https://doi.org/10.1177/1745691619838258)
- **Eyben, F., et al. (2016).** *The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective Computing.* IEEE Transactions on Affective Computing, 7(2), 190–202. [doi:10.1109/TAFFC.2015.2457417](https://doi.org/10.1109/TAFFC.2015.2457417)
- **Ledoit, O., & Wolf, M. (2004).** *A well-conditioned estimator for large-dimensional covariance matrices.* Journal of Multivariate Analysis, 88(2), 365–411. [doi:10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4)
- **Benjamini, Y., & Hochberg, Y. (1995).** *Controlling the false discovery rate: A practical and powerful approach to multiple testing.* JRSS-B, 57(1), 289–300. [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
- **Killick, R., Fearnhead, P., & Eckley, I. A. (2012).** *Optimal detection of changepoints with a linear computational cost (PELT).* JASA, 107(500), 1590–1598. [doi:10.1080/01621459.2012.737745](https://doi.org/10.1080/01621459.2012.737745)
- **Wiseman, R., Watt, C., ten Brinke, L., Porter, S., Couper, S.-L., & Rankin, C. (2012).** *The eyes don't have it: Lie detection and Neuro-Linguistic Programming.* PLoS ONE, 7(7), e40259. [doi:10.1371/journal.pone.0040259](https://doi.org/10.1371/journal.pone.0040259)
- **Eriksson, A., & Lacerda, F. (2007).** *Charlatanry in forensic speech science: A problem to be taken seriously.* International Journal of Speech, Language and the Law, 14(2), 169–193. [doi:10.1558/ijsll.2007.14.2.169](https://doi.org/10.1558/ijsll.2007.14.2.169)

---

## Intended Uses, Legal & Responsible Use

### Intended Uses (In-Scope)
- **Behavioral & Signal-Detection Research:** Transparent, auditable experimentation with multivariate Bayesian cue combination, Ledoit-Wolf correlation shrinkage, and Signal Detection Theory.
- **Educational Exploration:** Demonstrating *why* Naive Bayes overstates certainty on correlated behavioral cues, how base rates govern Positive Predictive Value (PPV), and why single-cue veracity detection fails.
- **Consented Mock Interviews & Self-Coaching:** Reviewing your own speaking cadence, filler rate, oral-reading patterns, and response timing with explicit informed consent of all participants.

### Out-of-Scope & Prohibited Uses
- **Never** use this software for covert surveillance, non-consensual recording/analysis, automated hiring/screening rejection, employee monitoring, law enforcement interrogation, or legal/disciplinary adjudication.
- **Regulatory Compliance:** Recording or analyzing biometric, facial, or voice telemetry may trigger two-party consent wiretapping statutes, biometric privacy laws (**BIPA**, **GDPR**), and the **EU AI Act** (which strictly restricts or prohibits workplace and educational emotion/inference systems).
- This software enforces **local-only processing** and **zero raw A/V storage by default**, and displays a persistent **Capture Active** indicator, but obtaining explicit informed consent and complying with all applicable laws remains the sole responsibility of the operator.

---

## License, Third-Party Notices & Community

- **License:** Released under the **GNU General Public License v3.0 (GPL-3.0)** — see [`LICENSE`](LICENSE).
- **Third-Party Notices:** See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) (including the research/non-commercial license notice for the optional `opensmile` extra).
- **Contributing & Guardrails:** See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`AGENTS.md`](AGENTS.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`SECURITY.md`](SECURITY.md), and [`CHANGELOG.md`](CHANGELOG.md).
