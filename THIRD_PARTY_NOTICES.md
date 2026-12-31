# Third-Party Licenses & Attribution Notices

Meeting Signal Monitor is released under the **GNU General Public License v3.0 (GPL-3.0)** (see [`LICENSE`](LICENSE)). It builds upon the following open-source libraries, pre-trained models, and academic datasets:

## Core Runtime Dependencies

| Component | License | Notes |
| :--- | :--- | :--- |
| **PyQt6** (`[desktop]`) | GPL-3.0 / Commercial | Desktop GUI toolkit (`msm_ui` only; `msm_engine` has zero Qt imports). |
| **pyqtgraph** (`[desktop]`) | MIT | Real-time scientific plotting and heatmaps. |
| **pynput** (`[desktop]`) | LGPL-3.0 | Optional OS-global modifier hotkey listener. |
| **MediaPipe & FaceLandmarker** (`face_landmarker.task`) | Apache-2.0 | 478-point face/iris landmarks and 52 ARKit blendshapes (downloaded on demand via `msm-engine download-models`). |
| **Silero VAD** (`silero_vad.onnx`) | MIT | Lightweight ONNX voice-activity detection (downloaded on demand via `msm-engine download-models`). |
| **NumPy, SciPy, scikit-learn** | BSD-3-Clause | Linear algebra, signal processing, Ledoit-Wolf shrinkage. |
| **ruptures** | BSD-2-Clause | PELT structural change-point detection. |
| **PyAV (`av`) / FFmpeg** | BSD / LGPL-2.1+ | Read-only offline audio/video demuxing. |
| **OpenCV (`opencv-contrib-python`)** | Apache-2.0 | Image utilities (bundled with MediaPipe; never install `opencv-python` alongside). |
| **ONNX Runtime** | MIT | CPU inference for Silero VAD. |
| **mss, sounddevice, soundfile** | MIT / BSD | Screen ROI capture, audio streaming, WAV/FLAC I/O. |
| **PyAudioWPatch** (Windows) | MIT | Zero-setup Windows WASAPI Loopback audio capture. |

## Optional Extras (Not Required for Base Install)

| Component | Extra | License & Commercial-Use Notice |
| :--- | :--- | :--- |
| **praat-parselmouth** (Praat) | `[voice-dsp]` | **GPL-3.0** — Autocorrelation $F_0$ pitch extraction (pure-NumPy fallback included when omitted). |
| **openSMILE (`opensmile`)** | `[voice-dsp]` | **audEERING Research / Non-Commercial License** — eGeMAPSv02 acoustic feature set. **Commercial use of openSMILE requires a separate license from audEERING GmbH.** Pure-FFT spectral fallback is included when omitted. |
| **faster-whisper / CTranslate2** | `[whisper]` | **MIT** — Local Whisper speech-to-text transcription. |
| **pyannote.audio** | `[offline-ai]` | **MIT** (library); pre-trained Hugging Face speaker-diarization checkpoints have model-specific gated access terms on Hugging Face. |
| **Ollama** (external local server) | Opt-in localhost | **MIT** — Optional local LLM endpoint (`http://127.0.0.1:11434`); model weights carry their own respective licenses (e.g., Qwen / Llama). |

## Academic Benchmark Datasets (Opt-In, Never Committed)

- **Real-Life Trial Deception Detection Dataset** (Pérez-Rosas, V., Abouelenien, M., Mihalcea, R., & Burzo, M., 2015, *ICMI 2015*): Hosted externally by the University of Michigan for academic/research benchmarking. Downloaded only when explicitly requested via `uv run msm-engine benchmark-rlt` or `MSM_RUN_RLT=1 uv run pytest`; stored in gitignored `data/rlt/`.
