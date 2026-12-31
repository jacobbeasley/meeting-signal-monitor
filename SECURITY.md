# Security & Privacy Policy

Because **Meeting Signal Monitor** processes live audio, screen regions, and offline media recordings, we treat security and privacy vulnerabilities—especially unintended data retention or network egress—with top priority.

## Local-First Privacy Guarantees

- **Zero raw audio/video saved by default:** Live capture buffers stay strictly in bounded RAM and are overwritten continuously unless `--save-debug` is explicitly passed on the CLI.
- **Zero telemetry or cloud phone-home:** Core monitoring, feature extraction, Bayesian scoring, Whisper transcription, and optional Ollama LLM inference run 100% locally. External network requests occur *only* when the user explicitly runs model/dataset download commands (`msm-engine download-models` or `msm-engine benchmark-rlt`).
- **No silent global keylogging:** OS-global hotkeys bind only safe modifier combinations (`Ctrl+Shift+Q`, `Ctrl+Shift+M`), can be disabled in Settings, and never record arbitrary keystrokes.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security or privacy vulnerabilities (such as unintended disk writes, path traversal, dependency CVEs, or unauthorized network calls).

Instead, please report them privately using **GitHub Security Advisories** ("Report a vulnerability" under the repository's **Security** tab), including:
1. A clear description of the issue and affected files/modules.
2. Minimal reproduction steps.
3. Potential impact (e.g., privacy leak, local privilege escalation, crash).

We aim to acknowledge reports within **72 hours** and publish a fix and advisory promptly once validated.
