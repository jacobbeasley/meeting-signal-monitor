# Mathematical Foundations — Meeting Signal Monitor v3.0

This document provides the complete mathematical derivations implemented in [`src/msm_engine/scoring/bayesian_model.py`](../src/msm_engine/scoring/bayesian_model.py), [`hysteresis.py`](../src/msm_engine/scoring/hysteresis.py), and [`changepoint.py`](../src/msm_engine/scoring/changepoint.py).

> **Scientific Framing:** Throughout these equations, $D = 1$ denotes an elevated **cognitive/deception-load state** relative to the speaker's own neutral baseline ($D = 0$), and $R = 1$ denotes an **oral-reading / script-assist pattern** ($R = 0$ spontaneous speech). These are probabilistic signal-detection models, **not** veracity determinations.

---

## 1. Within-Speaker Robust Standardization (Modified Z-Score)

Because vocal pitch, blink rate, head movement, and response timing vary dramatically across individuals, every cue $x_j$ is standardized strictly **within-speaker** against a neutral calibration window (60–180 s of neutral small talk).

To prevent coughs, laughs, or brief tracking glitches during calibration from inflating variance, we use the **Median** and **Median Absolute Deviation (MAD)**:

$$\tilde{x}_j = \operatorname{median}(x_{j,1}, \dots, x_{j,n}), \qquad \text{MAD}_j = \operatorname{median}\!\left(|x_{j,i} - \tilde{x}_j|\right)$$

Under a standard Gaussian distribution $\mathcal{N}(0, 1)$, $\operatorname{median}(|Z|) = \Phi^{-1}(0.75) \approx 0.67448975$, so the asymptotically consistent scale estimator is:

$$\hat{\sigma}_j = \max\!\left(1.4826 \cdot \text{MAD}_j,\ \epsilon_j\right), \qquad 1.4826 \approx \frac{1}{\Phi^{-1}(0.75)}$$

where $\epsilon_j > 0$ (`mad_floor`) prevents division by zero on flat baseline windows (e.g., zero keyclicks during calibration).

Each cue is then oriented along the positive load axis via $d_{\text{sign},j} \in \{-1, +1\}$ (for example, $d_{\text{sign}} = -1$ for `head_rigidity` and `msg_duration_s` because *less* head movement and *shorter* answers indicate higher load).

> **Blink Phase Polarity (Leal & Vrij, 2008):** Cognitive load induces **blink suppression** ($d < 0$, lower BPM) *during* active formulation/speaking, followed by **blink rebound** ($d > 0$, elevated BPM) immediately *after* utterance offset. Continuous monologue benchmarks (such as Real-Life Trial courtroom clips) measure mid-utterance suppression ($-\text{BPM}$), whereas interactive turn probes measure post-offset rebound.

$$z_j = d_{\text{sign},j} \cdot \frac{x_j - \tilde{x}_j}{\hat{\sigma}_j}$$

Under the neutral baseline ($D = 0$), $\mathbb{E}[z_j \mid D = 0] \approx 0$ and $\operatorname{Var}(z_j \mid D = 0) \approx 1$.

### Robust Z-Score Winsorization (`z_clip`)
Because real-world audio/video streams exhibit heavy tails (e.g., sudden background noise spikes or brief landmark jitter), `RobustBaseline.orient_and_standardize(..., z_clip=3.0)` optionally winsorizes oriented Z-scores to $[-c, +c]$ (default $c = 3.0$) so a single noisy cue cannot dominate the multivariate log-likelihood ratio.

---

## 2. Effect-Size Attenuation ($\rho_j \cdot \kappa_j$)

Published laboratory Cohen's $d_j$ values overstate real-world video-call discriminability for two reasons:
1. **Channel noise & compression ($\rho_j \in [0, 1]$):** VoIP jitter (50–300 ms), lossy audio codecs, and 30 FPS webcam compression attenuate raw SNR.
2. **Publication bias, small samples, and moderators ($\kappa_j \in [0, 1]$):** Luke (2019) demonstrated that deception meta-analyses suffer from publication bias and small-sample inflation (e.g., Leal & Vrij, 2008 had $n = 26$, so we apply $\kappa = 0.50$).

The effective non-negative standardized shift along the oriented load axis is:

$$\delta_j = \begin{cases} \rho_j \cdot \kappa_j \cdot |d_j|, & \text{if cue } j \text{ is enabled} \\ 0, & \text{if cue } j \text{ is disabled or excluded} \end{cases}$$

Explicitly excluded cues (`pupillometry`, `nlp_gaze_direction`, `vsa_microtremor`) have `enabled=False` and $\rho_j = 0 \implies \delta_j = 0$.

---

## 3. Multivariate Correlation Correction (Ledoit-Wolf Shrinkage)

### Why Naive Bayes Overstates Confidence
Acoustic and behavioral cues are **not** conditionally independent: cognitive load simultaneously elevates vocal tension, shifts $F_0$, suppresses head motion, and increases response latency. Treating $p$ correlated cues as independent (Naive Bayes) double-counts shared variance and artificially inflates log-likelihood ratios and $d'$.

### Ledoit-Wolf Shrinkage Estimator
Given $N$ complete oriented baseline rows $\mathbf{X} \in \mathbb{R}^{N \times p}$, the sample covariance $\mathbf{S}$ is noisy or ill-conditioned when $N$ is small. Following Ledoit & Wolf (2004), we compute the analytically optimal linear shrinkage covariance:

$$\hat{\mathbf{\Sigma}}_{\text{LW}} = (1 - \alpha)\,\mathbf{S} + \alpha\,\mu\,\mathbf{I}_p, \qquad \mu = \frac{\operatorname{tr}(\mathbf{S})}{p}$$

We normalize $\hat{\mathbf{\Sigma}}_{\text{LW}}$ to a symmetric positive-definite correlation matrix $\hat{\mathbf{R}}_{\text{LW}}$ (with minimal eigenvalue lifting $\lambda_{\min} \ge 10^{-6}$ if needed). If fewer than `min_calibration_samples_lw` (default 12) complete rows are available, the baseline cleanly falls back to $\hat{\mathbf{R}}_{\text{LW}} = \mathbf{I}_p$ and records `used_identity_fallback = True`.

---

## 4. Multivariate Gaussian LLR & Exact Missing-Cue Marginalization

For turn $k$, let $\mathcal{A}_k \subseteq \{1, \dots, p\}$ be the subset of enabled cues that have finite observations and pass all quality gates (face confidence, head yaw/pitch bounds, VAD voiced-frame minimum).

**Crucial rule:** Missing or gated cues are **never** imputed with $0.0$. Instead, we marginalize the multivariate Gaussian exactly onto the observed subvector $\mathbf{z}_{\mathcal{A}_k}$:

$$\mathbf{z}_{\mathcal{A}_k} \mid (D = 0) \sim \mathcal{N}\!\left(\mathbf{0},\ \mathbf{R}_{\mathcal{A}_k\mathcal{A}_k}\right), \qquad \mathbf{z}_{\mathcal{A}_k} \mid (D = 1) \sim \mathcal{N}\!\left(\boldsymbol{\delta}_{\mathcal{A}_k},\ \mathbf{R}_{\mathcal{A}_k\mathcal{A}_k}\right)$$

The exact log-likelihood ratio $L_k = \ln \frac{p(\mathbf{z}_{\mathcal{A}_k} \mid D = 1)}{p(\mathbf{z}_{\mathcal{A}_k} \mid D = 0)}$ simplifies to:

$$L_k = \mathbf{w}_k^{\top} \mathbf{z}_{\mathcal{A}_k} - \frac{1}{2}\,\mathbf{w}_k^{\top}\boldsymbol{\delta}_{\mathcal{A}_k}, \qquad \text{where } \mathbf{R}_{\mathcal{A}_k\mathcal{A}_k}\,\mathbf{w}_k = \boldsymbol{\delta}_{\mathcal{A}_k}$$

Numerically, we solve the linear system via `np.linalg.solve(r_aa, delta)` rather than forming $\mathbf{R}_{\mathcal{A}_k\mathcal{A}_k}^{-1}$ explicitly.

### Exact Additive Decomposition (For the UI Log-Odds Waterfall)
Notice that $L_k$ decomposes **exactly** into per-cue additive terms:

$$L_k = \sum_{j \in \mathcal{A}_k} \underbrace{\left(w_{k,j}\, z_{k,j} - \frac{1}{2}\,w_{k,j}\,\delta_{k,j}\right)}_{\text{cue } j \text{ contribution}}$$

Comparing against the Naive Bayes LLR $L_k^{\text{naive}} = \sum_{j \in \mathcal{A}_k} \left(\delta_{k,j} z_{k,j} - \frac{1}{2}\delta_{k,j}^2\right)$ yields the exact **correlation discount**:

$$\Delta_{\text{corr},k} = L_k - L_k^{\text{naive}}$$

When $\mathbf{R}_{\mathcal{A}_k\mathcal{A}_k} = \mathbf{I}$, $\mathbf{w}_k = \boldsymbol{\delta}_{\mathcal{A}_k}$ and $\Delta_{\text{corr},k} = 0$.

---

## 5. Chained Multi-Turn Posterior & Integrity-Risk Union

Across $K$ sequential follow-up probe turns on a claim cluster, assuming conditional independence of turn residuals given $D$:

$$\operatorname{logit}\!\left(P(D=1 \mid \mathbf{Z}_{1:K}, \mathbf{s})\right) = \operatorname{logit}(\pi_D) + \sum_{k=1}^{K} L_k + \lambda_R \left(P(R=1 \mid \mathbf{s}) - 0.5\right)$$

$$P(D=1 \mid \mathbf{Z}_{1:K}, \mathbf{s}) = \sigma\!\left(\operatorname{logit}(\pi_D) + \sum_{k=1}^{K} L_k + \lambda_R (P(R) - 0.5)\right)$$

where $\operatorname{logit}(p) = \ln\frac{p}{1-p}$ (guarded strictly to $p \in (0,1)$) and $\sigma(x) = (1 + e^{-x})^{-1}$. By default, $\lambda_R = 0.0$ so the cognitive-load branch $P(D \mid \mathbf{Z})$ and the script-reading branch $P(R \mid \mathbf{s})$ remain decoupled and are combined via the **Integrity-Risk Union**:

$$P(D \cup R) = P(R) + (1 - P(R))\,P(D)$$

### 3-State Abstention Band & 2-Tier UI Alert Ladder
Raw calibrated posteriors $P(D=1 \mid \mathbf{Z})$ are always displayed unchanged. To reduce false alarms in operational use, UI alert labels are separated into calibrated tiers:
1. **`"Uncertain / Insufficient Signal"`** (Muted Slate): When `uncertainty_llr_margin` $m > 0$ (default $m = 0.40$ logits) is active and neither alert threshold triggers, observations with $|L_{\text{total}}| < m$ (or zero active cues passing quality gates) abstain rather than forcing a binary call.
2. **Tier 1 — `"Follow-Up Probe Suggested"`** (Amber): Moderate elevated signal ($P(D\mid E) \ge \tau_{\text{mod}}$, default `0.60` Balanced / `0.65` Conservative), prompting a calm clarifying question.
3. **Tier 2 — `"Strong Elevated Signal"`** (Vibrant Orange): High-confidence signal ($P(D\mid E) \ge \tau_{\text{strong}}$, default `0.75` Balanced / `0.80` Conservative). On the 121-clip Real-Life Trial benchmark, requiring $P(D\mid E) \ge 0.75$–$0.80$ drops the single-clip false-positive rate from ~26.7% down to **~6.7–10.0%** while raising Positive Predictive Value (PPV) above **70%**.

> **Modeling Caveat (Turn-to-Turn Autocorrelation):** Summing $L_k$ across $K$ turns assumes turn residuals are conditionally independent given $D$, so $d'_{\text{multi}}$ scales as $\sqrt{K}$. In live conversations, autonomic arousal can carry over across adjacent turns ($\rho_{\text{turn}} > 0$), which reduces the effective number of independent turns $K_{\text{eff}} < K$. Always treat chained posteriors as calibrated follow-up prompts rather than hard proof.

---

## 6. Signal Detection Theory (SDT), $d'$, and the 2×2 Decision Matrix

Under the multivariate Gaussian model:

$$L_{\text{total}} \mid (D = 0) \sim \mathcal{N}\!\left(-\tfrac{1}{2}(d'_{\text{multi}})^2,\ (d'_{\text{multi}})^2\right), \qquad L_{\text{total}} \mid (D = 1) \sim \mathcal{N}\!\left(+\tfrac{1}{2}(d'_{\text{multi}})^2,\ (d'_{\text{multi}})^2\right)$$

where the chained multivariate discriminability is:

$$d'_{\text{multi}} = \sqrt{\sum_{k=1}^{K} \boldsymbol{\delta}_{\mathcal{A}_k}^{\top} \mathbf{R}_{\mathcal{A}_k\mathcal{A}_k}^{-1} \boldsymbol{\delta}_{\mathcal{A}_k}}$$

### Sherman-Morrison Closed Form for Equicorrelated $\mathbf{R}$
When $\mathbf{R} = (1 - r)\mathbf{I}_p + r\,\mathbf{1}\mathbf{1}^{\top}$ with $r \in (-\frac{1}{p-1}, 1)$, the Sherman-Morrison formula gives:

$$\mathbf{R}^{-1} = \frac{1}{1 - r}\left(\mathbf{I}_p - \frac{r}{1 + (p - 1)r}\,\mathbf{1}\mathbf{1}^{\top}\right)$$

$$\implies (d'_{\text{multi}})^2 = \frac{1}{1 - r}\left(\sum_{j=1}^{p} \delta_j^2 - \frac{r}{1 + (p - 1)r}\left(\sum_{j=1}^{p} \delta_j\right)^2\right)$$

For our 6 default cues at $r = 0.30$:
- Naive $d'_{\text{naive}} = \sqrt{\sum \delta_j^2} \approx 0.737$
- Correlation-corrected $d'_{\text{multi}} \approx 0.553$ (single turn) and $\sqrt{3} \times 0.553 \approx 0.958$ ($K = 3$ turns).

### Exact Error Matrix
Given prior $\pi$ and either a posterior threshold $\tau$ or target likelihood ratio $LR^*$ (so $\lambda_\tau = \operatorname{logit}(\tau) - \operatorname{logit}(\pi) = \ln LR^*$):

$$\text{Sensitivity (Hit)} = \Phi\!\left(\frac{d'_{\text{multi}}}{2} - \frac{\lambda_\tau}{d'_{\text{multi}}}\right), \qquad \text{Miss Rate } (\beta) = 1 - \text{Sensitivity}$$

$$\text{False Alarm Rate } (\alpha) = \Phi\!\left(-\frac{d'_{\text{multi}}}{2} - \frac{\lambda_\tau}{d'_{\text{multi}}}\right), \qquad \text{Specificity} = 1 - \text{False Alarm Rate}$$

Using Bayes' theorem with prior $\pi$:

$$\text{PPV} = \frac{\pi \cdot \text{Sens}}{\pi \cdot \text{Sens} + (1-\pi)\cdot \text{FA}}, \qquad \text{FOR} = \frac{\pi \cdot \text{Miss}}{\pi \cdot \text{Miss} + (1-\pi)\cdot \text{Spec}}$$

---

## 7. Offline Multiple-Testing Control (BH-FDR) & Regime Shifts (PELT)

### Benjamini-Hochberg False Discovery Rate (BH-FDR)
Evaluating $m$ turns in a 45-minute recorded interview creates a multiple-comparisons problem. Under $H_0$ ($D = 0$), each turn's standardized null statistic is:

$$Z_{\text{null},k} = \frac{L_k + \frac{1}{2}(d'_k)^2}{d'_k} \sim \mathcal{N}(0, 1), \qquad p_k = 1 - \Phi(Z_{\text{null},k})$$

Sorting $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$, Benjamini & Hochberg (1995) reject all turns $1, \dots, k^*$ where:

$$k^* = \max \left\{ i \in \{1,\dots,m\} \;\middle|\; p_{(i)} \le \frac{i}{m}\,q \right\}, \qquad q = 0.05$$

### PELT Structural Change-Point Detection
To detect sustained shifts in speaker state (e.g., when a candidate transitions from small talk to reading a prepared script or answering difficult technical questions), offline review runs **Pruned Exact Linear Time (PELT)** (Killick et al., 2012) via `ruptures.Pelt(model="rbf")` on the standardized feature trajectory, minimizing penalized RBF kernel cost in $\mathcal{O}(T)$ expected time.

---

## 8. Ridge-Regularized Precision, Nested Platt Calibration & Empirical Benchmarks

When combining many partially correlated multimodal cues ($p = 15\text{–}19$) from finite calibration windows, inverting an unregularized correlation matrix $\hat{\mathbf{R}}_{\text{LW}}$ can amplify small-sample noise. `ChainedBayesianCalculator(..., ridge_lambda=λ)` solves the ridge-stabilized linear system:

$$\left(\hat{\mathbf{R}}_{\mathcal{A}_k\mathcal{A}_k} + \lambda \mathbf{I}\right)\mathbf{w}_k = \boldsymbol{\delta}_{\mathcal{A}_k}$$

and calibrates log-odds $\ell_i$ via **nested out-of-fold 2-parameter Platt scaling** (`fit_platt_calibration(logits, y_true)`), minimizing L2-regularized binary cross-entropy over $(a, b)$ strictly on inner validation folds:

$$\hat{p}_i = \sigma\!\left(a\,\ell_i + b\right)$$

### Real-Life Trial 121-Clip 5-Fold Out-of-Sample Benchmark Progression

Evaluated on the public **Real-Life Trial** courtroom dataset (Pérez-Rosas et al., 2015; 121 clips: 61 deceptive, 60 truthful) using strict 5-fold stratified cross-validation:

| Version | Active Cue Set & Calibration | Forced Binary Acc | Sensitivity | Specificity | Brier Score | ROC AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v2.0** | 6 core A/V cues | 57.9% | 59.0% | 56.7% | 0.229 | 0.660 |
| **v2.1** | 14 cues (+ 52 Blendshapes, openSMILE eGeMAPSv02, Whisper disfluencies) | 61.2% | 60.7% | 61.7% | 0.243 | 0.652 |
| **v2.2** | 19 cues (+ CBCA linguistic cues, speaker pitch isolation, $F_0$ slope, `z_clip=3.0`, 1-D temp) | 64.5% | **70.5%** | 58.3% | 0.249 | 0.643 |
| **v3.0** | 19 cues + hybrid pooled-scale correlation, ridge $\lambda=1.0$ & nested OOF Platt calibration | **66.1%** | 68.9% | **63.3%** | **0.238** | 0.639 |

In addition, **3-D angular head-rotation velocity** (geodesic angle $\arccos((\operatorname{tr}(\mathbf{R}_{t-1}^\top \mathbf{R}_t)-1)/2)/\Delta t$ from MediaPipe's facial transformation matrix) removes camera-distance artifacts, while `BaselineDriftMonitor` tracks slow EMA drift across long calls so operators are alerted when lighting or vocal fatigue shifts the resting baseline.
