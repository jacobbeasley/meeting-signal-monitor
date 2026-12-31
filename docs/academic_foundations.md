# Academic Foundations & Annotated Bibliography

Meeting Signal Monitor v2.0 is grounded in peer-reviewed meta-analyses from forensic psychology, affective computing, oculomotor reading science, and multivariate statistics. The exact same structured citation registry powers the in-app **About & Science** tab ([`src/msm_engine/science/citations.py`](../src/msm_engine/science/citations.py)).

---

## 1. Empirical vs. Illustrative Parameters

Transparency about parameter provenance is a core engineering rule (see [`AGENTS.md`](../AGENTS.md)):

### Active Cognitive/Deception-Load Cues (`DEFAULT_DECEPTION_CUES` — Empirical Meta-Analytic Priors)

| Cue | Raw $d$ | $\rho$ (SNR) | $\kappa$ (Moderator) | Net $\delta_j$ | Direction | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `rt_latency` | $+1.049$ | $0.715$ | $0.700$ | $0.525$ | $+1$ | Suchotzki et al. (2017); Brennan & Hutchison (2025) |
| `blink_rebound` | $+0.640$ | $0.900$ | $0.500$ | $0.288$ | $+1$ | Leal & Vrij (2008) — discounted for $n=26$ |
| `head_rigidity` | $-0.360$ | $0.800$ | $0.695$ | $0.200$ | $-1$ | Sporer & Schwandt (2007) |
| `pitch_f0_st` | $+0.210$ | $0.800$ | $1.000$ | $0.168$ | $+1$ | DePaulo et al. (2003); Boersma (1993) |
| `vocal_tension` | $+0.260$ | $0.750$ | $1.000$ | $0.195$ | $+1$ | DePaulo et al. (2003); Eyben et al. (2016) |
| `msg_duration_s` | $-0.350$ | $0.800$ | $1.000$ | $0.280$ | $-1$ | DePaulo et al. (2003) |

### Script-Reading / AI-Assist Cues (`DEFAULT_SCRIPT_CUES` — Illustrative Engineering Targets)

> **Important:** Unlike `DEFAULT_DECEPTION_CUES`, the effect sizes below are **illustrative engineering targets** (summing to $d'_{\text{script}} \approx 1.99$ at $r = 0.20$) informed by oral-reading oculomotor and prosodic literature (e.g., Rayner, 1998). They require empirical calibration on labeled domain data before operational reliance.

| Cue | Target $d$ | $\rho$ | $\kappa$ | Net $\delta_j$ | Direction | Signal Rationale |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `return_sweep_periodicity` | $+2.20$ | $0.70$ | $1.00$ | $1.540$ | $+1$ | Sawtooth horizontal iris drift + rapid reset ($0.20\text{–}0.60\text{ Hz}$) |
| `rt_uniformity_low_cv` | $+1.60$ | $0.80$ | $1.00$ | $1.280$ | $-1$ | Low $\text{CV}(\text{RT})$ across mixed-complexity turns (uniform LLM streaming delay) |
| `boundary_pause_ratio` | $+1.50$ | $0.75$ | $1.00$ | $1.125$ | $+1$ | Pauses concentrated at syntactic clause boundaries vs. mid-clause planning |
| `read_prosody_slope` | $+1.20$ | $0.75$ | $1.00$ | $0.900$ | $+1$ | Read-speech pitch stability & phrase-final declination |
| `pre_onset_keyclicks` | $+1.10$ | $0.65$ | $1.00$ | $0.715$ | $+1$ | $2\text{–}8\text{ kHz}$ spectral-flux bursts during silent pre-onset window |

### Permanently Excluded Cues (`EXCLUDED_CUES` — Zero Weight)

| Cue | Weight | Why Excluded | Citation |
| :--- | :---: | :--- | :--- |
| `pupillometry` | $0.0$ | Uncalibrated webcams cannot separate cognitive dilation from screen-luminance pupillary light reflex. | DePaulo et al. (2003) |
| `nlp_gaze_direction` | $0.0$ | Controlled experiments refuted Neuro-Linguistic Programming gaze-direction claims. | Wiseman et al. (2012) |
| `vsa_microtremor` | $0.0$ | Commercial Voice Stress Analysis microtremor detectors lack empirical validity. | Eriksson & Lacerda (2007) |

---

## 2. Annotated Bibliography

### Deception & Cognitive-Load Meta-Analyses
1. **DePaulo, B. M., Lindsay, J. J., Malone, B. E., Muhlenbruck, L., Charlton, K., & Cooper, H. (2003).** *Cues to deception.* Psychological Bulletin, 129(1), 74–118. [https://doi.org/10.1037/0033-2909.129.1.74](https://doi.org/10.1037/0033-2909.129.1.74)
2. **Bond, C. F., Jr., & DePaulo, B. M. (2006).** *Accuracy of deception judgments.* Personality and Social Psychology Review, 10(3), 214–234. [https://doi.org/10.1207/s15327957pspr1003_2](https://doi.org/10.1207/s15327957pspr1003_2)
3. **Sporer, S. L., & Schwandt, B. (2007).** *Moderators of nonverbal indicators of deception: A meta-analytic synthesis.* Psychology, Public Policy, and Law, 13(1), 1–34. [https://doi.org/10.1037/1076-8971.13.1.1](https://doi.org/10.1037/1076-8971.13.1.1)
4. **Hartwig, M., & Bond, C. F., Jr. (2011).** *Why do lie-catchers fail? A lens model meta-analysis of human lie judgments.* Psychological Bulletin, 137(4), 643–659. [https://doi.org/10.1037/a0023589](https://doi.org/10.1037/a0023589)
5. **Luke, T. J. (2019).** *Lessons from Pinocchio: Cues to deception may be highly exaggerated.* Perspectives on Psychological Science, 14(4), 646–671. [https://doi.org/10.1177/1745691619838258](https://doi.org/10.1177/1745691619838258)
6. **Hauch, V., Blandón-Gitlin, I., Masip, J., & Sporer, S. L. (2015).** *Are computers effective lie detectors? A meta-analysis of linguistic cues to deception.* Personality and Social Psychology Review, 19(4), 307–342. [https://doi.org/10.1177/1088868314556539](https://doi.org/10.1177/1088868314556539) — Grounds the v2.2 verbal/linguistic CBCA & Reality-Monitoring cues (`first_person_ratio`, `detail_specificity`, MATTR `lexical_diversity`, and `cognitive_complexity`).

### Voice, Prosody & Reaction-Time Research
6. **Suchotzki, K., Verschuere, B., Van Bockstaele, B., Ben-Shakhar, G., & Crombez, G. (2017).** *Lying takes time: A meta-analysis on reaction time measures of deception.* Psychological Bulletin, 143(4), 428–453. [https://doi.org/10.1037/bul0000087](https://doi.org/10.1037/bul0000087)
7. **Brennan & Hutchison (2025).** *Contemporary response-latency moderators in interactive questioning.* (Cited in v2.0 specification for conversational latency attenuation.)
8. **Eyben, F., et al. (2016).** *The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective Computing.* IEEE Transactions on Affective Computing, 7(2), 190–202. [https://doi.org/10.1109/TAFFC.2015.2457417](https://doi.org/10.1109/TAFFC.2015.2457417)
9. **Boersma, P. (1993).** *Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound.* Proceedings of the Institute of Phonetic Sciences, University of Amsterdam, 17, 97–110. [https://www.fon.hum.uva.nl/paul/papers/Proceedings_1993.pdf](https://www.fon.hum.uva.nl/paul/papers/Proceedings_1993.pdf)

### Oculomotor & Oral-Reading Research
10. **Leal, S., & Vrij, A. (2008).** *Blinking during and after lying.* Journal of Nonverbal Behavior, 32(4), 187–194. [https://doi.org/10.1007/s10919-008-0051-0](https://doi.org/10.1007/s10919-008-0051-0)
11. **Rayner, K. (1998).** *Eye movements in reading and information processing: 20 years of research.* Psychological Bulletin, 124(3), 372–422. [https://doi.org/10.1037/0033-2909.124.3.372](https://doi.org/10.1037/0033-2909.124.3.372)

### Multivariate Statistics, Shrinkage & Multiple-Testing Control
12. **Ledoit, O., & Wolf, M. (2004).** *A well-conditioned estimator for large-dimensional covariance matrices.* Journal of Multivariate Analysis, 88(2), 365–411. [https://doi.org/10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4)
13. **Benjamini, Y., & Hochberg, Y. (1995).** *Controlling the false discovery rate: A practical and powerful approach to multiple testing.* JRSS-B, 57(1), 289–300. [https://doi.org/10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
14. **Killick, R., Fearnhead, P., & Eckley, I. A. (2012).** *Optimal detection of changepoints with a linear computational cost (PELT).* JASA, 107(500), 1590–1598. [https://doi.org/10.1080/01621459.2012.737745](https://doi.org/10.1080/01621459.2012.737745)

### Refuted & Explicitly Excluded Cues
15. **Wiseman, R., Watt, C., ten Brinke, L., Porter, S., Couper, S.-L., & Rankin, C. (2012).** *The eyes don't have it: Lie detection and Neuro-Linguistic Programming.* PLoS ONE, 7(7), e40259. [https://doi.org/10.1371/journal.pone.0040259](https://doi.org/10.1371/journal.pone.0040259)
16. **Eriksson, A., & Lacerda, F. (2007).** *Charlatanry in forensic speech science: A problem to be taken seriously.* International Journal of Speech, Language and the Law, 14(2), 169–193. [https://doi.org/10.1558/ijsll.2007.14.2.169](https://doi.org/10.1558/ijsll.2007.14.2.169)
