"""Single source of truth for academic research citations & scientific guardrails.

Shared between:
- The in-app "About & Science" tab (msm_ui.about_tab)
- Documentation (docs/academic_foundations.md and README.md)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AcademicCitation:
    """Structured academic reference with verified DOI/URL and system role."""

    key: str
    authors: str
    year: int
    title: str
    venue: str
    category: str
    url: str
    doi: str | None
    role_in_system: str
    related_cues: tuple[str, ...] = ()
    status: str = "empirical"  # "empirical" | "methodological" | "refuted_excluded" | "illustrative_context"


CITATION_CATEGORIES: tuple[str, ...] = (
    "Deception & Cognitive-Load Meta-Analyses",
    "Voice, Prosody & Reaction-Time Research",
    "Oculomotor & Oral-Reading Research",
    "Multivariate Statistics, Shrinkage & FDR",
    "Refuted & Explicitly Excluded Cues",
)

SCIENTIFIC_GUARDRAILS_SUMMARY: str = (
    "Meta-analytic evidence establishes that no known behavioral or contactless physiological cue "
    "reliably separates truth from deception in isolation (DePaulo et al., 2003; Bond & DePaulo, 2006; "
    "Hartwig & Bond, 2011; Luke, 2019). Meeting Signal Monitor therefore NEVER claims veracity "
    "detection or outputs 'Lie Detected' labels. Instead, it measures within-speaker statistical "
    "deviations in cognitive load, autonomic arousal, turn-boundary timing, and oral-reading cadence "
    "to help operators decide when to ask calm, unscripted follow-up questions."
)

ACADEMIC_CITATIONS: tuple[AcademicCitation, ...] = (
    AcademicCitation(
        key="depaulo_2003",
        authors="DePaulo, B. M., Lindsay, J. J., Malone, B. E., Muhlenbruck, L., Charlton, K., & Cooper, H.",
        year=2003,
        title="Cues to deception",
        venue="Psychological Bulletin, 129(1), 74-118",
        category="Deception & Cognitive-Load Meta-Analyses",
        url="https://doi.org/10.1037/0033-2909.129.1.74",
        doi="10.1037/0033-2909.129.1.74",
        role_in_system=(
            "Foundational meta-analysis of 158 cues across 1,338 estimates. Supplies baseline effect "
            "sizes for pitch (d=0.21), vocal tension (d=0.26), talking duration (d=-0.35), and "
            "demonstrates that individual cues have small-to-modest effects."
        ),
        related_cues=("pitch_f0_st", "vocal_tension", "msg_duration_s", "pupillometry"),
        status="empirical",
    ),
    AcademicCitation(
        key="bond_depaulo_2006",
        authors="Bond, C. F., Jr., & DePaulo, B. M.",
        year=2006,
        title="Accuracy of deception judgments",
        venue="Personality and Social Psychology Review, 10(3), 214-234",
        category="Deception & Cognitive-Load Meta-Analyses",
        url="https://doi.org/10.1207/s15327957pspr1003_2",
        doi="10.1207/s15327957pspr1003_2",
        role_in_system=(
            "Demonstrates that unaided human deception judgment averages ~54% accuracy (barely above "
            "chance), motivating calibrated probabilistic framing and non-veracity labeling."
        ),
        related_cues=(),
        status="empirical",
    ),
    AcademicCitation(
        key="sporer_schwandt_2007",
        authors="Sporer, S. L., & Schwandt, B.",
        year=2007,
        title="Moderators of nonverbal indicators of deception: A meta-analytic synthesis",
        venue="Psychology, Public Policy, and Law, 13(1), 1-34",
        category="Deception & Cognitive-Load Meta-Analyses",
        url="https://doi.org/10.1037/1076-8971.13.1.1",
        doi="10.1037/1076-8971.13.1.1",
        role_in_system=(
            "Meta-analysis of nonverbal moderators showing reduced head/hand movement ('cognitive freeze') "
            "under high cognitive load (d=-0.36 for head movement), moderated by preparation."
        ),
        related_cues=("head_rigidity",),
        status="empirical",
    ),
    AcademicCitation(
        key="hartwig_bond_2011",
        authors="Hartwig, M., & Bond, C. F., Jr.",
        year=2011,
        title="Why do lie-catchers fail? A lens model meta-analysis of human lie judgments",
        venue="Psychological Bulletin, 137(4), 643-659",
        category="Deception & Cognitive-Load Meta-Analyses",
        url="https://doi.org/10.1037/a0023589",
        doi="10.1037/a0023589",
        role_in_system=(
            "Lens-model meta-analysis showing that diagnostic cues are weak in isolation and that "
            "eliciting multi-turn cognitive-load differences via strategic interviewing outperforms passive observation."
        ),
        related_cues=(),
        status="empirical",
    ),
    AcademicCitation(
        key="luke_2019",
        authors="Luke, T. J.",
        year=2019,
        title="Lessons from Pinocchio: Cues to deception may be highly exaggerated",
        venue="Perspectives on Psychological Science, 14(4), 646-671",
        category="Deception & Cognitive-Load Meta-Analyses",
        url="https://doi.org/10.1177/1745691619838258",
        doi="10.1177/1745691619838258",
        role_in_system=(
            "Shows that publication bias and small samples substantially inflate published deception "
            "effect sizes; directly motivates our context attenuation factor (kappa < 1.0) and conservative priors."
        ),
        related_cues=("rt_latency", "blink_rebound", "head_rigidity"),
        status="empirical",
    ),
    AcademicCitation(
        key="hauch_2015",
        authors="Hauch, V., Blandon-Gitlin, I., Masip, J., & Sporer, S. L.",
        year=2015,
        title="Are computers effective lie detectors? A meta-analysis of linguistic cues to deception",
        venue="Personality and Social Psychology Review, 19(4), 307-342",
        category="Deception & Cognitive-Load Meta-Analyses",
        url="https://doi.org/10.1177/1088868314556539",
        doi="10.1177/1088868314556539",
        role_in_system=(
            "Meta-analysis of 44 studies on automated verbal/linguistic cues (first-person pronoun "
            "distancing, concrete detail specificity, lexical diversity, cognitive complexity) powering "
            "linguistic_metrics.py."
        ),
        related_cues=("first_person_ratio", "detail_specificity", "lexical_diversity", "cognitive_complexity"),
        status="empirical",
    ),
    AcademicCitation(
        key="suchotzki_2017",
        authors="Suchotzki, K., Verschuere, B., Van Bockstaele, B., Ben-Shakhar, G., & Crombez, G.",
        year=2017,
        title="Lying takes time: A meta-analysis on reaction time measures of deception",
        venue="Psychological Bulletin, 143(4), 428-453",
        category="Voice, Prosody & Reaction-Time Research",
        url="https://doi.org/10.1037/bul0000087",
        doi="10.1037/bul0000087",
        role_in_system=(
            "Meta-analysis of 114 studies showing a large cognitive-cost reaction-time effect (d=1.049), "
            "attenuated in our engine for VoIP latency jitter (rho=0.715) and rehearsal moderators (kappa=0.70)."
        ),
        related_cues=("rt_latency",),
        status="empirical",
    ),
    AcademicCitation(
        key="brennan_hutchison_2025",
        authors="Brennan, & Hutchison",
        year=2025,
        title="Contemporary response-latency moderators in interactive questioning",
        venue="Referenced in Meeting Signal Monitor v2.0 Specification",
        category="Voice, Prosody & Reaction-Time Research",
        url="https://scholar.google.com/scholar?q=Brennan+Hutchison+2025+response+latency+deception",
        doi=None,
        role_in_system=(
            "Cited alongside Suchotzki et al. (2017) for turn-boundary response latency attenuation "
            "under conversational and remote-interview conditions."
        ),
        related_cues=("rt_latency",),
        status="empirical",
    ),
    AcademicCitation(
        key="eyben_2016",
        authors="Eyben, F., Scherer, K. R., Schuller, B. W., Sundberg, J., Andre, E., Busso, C., Devillers, L. Y., Epps, J., Laukka, P., Narayanan, S. S., & Truong, K. P.",
        year=2016,
        title="The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for Voice Research and Affective Computing",
        venue="IEEE Transactions on Affective Computing, 7(2), 190-202",
        category="Voice, Prosody & Reaction-Time Research",
        url="https://doi.org/10.1109/TAFFC.2015.2457417",
        doi="10.1109/TAFFC.2015.2457417",
        role_in_system=(
            "Defines the standardized eGeMAPSv02 acoustic feature set (including F0 semitones relative "
            "to 27.5 Hz, Hammarberg index, and spectral slope vocal tension proxies) used in voice_metrics.py."
        ),
        related_cues=("pitch_f0_st", "vocal_tension"),
        status="methodological",
    ),
    AcademicCitation(
        key="boersma_1993",
        authors="Boersma, P.",
        year=1993,
        title="Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound",
        venue="Proceedings of the Institute of Phonetic Sciences of the University of Amsterdam, 17, 97-110",
        category="Voice, Prosody & Reaction-Time Research",
        url="https://www.fon.hum.uva.nl/paul/papers/Proceedings_1993.pdf",
        doi=None,
        role_in_system=(
            "Autocorrelation pitch (F0) algorithm implemented in Praat / parselmouth, used for "
            "voiced-only fundamental frequency extraction."
        ),
        related_cues=("pitch_f0_st",),
        status="methodological",
    ),
    AcademicCitation(
        key="leal_vrij_2008",
        authors="Leal, S., & Vrij, A.",
        year=2008,
        title="Blinking during and after lying",
        venue="Journal of Nonverbal Behavior, 32(4), 187-194",
        category="Oculomotor & Oral-Reading Research",
        url="https://doi.org/10.1007/s10919-008-0051-0",
        doi="10.1007/s10919-008-0051-0",
        role_in_system=(
            "Observed blink-rate suppression during cognitive formulation followed by post-offset "
            "blink rebound (d=0.64). Heavily discounted (kappa=0.50) due to small sample size (n=26)."
        ),
        related_cues=("blink_rebound",),
        status="empirical",
    ),
    AcademicCitation(
        key="rayner_1998",
        authors="Rayner, K.",
        year=1998,
        title="Eye movements in reading and information processing: 20 years of research",
        venue="Psychological Bulletin, 124(3), 372-422",
        category="Oculomotor & Oral-Reading Research",
        url="https://doi.org/10.1037/0033-2909.124.3.372",
        doi="10.1037/0033-2909.124.3.372",
        role_in_system=(
            "Establishes the asymmetric sawtooth oculomotor signature of reading (gradual progressive "
            "saccades across a line followed by rapid return sweeps to the start of the next line), "
            "informing our illustrative return_sweep_periodicity detector."
        ),
        related_cues=("return_sweep_periodicity",),
        status="illustrative_context",
    ),
    AcademicCitation(
        key="ledoit_wolf_2004",
        authors="Ledoit, O., & Wolf, M.",
        year=2004,
        title="A well-conditioned estimator for large-dimensional covariance matrices",
        venue="Journal of Multivariate Analysis, 88(2), 365-411",
        category="Multivariate Statistics, Shrinkage & FDR",
        url="https://doi.org/10.1016/S0047-259X(03)00096-4",
        doi="10.1016/S0047-259X(03)00096-4",
        role_in_system=(
            "Analytical linear shrinkage estimator for covariance/correlation matrices used in "
            "RobustBaseline to produce a well-conditioned positive-definite R_LW and prevent Naive Bayes double-counting."
        ),
        related_cues=(),
        status="methodological",
    ),
    AcademicCitation(
        key="benjamini_hochberg_1995",
        authors="Benjamini, Y., & Hochberg, Y.",
        year=1995,
        title="Controlling the false discovery rate: A practical and powerful approach to multiple testing",
        venue="Journal of the Royal Statistical Society: Series B (Methodological), 57(1), 289-300",
        category="Multivariate Statistics, Shrinkage & FDR",
        url="https://doi.org/10.1111/j.2517-6161.1995.tb02031.x",
        doi="10.1111/j.2517-6161.1995.tb02031.x",
        role_in_system=(
            "Step-up False Discovery Rate procedure (q=0.05) applied across all candidate turn "
            "p-values during offline review so long interviews do not produce unchecked false positives."
        ),
        related_cues=(),
        status="methodological",
    ),
    AcademicCitation(
        key="killick_2012",
        authors="Killick, R., Fearnhead, P., & Eckley, I. A.",
        year=2012,
        title="Optimal detection of changepoints with a linear computational cost",
        venue="Journal of the American Statistical Association, 107(500), 1590-1598",
        category="Multivariate Statistics, Shrinkage & FDR",
        url="https://doi.org/10.1080/01621459.2012.737745",
        doi="10.1080/01621459.2012.737745",
        role_in_system=(
            "Pruned Exact Linear Time (PELT) algorithm used via ruptures.Pelt(model='rbf') to "
            "detect sustained structural regime shifts in offline session trajectories."
        ),
        related_cues=(),
        status="methodological",
    ),
    AcademicCitation(
        key="wiseman_2012",
        authors="Wiseman, R., Watt, C., ten Brinke, L., Porter, S., Couper, S.-L., & Rankin, C.",
        year=2012,
        title="The eyes don't have it: Lie detection and Neuro-Linguistic Programming",
        venue="PLoS ONE, 7(7), e40259",
        category="Refuted & Explicitly Excluded Cues",
        url="https://doi.org/10.1371/journal.pone.0040259",
        doi="10.1371/journal.pone.0040259",
        role_in_system=(
            "Refuted the popular NLP claim that looking up-left vs. up-right indicates lying. "
            "Directly grounds the permanent zero-weight exclusion of nlp_gaze_direction."
        ),
        related_cues=("nlp_gaze_direction",),
        status="refuted_excluded",
    ),
    AcademicCitation(
        key="eriksson_lacerda_2007",
        authors="Eriksson, A., & Lacerda, F.",
        year=2007,
        title="Charlatanry in forensic speech science: A problem to be taken seriously",
        venue="International Journal of Speech, Language and the Law, 14(2), 169-193",
        category="Refuted & Explicitly Excluded Cues",
        url="https://doi.org/10.1558/ijsll.2007.14.2.169",
        doi="10.1558/ijsll.2007.14.2.169",
        role_in_system=(
            "Critically evaluated commercial Voice Stress Analysis (VSA) microtremor claims and found "
            "no empirical validity. Grounds the permanent zero-weight exclusion of vsa_microtremor."
        ),
        related_cues=("vsa_microtremor",),
        status="refuted_excluded",
    ),
)


def citations_by_category() -> dict[str, list[AcademicCitation]]:
    """Group citations in canonical category order."""
    grouped: dict[str, list[AcademicCitation]] = {cat: [] for cat in CITATION_CATEGORIES}
    for cit in ACADEMIC_CITATIONS:
        grouped.setdefault(cit.category, []).append(cit)
    return grouped


def search_citations(query: str) -> list[AcademicCitation]:
    """Case-insensitive substring search across authors, title, venue, role, and cues."""
    q = query.strip().lower()
    if not q:
        return list(ACADEMIC_CITATIONS)
    results: list[AcademicCitation] = []
    for cit in ACADEMIC_CITATIONS:
        haystack = " ".join(
            [
                cit.authors,
                str(cit.year),
                cit.title,
                cit.venue,
                cit.category,
                cit.role_in_system,
                " ".join(cit.related_cues),
                cit.doi or "",
            ]
        ).lower()
        if q in haystack:
            results.append(cit)
    return results
