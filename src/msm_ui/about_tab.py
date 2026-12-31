"""In-App 'About & Science' Tab backed by the shared msm_engine.science.citations registry."""

from __future__ import annotations

import html

from PyQt6.QtWidgets import (
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from msm_engine.science.citations import (
    CITATION_CATEGORIES,
    SCIENTIFIC_GUARDRAILS_SUMMARY,
    AcademicCitation,
    search_citations,
)
from msm_engine.scoring.bayesian_model import (
    DEFAULT_DECEPTION_CUES,
    DEFAULT_SCRIPT_CUES,
    EXCLUDED_CUES,
)


class AboutScienceTab(QWidget):
    """Displays scientific guardrails, mathematical formulas, parameter provenance, and clickable DOIs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # Scientific Guardrails Banner
        guard = QFrame()
        guard.setObjectName("Card")
        g_lay = QVBoxLayout(guard)
        g_title = QLabel("Scientific Guardrails & Scope")
        g_title.setStyleSheet("font-weight: 700; font-size: 14px; color: #10B981;")
        g_body = QLabel(SCIENTIFIC_GUARDRAILS_SUMMARY)
        g_body.setWordWrap(True)
        g_lay.addWidget(g_title)
        g_lay.addWidget(g_body)
        root.addWidget(guard)

        # Middle: Mathematical Core + Parameter Provenance Table
        mid = QHBoxLayout()

        math_group = QGroupBox("Core Mathematical Formulation")
        m_lay = QVBoxLayout(math_group)
        math_browser = QTextBrowser()
        math_browser.setReadOnly(True)
        math_browser.setHtml(self._formulas_html())
        m_lay.addWidget(math_browser)
        mid.addWidget(math_group, stretch=5)

        param_group = QGroupBox("Cue Parameter Provenance (Empirical vs. Illustrative vs. Excluded)")
        p_lay = QVBoxLayout(param_group)
        self._param_table = self._build_parameter_table()
        p_lay.addWidget(self._param_table)
        mid.addWidget(param_group, stretch=5)
        root.addLayout(mid, stretch=4)

        # Bottom: Searchable Clickable Academic Bibliography
        bib_group = QGroupBox("Academic Research && Clickable Citations")
        b_lay = QVBoxLayout(bib_group)

        search_row = QHBoxLayout()
        search_row.addWidget(QLabel("Filter citations:"))
        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("Search by author, year, cue, or method (e.g. DePaulo, Ledoit, Wiseman, FDR)...")
        self._search_edit.textChanged.connect(self._render_citations)
        search_row.addWidget(self._search_edit, stretch=1)
        b_lay.addLayout(search_row)

        self._bib_browser = QTextBrowser()
        self._bib_browser.setOpenExternalLinks(True)
        b_lay.addWidget(self._bib_browser, stretch=1)
        root.addWidget(bib_group, stretch=5)

        self._render_citations("")

    def _formulas_html(self) -> str:
        return """
        <div style="font-family: 'Segoe UI', sans-serif; line-height: 1.5; color: #F3F4F6;">
          <p><b>1. Within-Speaker Modified Z-Score:</b><br/>
             <code>z_j = d_sign,j · (x_j − median_j) / max(1.4826 · MAD_j, ε_j)</code></p>
          <p><b>2. Attenuated Effect Size:</b><br/>
             <code>δ_j = ρ_j · κ_j · |d_j|</code> &nbsp;(0 for disabled/excluded cues)</p>
          <p><b>3. Correlation-Corrected Precision Weights (Ledoit-Wolf R̂_LW):</b><br/>
             <code>R̂_LW,AA · w_k = δ_A</code> &nbsp;(exact missing-cue submatrix marginalization)</p>
          <p><b>4. Exact Additive Log-Likelihood Ratio (Turn k):</b><br/>
             <code>L_k = Σ (w_k,j · z_k,j − 0.5 · w_k,j · δ_k,j)</code></p>
          <p><b>5. Chained K-Turn Posterior &amp; Integrity Union:</b><br/>
             <code>P(D=1 | Z, s) = σ(logit(π) + Σ L_k + λ_R · (P(R) − 0.5))</code><br/>
             <code>P(D ∪ R) = P(R) + (1 − P(R)) · P(D)</code></p>
          <p><b>6. Multivariate Discriminability &amp; Offline BH-FDR:</b><br/>
             <code>d'_multi = sqrt(Σ δ_A^T · w_k)</code>, &nbsp;
             <code>p_k = 1 − Φ((L_k + 0.5 · d'_k²) / d'_k)</code> &nbsp;(BH-FDR q = 0.05)</p>
        </div>
        """

    def _build_parameter_table(self) -> QTableWidget:
        rows = (
            [(s, "Empirical Meta-Analysis") for s in DEFAULT_DECEPTION_CUES]
            + [(s, "Illustrative Target") for s in DEFAULT_SCRIPT_CUES]
            + [(s, "Excluded (Zero Weight)") for s in EXCLUDED_CUES.values()]
        )
        tbl = QTableWidget(len(rows), 5)
        tbl.setHorizontalHeaderLabels(["Cue", "Raw d", "Net δ", "Status", "Citation"])
        if vh := tbl.verticalHeader():
            vh.setVisible(False)
        for idx, (spec, status) in enumerate(rows):
            tbl.setItem(idx, 0, QTableWidgetItem(spec.name))
            tbl.setItem(idx, 1, QTableWidgetItem(f"{spec.raw_d:+.3f}"))
            tbl.setItem(idx, 2, QTableWidgetItem(f"{spec.attenuated_delta:.3f}"))
            tbl.setItem(idx, 3, QTableWidgetItem(status))
            tbl.setItem(idx, 4, QTableWidgetItem(spec.citation))
        tbl.resizeColumnsToContents()
        return tbl

    def _render_citations(self, query: str) -> None:
        matches = search_citations(query)
        by_cat: dict[str, list[AcademicCitation]] = {c: [] for c in CITATION_CATEGORIES}
        for cit in matches:
            by_cat.setdefault(cit.category, []).append(cit)

        parts: list[str] = ["<div style='font-family: Segoe UI, sans-serif; color: #F3F4F6;'>"]
        if not matches:
            parts.append("<p style='color: #9CA3AF;'>No citations match your search filter.</p>")
        else:
            for cat in CITATION_CATEGORIES:
                items = by_cat.get(cat, [])
                if not items:
                    continue
                parts.append(f"<h3 style='color: #06B6D4; margin-bottom: 4px;'>{html.escape(cat)}</h3>")
                for cit in items:
                    doi_link = (
                        f"<a href='{html.escape(cit.url)}' style='color: #10B981;'>"
                        f"{html.escape(cit.doi or cit.url)}</a>"
                    )
                    parts.append(
                        f"<p style='margin: 4px 0 10px 0;'>"
                        f"<b>{html.escape(cit.authors)} ({cit.year}).</b> "
                        f"<i>{html.escape(cit.title)}.</i> {html.escape(cit.venue)}. {doi_link}<br/>"
                        f"<span style='color: #9CA3AF;'>{html.escape(cit.role_in_system)}</span>"
                        f"</p>"
                    )
        parts.append("</div>")
        self._bib_browser.setHtml("".join(parts))
