"""Self-contained Markdown & HTML Session Dossier exporter (pure headless engine)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from msm_engine.capture.file_source import OfflineAuditReport
from msm_engine.scoring.bayesian_model import format_top_drivers
from msm_engine.scoring.statement_analyzer import StatementType

_DISCLAIMER = (
    "Scientific Guardrail: This dossier reports within-speaker statistical deviations in "
    "cognitive load, autonomic arousal, linguistic structure, and oral-reading cadence. "
    "It does NOT determine veracity and must be used solely to guide calm, unscripted follow-up questions."
)


def render_offline_report_markdown(report: OfflineAuditReport) -> str:
    """Render an OfflineAuditReport as clean GitHub-Flavored Markdown."""
    stmts = report.statements
    n_facts = sum(1 for s in stmts if s.statement_type == StatementType.FACT)
    n_strong = sum(
        1
        for s in stmts
        if s.recommendation_label
        in ("Strong Elevated Signal", "Elevated Combined Integrity Signal")
    )
    n_mod = sum(1 for s in stmts if s.recommendation_label == "Follow-Up Probe Suggested")
    n_unc = sum(1 for s in stmts if s.recommendation_label == "Uncertain / Insufficient Signal")

    lines = [
        f"# Meeting Signal Monitor — Audit Dossier: `{Path(report.source_path).name}`",
        "",
        f"> {_DISCLAIMER}",
        "",
        "## Executive Summary",
        f"- **Duration:** {report.duration_ms / 1000:.1f} s",
        f"- **Baseline Window:** {report.baseline_window_ms[0] / 1000:.1f} s – {report.baseline_window_ms[1] / 1000:.1f} s",
        f"- **Transcription / Diarization:** {'Whisper' if report.whisper_available else 'VAD Segments'} / `{report.diarization_backend}`",
        f"- **Total Statements:** {len(stmts)} ({n_facts} Factual Claims)",
        f"- **Tier Breakdown:** {n_strong} Strong Elevated Signal · {n_mod} Follow-Up Probe Suggested · {n_unc} Uncertain / Insufficient Signal",
        f"- **BH-FDR Surviving Claims ($q = {report.fdr_q:.2f}$):** {sum(1 for s in stmts if s.bh_fdr_pass)}",
        f"- **Cross-Turn Consistency Flags:** {len(report.consistency_flags)}",
        f"- **PELT Regime Shifts:** {len(report.regime_shift_ms)}",
        "",
    ]

    if report.consistency_flags:
        lines.append("## Cross-Turn Factual Consistency Flags")
        for fl in report.consistency_flags:
            topic = ", ".join(fl.shared_terms) if fl.shared_terms else "factual detail"
            lines.append(
                f"- **`{fl.stmt_a_id}` ↔ `{fl.stmt_b_id}`** (*{topic}*): {fl.summary}"
            )
        lines.append("")

    lines.append("## Statement-by-Statement Breakdown")
    lines.append("| ID | Time (s) | Type | P(D\\|E) | Signal Tier | BH-FDR | Top Drivers | Quote |")
    lines.append("| :--- | :---: | :---: | :---: | :--- | :---: | :--- | :--- |")
    for st in stmts:
        drivers = format_top_drivers(st.cue_contributions) or "—"
        quote = st.text.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {st.statement_id} | {st.start_ms / 1000:.1f}–{st.end_ms / 1000:.1f} | "
            f"{st.statement_type.value.upper()} | {st.posterior_d * 100:.1f}% | "
            f"{st.recommendation_label} | {'PASS' if st.bh_fdr_pass else '—'} | "
            f"{drivers} | \"{quote}\" |"
        )
    lines.append("")
    return "\n".join(lines)


def _badge_color(label: str) -> str:
    if label in ("Strong Elevated Signal", "Elevated Combined Integrity Signal"):
        return "#F97316"
    if label == "Follow-Up Probe Suggested":
        return "#F59E0B"
    if label == "High Script-Read Pattern":
        return "#06B6D4"
    if label in ("Uncertain / Insufficient Signal", "Opinion / Non-Factual", "Question / Prompt"):
        return "#94A3B8"
    return "#10B981"


def render_offline_report_html(report: OfflineAuditReport) -> str:
    """Render an OfflineAuditReport as a self-contained dark-themed HTML dossier."""
    stmts = report.statements
    by_id = {s.statement_id: s for s in stmts}
    n_facts = sum(1 for s in stmts if s.statement_type == StatementType.FACT)
    n_strong = sum(
        1
        for s in stmts
        if s.recommendation_label
        in ("Strong Elevated Signal", "Elevated Combined Integrity Signal")
    )
    n_mod = sum(1 for s in stmts if s.recommendation_label == "Follow-Up Probe Suggested")

    cons_html = ""
    if report.consistency_flags:
        items = []
        for fl in report.consistency_flags:
            sa = by_id.get(fl.stmt_a_id)
            sb = by_id.get(fl.stmt_b_id)
            qa = html.escape(sa.text) if sa else ""
            qb = html.escape(sb.text) if sb else ""
            topic = ", ".join(fl.shared_terms) if fl.shared_terms else "factual detail"
            items.append(
                f"<div class='cons-card'>"
                f"<div class='cons-hdr'>{html.escape(fl.stmt_a_id)} ↔ "
                f"{html.escape(fl.stmt_b_id)} · {html.escape(topic)}</div>"
                f"<div class='cons-reason'>{html.escape(fl.summary)}</div>"
                f"<div class='pair'><div><b>{html.escape(fl.stmt_a_id)}:</b> \"{qa}\"</div>"
                f"<div><b>{html.escape(fl.stmt_b_id)}:</b> \"{qb}\"</div></div></div>"
            )
        cons_html = "<h2>Cross-Turn Factual Consistency Flags</h2>" + "".join(items)

    rows = []
    for st in stmts:
        col = _badge_color(st.recommendation_label)
        drivers = html.escape(format_top_drivers(st.cue_contributions) or "—")
        rows.append(
            f"<tr>"
            f"<td><code>{html.escape(st.statement_id)}</code></td>"
            f"<td><code>{st.start_ms / 1000:.1f}–{st.end_ms / 1000:.1f}s</code></td>"
            f"<td>{html.escape(st.statement_type.value.upper())}</td>"
            f"<td style='color:{col};font-weight:700;'>{st.posterior_d * 100:.1f}%</td>"
            f"<td><span class='pill' style='border-color:{col};color:{col};'>"
            f"{html.escape(st.recommendation_label)}</span></td>"
            f"<td>{'✓' if st.bh_fdr_pass else '—'}</td>"
            f"<td class='muted'>{drivers}</td>"
            f"<td>\"{html.escape(st.text)}\"</td>"
            f"</tr>"
        )

    title = html.escape(Path(report.source_path).name)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Meeting Signal Monitor Dossier — {title}</title>
<style>
  body {{ background:#0F1115; color:#F3F4F6; font-family:Segoe UI,system-ui,sans-serif; margin:24px auto; max-width:1180px; line-height:1.45; }}
  h1,h2 {{ color:#F3F4F6; }}
  .banner {{ background:#181C23; border-left:4px solid #06B6D4; padding:12px 16px; border-radius:6px; color:#CBD5E1; margin-bottom:18px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:#181C23; border:1px solid #262C36; border-radius:8px; padding:12px; }}
  .kpi .v {{ font-size:22px; font-weight:700; font-family:Consolas,monospace; }}
  .kpi .l {{ color:#9CA3AF; font-size:12px; }}
  table {{ width:100%; border-collapse:collapse; background:#181C23; border:1px solid #262C36; font-size:13px; }}
  th,td {{ padding:8px 10px; border-bottom:1px solid #262C36; text-align:left; vertical-align:top; }}
  th {{ background:#141820; color:#9CA3AF; font-size:11px; text-transform:uppercase; }}
  .pill {{ border:1px solid; border-radius:999px; padding:2px 8px; font-size:11px; white-space:nowrap; }}
  .muted {{ color:#9CA3AF; font-size:12px; }}
  .cons-card {{ background:#181C23; border:1px solid #F59E0B; border-left:4px solid #F59E0B; border-radius:8px; padding:12px; margin-bottom:10px; }}
  .cons-hdr {{ color:#F59E0B; font-weight:700; margin-bottom:4px; }}
  .cons-reason {{ color:#CBD5E1; font-size:13px; margin-bottom:8px; }}
  .pair {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; font-size:12px; color:#E5E7EB; }}
</style>
</head>
<body>
  <h1>Meeting Signal Monitor — Audit Dossier: <code>{title}</code></h1>
  <div class="banner">{html.escape(_DISCLAIMER)}</div>
  <div class="kpis">
    <div class="kpi"><div class="v">{len(stmts)}</div><div class="l">Statements ({n_facts} Factual Claims)</div></div>
    <div class="kpi"><div class="v" style="color:#F97316;">{n_strong}</div><div class="l">Strong Elevated Signal</div></div>
    <div class="kpi"><div class="v" style="color:#F59E0B;">{n_mod}</div><div class="l">Follow-Up Probe Suggested</div></div>
    <div class="kpi"><div class="v" style="color:#06B6D4;">{len(report.consistency_flags)}</div><div class="l">Consistency Flags</div></div>
  </div>
  {cons_html}
  <h2>Statement-by-Statement Breakdown</h2>
  <table>
    <thead><tr><th>ID</th><th>Window</th><th>Type</th><th>P(D|E)</th><th>Tier</th><th>FDR</th><th>Top Drivers</th><th>Quote</th></tr></thead>
    <tbody>{"".join(rows)}</tbody>
  </table>
</body>
</html>"""


def export_offline_report_markdown(report: OfflineAuditReport, out_path: str | Path) -> Path:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_offline_report_markdown(report), encoding="utf-8")
    return target


def export_offline_report_html(report: OfflineAuditReport, out_path: str | Path) -> Path:
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_offline_report_html(report), encoding="utf-8")
    return target


def export_session_dossier_markdown(session_data: dict[str, Any], out_path: str | Path) -> Path:
    """Export a recorded SQLite live session dictionary as a readable Markdown dossier."""
    sess = session_data.get("session", {})
    events = session_data.get("events", [])
    probes = session_data.get("turn_probes", [])
    frames = session_data.get("telemetry_frames", [])

    lines = [
        f"# Session Dossier — `{sess.get('session_id', 'unknown')}`",
        "",
        f"> {_DISCLAIMER}",
        "",
        "## Session Metadata",
        f"- **Mode / Preset:** `{sess.get('mode', '')}` / `{sess.get('preset_name', '')}`",
        f"- **Started (UTC):** `{sess.get('started_at_iso', '')}`",
        f"- **Telemetry Frames:** {len(frames)} · **Turn Probes:** {len(probes)} · **Events:** {len(events)}",
        "",
    ]
    if events:
        lines.append("## Key Events")
        for ev in events[:50]:
            lines.append(
                f"- `[{ev.get('ts_ms', 0) / 1000:.1f}s]` **{ev.get('event_type', '')}** "
                f"({ev.get('severity', '')}): {ev.get('summary', '')}"
            )
        lines.append("")

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target
