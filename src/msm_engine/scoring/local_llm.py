"""Optional 100% local LLM client (Ollama / localhost) for semantic statement analysis.

Runs strictly opt-in against a local Ollama server (e.g. `http://127.0.0.1:11434`
on an RTX 3090) using Python's stdlib `urllib.request` with zero cloud calls and
graceful fallback to rule-based heuristics whenever disabled or unreachable.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

from msm_engine.core.config import LocalLlmConfig
from msm_engine.scoring.linguistic_metrics import ConsistencyFlag
from msm_engine.scoring.statement_analyzer import StatementGrade, StatementType

_FORBIDDEN_WORDS_RE = re.compile(r"\b(lie|lies|lying|lied|liar|deceptive|truthful|veracity)\b", re.I)


def _sanitize_scientific_text(text: str) -> str:
    """Enforce AGENTS.md naming guardrails on any LLM-generated UI prompt/rationale."""
    cleaned = _FORBIDDEN_WORDS_RE.sub("inconsistent signal", text).strip()
    return cleaned


def check_local_llm_available(
    endpoint: str = "http://127.0.0.1:11434",
    *,
    timeout_s: float = 1.5,
) -> tuple[bool, list[str]]:
    """Probe local Ollama `/api/tags` endpoint; return `(available, model_names)`."""
    url = endpoint.rstrip("/") + "/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [
            str(m.get("name", ""))
            for m in payload.get("models", [])
            if isinstance(m, dict) and m.get("name")
        ]
        return True, models
    except Exception:
        return False, []


def _ollama_generate_json(prompt: str, config: LocalLlmConfig) -> dict[str, Any] | None:
    """Send a JSON-mode generation request to a local Ollama server."""
    if not config.enabled:
        return None
    url = config.endpoint.rstrip("/") + "/api/generate"
    body = json.dumps(
        {
            "model": config.model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": 320},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=config.timeout_s) as resp:
            outer = json.loads(resp.read().decode("utf-8"))
        raw_text = str(outer.get("response", "")).strip()
        if not raw_text:
            return None
        parsed = json.loads(raw_text)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def llm_classify_statement(
    text: str,
    config: LocalLlmConfig,
) -> tuple[StatementType, str] | None:
    """Refine statement classification (`fact` | `opinion` | `question` | `filler`) via local LLM."""
    if not config.enabled or not text.strip():
        return None
    prompt = (
        "Classify the spoken statement into exactly one category: "
        '"fact" (verifiable claim about events, dates, numbers, actions), '
        '"opinion" (subjective belief, feeling, preference, or hedge), '
        '"question" (interrogative), or "filler" (greeting/backchannel).\n'
        'Respond strictly as JSON: {"type": "fact|opinion|question|filler", "reason": "short 5-10 word reason"}.\n'
        f'Statement: "{text.strip()}"'
    )
    data = _ollama_generate_json(prompt, config)
    if not data:
        return None
    raw_type = str(data.get("type", "")).strip().lower()
    mapping = {
        "fact": StatementType.FACT,
        "opinion": StatementType.OPINION,
        "question": StatementType.QUESTION,
        "filler": StatementType.FILLER,
    }
    stype = mapping.get(raw_type)
    if stype is None:
        return None
    reason = _sanitize_scientific_text(str(data.get("reason", "Local LLM classification")))
    return stype, f"LLM: {reason}"


def llm_detect_semantic_contradictions(
    statements: Sequence[StatementGrade],
    config: LocalLlmConfig,
) -> list[ConsistencyFlag]:
    """Detect semantic cross-turn contradictions among factual claims using a local LLM."""
    if not config.enabled:
        return []
    facts = [s for s in statements if s.statement_type == StatementType.FACT and s.text.strip()]
    if len(facts) < 2:
        return []

    # Bound prompt size cleanly for fast local inference
    subset = facts[:30]
    lines = "\n".join(f"{s.statement_id}: {s.text.strip()}" for s in subset)
    prompt = (
        "Review these timestamped factual statements from one speaker and identify ONLY clear, "
        "direct semantic contradictions (e.g., conflicting dates, counts, roles, or mutually exclusive events). "
        "Do NOT flag minor phrasing differences or unrelated topics. Never accuse the speaker of lying.\n"
        'Respond strictly as JSON: {"contradictions": [{"id_a": "S01", "id_b": "S05", '
        '"topic": "short topic", "explanation": "neutral 1-sentence discrepancy description"}]}.\n'
        f"Statements:\n{lines}"
    )
    data = _ollama_generate_json(prompt, config)
    if not data or not isinstance(data.get("contradictions"), list):
        return []

    valid_ids = {s.statement_id for s in subset}
    flags: list[ConsistencyFlag] = []
    seen_pairs: set[tuple[str, str]] = set()
    for item in data["contradictions"]:
        if not isinstance(item, dict):
            continue
        id_a = str(item.get("id_a", "")).strip()
        id_b = str(item.get("id_b", "")).strip()
        if id_a not in valid_ids or id_b not in valid_ids or id_a == id_b:
            continue
        pair = (min(id_a, id_b), max(id_a, id_b))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        topic = _sanitize_scientific_text(str(item.get("topic", "semantic detail")))
        expl = _sanitize_scientific_text(
            str(item.get("explanation", "Potential semantic discrepancy across statements."))
        )
        flags.append(
            ConsistencyFlag(
                stmt_a_id=pair[0],
                stmt_b_id=pair[1],
                shared_terms=(topic,) if topic else (),
                summary=f"Semantic check (LLM): {expl}",
            )
        )
    return flags


def llm_suggest_followup_probe(
    statement: StatementGrade,
    top_drivers: str,
    config: LocalLlmConfig,
) -> str | None:
    """Generate a calm, neutral Verifiability-Approach clarifying question via local LLM."""
    if not config.enabled or not statement.text.strip():
        return None
    prompt = (
        "Using the Verifiability Approach (Vrij & Nahari), draft ONE calm, polite, non-accusatory "
        "follow-up question asking for a concrete, verifiable detail (such as a specific timeframe, "
        "artifact, or step) about the speaker's statement. Never use accusatory words.\n"
        'Respond strictly as JSON: {"question": "your single neutral question"}.\n'
        f'Statement: "{statement.text.strip()}"\n'
        f"Observed signal context: {top_drivers or 'elevated cognitive load'}"
    )
    data = _ollama_generate_json(prompt, config)
    if not data:
        return None
    q = _sanitize_scientific_text(str(data.get("question", "")))
    return q if q else None
