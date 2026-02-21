"""
Prompt templates for MedGemma surgical state inference.

Builds structured prompts from RollingBuffer context to extract:
  - Current surgical phase
  - Active medications
  - Vital signs assessment
  - Device states
  - Risk flags
  - Predicted next step

The prompts use a system/user/assistant format suitable for
instruction-tuned models (MedGemma 4B IT, Gemma 2 IT, etc.).

Template hierarchy:
  1. SYSTEM_PROMPT — fixed surgical context
  2. build_state_prompt() — combines transcript + events → user prompt
  3. format_for_model() — wraps with model-specific chat tokens
"""

import json
from typing import Dict, List, Optional

# ============================================================
# System Prompt
# ============================================================

SYSTEM_PROMPT = """You are an expert surgical operating room AI assistant.
Your role is to analyze real-time transcripts from an operating room and
produce a structured JSON summary of the current surgical state.

You MUST respond with ONLY valid JSON — no markdown, no explanation, no
extra text. The JSON must follow this exact schema:

{
  "surgical_phase": "<one of: pre-op, induction, positioning, prep_and_drape, incision, dissection, main_procedure, hemostasis, closing, emergence, post-op, unknown>",
  "phase_confidence": <float 0.0-1.0>,
  "medications_active": ["<drug1>", "<drug2>"],
  "vitals_status": {
    "overall_status": "<stable|concerning|critical>",
    "heart_rate": <int or null>,
    "blood_pressure": "<systolic/diastolic or null>",
    "spo2": <int or null>
  },
  "devices_active": ["<device1>", "<device2>"],
  "risk_flags": ["<risk1>", "<risk2>"],
  "predicted_next_step": "<brief description of the likely next action>",
  "time_in_phase_estimate_s": <int seconds or null>
}

Rules:
- Infer the surgical phase from the most recent transcript context.
- List only medications explicitly mentioned or strongly implied.
- Vital signs should reflect the most recently mentioned values.
- Risk flags should be conservative — only flag genuine concerns.
- Respond with JSON ONLY. No other text."""

# ============================================================
# Valid Phases (for validation)
# ============================================================

VALID_PHASES = [
    "pre-op",
    "induction",
    "positioning",
    "prep_and_drape",
    "incision",
    "dissection",
    "main_procedure",
    "hemostasis",
    "closing",
    "emergence",
    "post-op",
    "unknown",
]

# ============================================================
# Prompt Building
# ============================================================


def build_state_prompt(
    transcript: str,
    events: Optional[List[dict]] = None,
    window_s: float = 180.0,
    entry_count: int = 0,
) -> str:
    """Build the user prompt from transcript context.

    Args:
        transcript: Combined transcript text from the rolling buffer.
        events: List of extracted event dicts from EventExtractor.
        window_s: Window size in seconds (for context).
        entry_count: Number of buffer entries (for context).

    Returns:
        Formatted user prompt string.
    """
    parts = []

    # Header with context metadata
    parts.append(
        f"[OR TRANSCRIPT — last {window_s:.0f}s, "
        f"{entry_count} segments]"
    )
    parts.append("")

    # Transcript text
    if transcript.strip():
        parts.append("TRANSCRIPT:")
        parts.append(transcript.strip())
    else:
        parts.append("TRANSCRIPT: (no speech detected)")

    # Rule-based events (if any)
    if events:
        parts.append("")
        parts.append("PRE-EXTRACTED EVENTS (from rule engine):")
        for evt in events:
            cat = evt.get("category", "")
            etype = evt.get("type", "")
            val = evt.get("value", "")
            raw = evt.get("raw_match", "")
            line = f"  - [{cat}] {etype}"
            if val:
                line += f" = {val}"
            if raw:
                line += f'  (from: "{raw}")'
            parts.append(line)

    parts.append("")
    parts.append("Analyze the above and respond with the structured JSON state.")

    return "\n".join(parts)


def build_context_prompt(context: dict) -> str:
    """Build the user prompt directly from RollingBuffer.get_context_for_llm() output.

    This is the main entry point for prompt construction in the pipeline.

    Args:
        context: Dict from RollingBuffer.get_context_for_llm().

    Returns:
        Formatted user prompt string.
    """
    return build_state_prompt(
        transcript=context.get("transcript", ""),
        events=context.get("events", []),
        window_s=context.get("window_s", 180.0),
        entry_count=context.get("entry_count", 0),
    )


def format_for_gemma(system: str, user: str) -> str:
    """Format prompt for Gemma/MedGemma instruction-tuned models.

    Uses the Gemma chat template:
        <start_of_turn>user
        {system}\\n\\n{user}<end_of_turn>
        <start_of_turn>model

    Args:
        system: System prompt text.
        user: User prompt text.

    Returns:
        Formatted prompt string ready for model input.
    """
    return (
        f"<start_of_turn>user\n"
        f"{system}\n\n{user}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )


def format_for_llama(system: str, user: str) -> str:
    """Format prompt for Llama/Mistral instruction-tuned models.

    Uses the Llama 2 chat template:
        [INST] <<SYS>>\\n{system}\\n<</SYS>>\\n\\n{user} [/INST]

    Args:
        system: System prompt text.
        user: User prompt text.

    Returns:
        Formatted prompt string.
    """
    return (
        f"[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST]\n"
    )


def format_for_generic(system: str, user: str) -> str:
    """Simple prompt format for models without specific chat template.

    Args:
        system: System prompt text.
        user: User prompt text.

    Returns:
        Formatted prompt string.
    """
    return f"### System:\n{system}\n\n### User:\n{user}\n\n### Assistant:\n"


def build_full_prompt(
    context: dict,
    model_format: str = "gemma",
) -> str:
    """Build the complete prompt including system prompt and chat formatting.

    This is the highest-level prompt builder. It takes the buffer context
    dict and returns a ready-to-send prompt string.

    Args:
        context: Dict from RollingBuffer.get_context_for_llm().
        model_format: Chat template format. One of "gemma", "llama", "generic".

    Returns:
        Complete formatted prompt string.

    Raises:
        ValueError: If model_format is unknown.
    """
    user_prompt = build_context_prompt(context)

    formatters = {
        "gemma": format_for_gemma,
        "llama": format_for_llama,
        "generic": format_for_generic,
    }

    formatter = formatters.get(model_format)
    if formatter is None:
        raise ValueError(
            f"Unknown model_format: {model_format!r}. "
            f"Choose from: {list(formatters.keys())}"
        )

    return formatter(SYSTEM_PROMPT, user_prompt)


# ============================================================
# Response Parsing
# ============================================================


def parse_llm_response(text: str) -> Dict:
    """Parse the LLM response text into a structured state dict.

    Attempts to extract valid JSON from the response. Handles common
    issues like markdown code blocks, trailing text, etc.

    Args:
        text: Raw text from the LLM.

    Returns:
        Parsed dict with the surgical state. Returns a default
        "unknown" state if parsing fails.
    """
    # Strip markdown code fences if present
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    # Try to find JSON object in the text
    # Look for the first { and last } pair
    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start != -1 and end != -1 and end > start:
        json_str = cleaned[start : end + 1]
        try:
            parsed = json.loads(json_str)
            return _validate_state(parsed)
        except json.JSONDecodeError:
            pass

    # If all else fails, return default
    return _default_state()


def _validate_state(state: dict) -> dict:
    """Validate and normalize the parsed state dict.

    Ensures all required fields exist with correct types.

    Args:
        state: Raw parsed dict from LLM.

    Returns:
        Validated and normalized state dict.
    """
    validated = {}

    # Surgical phase
    phase = state.get("surgical_phase", "unknown")
    if phase not in VALID_PHASES:
        phase = "unknown"
    validated["surgical_phase"] = phase

    # Phase confidence
    conf = state.get("phase_confidence", 0.5)
    try:
        conf = float(conf)
        conf = max(0.0, min(1.0, conf))
    except (TypeError, ValueError):
        conf = 0.5
    validated["phase_confidence"] = round(conf, 2)

    # Medications
    meds = state.get("medications_active", [])
    if not isinstance(meds, list):
        meds = []
    validated["medications_active"] = [str(m) for m in meds]

    # Vitals
    vitals = state.get("vitals_status", {})
    if not isinstance(vitals, dict):
        vitals = {}
    validated["vitals_status"] = {
        "overall_status": vitals.get("overall_status", "stable"),
        "heart_rate": vitals.get("heart_rate"),
        "blood_pressure": vitals.get("blood_pressure"),
        "spo2": vitals.get("spo2"),
    }

    # Devices
    devices = state.get("devices_active", [])
    if not isinstance(devices, list):
        devices = []
    validated["devices_active"] = [str(d) for d in devices]

    # Risk flags
    risks = state.get("risk_flags", [])
    if not isinstance(risks, list):
        risks = []
    validated["risk_flags"] = [str(r) for r in risks]

    # Next step
    validated["predicted_next_step"] = str(
        state.get("predicted_next_step", "")
    )

    # Time estimate
    time_est = state.get("time_in_phase_estimate_s")
    if time_est is not None:
        try:
            time_est = int(time_est)
        except (TypeError, ValueError):
            time_est = None
    validated["time_in_phase_estimate_s"] = time_est

    return validated


def _default_state() -> dict:
    """Return a default "unknown" state when parsing fails."""
    return {
        "surgical_phase": "unknown",
        "phase_confidence": 0.0,
        "medications_active": [],
        "vitals_status": {
            "overall_status": "stable",
            "heart_rate": None,
            "blood_pressure": None,
            "spo2": None,
        },
        "devices_active": [],
        "risk_flags": [],
        "predicted_next_step": "Awaiting more context",
        "time_in_phase_estimate_s": None,
    }
