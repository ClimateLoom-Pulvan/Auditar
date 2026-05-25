"""Narrative generation for Pulvan Auditar.

Resolution order:
  1. Standard Anthropic API  (ANTHROPIC_API_KEY)
  2. Azure-hosted Anthropic  (AZURE_ANTHROPIC_ENDPOINT + AZURE_ANTHROPIC_API_KEY + AZURE_ANTHROPIC_MODEL)
  3. Rule-based fallback     (offline / demo mode)
"""

import json
import os
from pathlib import Path
from typing import Any, Dict

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

_SYSTEM_PROMPT = (
    "You are an ethical AI decision auditor for a financial institution. "
    "Write in plain prose only — no markdown, no headers, no bullet points, no bold text, no horizontal rules. "
    "In 3-5 sentences: explain why this outcome was reached using the SHAP drivers, "
    "identify the anomaly if present, then end with a single 'Recommended action:' sentence "
    "telling the reviewer what to do next (e.g. override, escalate, recheck a specific feature)."
)


def _anthropic_client() -> tuple[Anthropic, str] | None:
    """Return (client, model) for standard Anthropic API, or None if not configured."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    return Anthropic(api_key=key), "claude-haiku-4-5-20251001"


def _azure_client() -> tuple[Anthropic, str] | None:
    """Return (client, model) for Azure-hosted Anthropic, or None if not configured."""
    endpoint = os.getenv("AZURE_ANTHROPIC_ENDPOINT", "")
    api_key = os.getenv("AZURE_ANTHROPIC_API_KEY", "")
    model = os.getenv("AZURE_ANTHROPIC_MODEL", "")
    placeholders = {"your-azure-anthropic-endpoint", "your-azure-anthropic-api-key", ""}
    if not all([endpoint, api_key, model]) or endpoint in placeholders or api_key in placeholders:
        return None
    # Strip trailing path segments the SDK appends itself (/v1/messages, /v1, etc.)
    for suffix in ("/v1/messages", "/v1"):
        if endpoint.endswith(suffix):
            endpoint = endpoint[: -len(suffix)]
            break
    return Anthropic(
        api_key=api_key,
        base_url=endpoint,
    ), model


def _rule_based_narrative(decision_data: Dict[str, Any]) -> str:
    """Deterministic fallback narrative when no LLM is available."""
    narrative_type = decision_data.get("type", "credit_decision")

    if narrative_type == "audit_summary":
        model = decision_data.get("model", "Unknown model")
        use_case = decision_data.get("use_case", "")
        total = decision_data.get("total_decisions", 0)
        anomaly_count = decision_data.get("anomaly_count", 0)
        breakdown = decision_data.get("anomaly_breakdown", {})
        drift = decision_data.get("drift_detected", False)
        rate = round(anomaly_count / total * 100, 1) if total else 0
        breakdown_str = ", ".join(f"{k}: {v}" for k, v in breakdown.items()) or "none"
        drift_note = "Drift was detected against the previous batch baseline." if drift else "No model drift detected."
        return (
            f"[Offline narrative] Audit complete for {model} ({use_case}). "
            f"{anomaly_count} anomalies found across {total} decisions ({rate}%). "
            f"Breakdown — {breakdown_str}. {drift_note}"
        )

    if narrative_type == "decision_investigation":
        model = decision_data.get("model", "model")
        outcome = decision_data.get("outcome", "unknown outcome")
        atype = decision_data.get("anomaly_type") or "no anomaly pattern"
        areason = decision_data.get("anomaly_reason", "")
        drivers = decision_data.get("top_shap_drivers", [])
        top = drivers[0] if drivers else {}
        top_feature = top.get("feature", "unknown feature")
        top_impact = top.get("impact", 0)
        drift = decision_data.get("drift_detected", False)
        drift_note = " Model drift was also detected in this batch." if drift else ""
        recommendations = {
            "false_positive": "Recommended action: Manual override suggested — identity signals are positive.",
            "policy_violation": "Recommended action: Escalate to credit policy team for review.",
            "geographic_bias": "Recommended action: Flag for fairness audit before next model deployment.",
            "outlier_driver": "Recommended action: Verify feature value accuracy before acting on this decision.",
        }
        rec = recommendations.get(atype, "Recommended action: Human review advised.")
        return (
            f"[Offline narrative] {model} produced a {outcome} decision. "
            f"The primary driver was {top_feature} (SHAP impact: {top_impact:+.4f}). "
            f"Anomaly classification: {atype}. {areason}.{drift_note} "
            f"Review the SHAP drivers above to understand which features pushed this decision. "
            f"{rec}"
        )

    # Default: credit decision
    approved = decision_data.get("approved", False)
    score = decision_data.get("credit_score", "N/A")
    prob = decision_data.get("probability", 0)
    debt = decision_data.get("existing_debt", 0)
    income = decision_data.get("income", 0)
    verdict = "approved" if approved else "declined"
    dti = round((debt / income) * 100, 1) if income else "N/A"
    if approved:
        reason = (
            f"The application was {verdict} based on a strong credit score of {score} "
            f"and a manageable debt-to-income ratio of {dti}%. "
            f"The model assigned an approval probability of {prob:.1%}."
        )
    else:
        reason = (
            f"The application was {verdict}. "
            f"With a credit score of {score} and a debt-to-income ratio of {dti}%, "
            f"the risk profile did not meet the approval threshold. "
            f"The model assigned an approval probability of {prob:.1%}."
        )
    return f"[Offline narrative] {reason}"


def generate_narrative(decision_data: Dict[str, Any]) -> str:
    """Generate a natural language explanation for a credit decision."""
    client_pair = _anthropic_client() or _azure_client()

    if client_pair is None:
        return _rule_based_narrative(decision_data)

    client, model = client_pair
    response = client.messages.create(
        model=model,
        max_tokens=300,
        temperature=0.2,
        messages=[{
            "role": "user",
            "content": _SYSTEM_PROMPT + "\n\n" + json.dumps(decision_data, indent=2),
        }],
    )
    return response.content[0].text.strip()
