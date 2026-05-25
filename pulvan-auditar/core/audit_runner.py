"""Audit pipeline: SHAP → anomaly detection → drift → narrative."""

import json
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import requests as http_requests
from sklearn.ensemble import RandomForestClassifier

from core import anomaly as anomaly_mod
from core.drift import compute_drift
from core.explainer import create_tree_explainer, explain_instance
from narrative.generator import generate_narrative
from storage.models import get_session
from storage.tenant_models import AuditJob, AuditedDecision, Organisation, RegisteredModel

_HIGH_SEVERITY = {"policy_violation", "geographic_bias"}


def run_audit(job_id: int) -> None:
    """Run the full audit pipeline for a job and persist results."""
    # Collected after commit so webhooks fire strictly after the DB transaction closes.
    _webhook_url: str | None = None
    _webhook_org_id: str | None = None
    _webhook_high: list = []

    session = get_session()
    try:
        job = session.get(AuditJob, job_id)
        model_rec = session.get(RegisteredModel, job.model_id)
        decisions = session.query(AuditedDecision).filter_by(job_id=job_id).all()

        job.status = "running"
        session.commit()

        feature_names = json.loads(model_rec.feature_names)
        use_case = model_rec.use_case

        # Build feature matrix for SHAP background
        X = np.asarray(
            [list(json.loads(d.features_json).values()) for d in decisions],
            dtype=float,
        )

        # Use TreeExplainer backed by a tiny RF trained on the submitted batch
        # (we don't have the org's actual model — this approximates feature importance)
        proxy = _fit_proxy_model(X, decisions)
        explainer = create_tree_explainer(proxy)

        all_shap: List[List[float]] = []
        for dec in decisions:
            fv = list(json.loads(dec.features_json).values())
            shap_vals, shap_exp = explain_instance(explainer, fv)
            flat = shap_vals.flatten().tolist()
            dec.shap_values = json.dumps([round(v, 6) for v in flat])
            dec.shap_expected = round(shap_exp, 6)
            all_shap.append(flat)
        session.flush()

        # Anomaly classification
        means, stds = anomaly_mod.batch_shap_stats(all_shap)
        anomaly_count = 0
        for dec, shap_flat in zip(decisions, all_shap):
            features = json.loads(dec.features_json)
            atype, areason = anomaly_mod.classify(
                features, dec.outcome, shap_flat,
                feature_names, use_case, means, stds,
            )
            if atype:
                dec.anomaly_type = atype
                dec.anomaly_reason = areason
                dec.is_anomaly = 1
                anomaly_count += 1
        session.flush()

        # Drift: compare this batch to previous completed job for same model
        drift_detected, drift_stat = _compute_drift(session, job, all_shap)

        # Batch-level narrative
        anomaly_breakdown = _anomaly_breakdown(decisions)
        summary = generate_narrative({
            "type": "audit_summary",
            "org": job.org_id,
            "model": model_rec.model_name,
            "use_case": use_case,
            "total_decisions": len(decisions),
            "anomaly_count": anomaly_count,
            "anomaly_breakdown": anomaly_breakdown,
            "drift_detected": bool(drift_detected),
            "drift_statistic": drift_stat,
        })

        job.status = "complete"
        job.total_records = len(decisions)
        job.anomaly_count = anomaly_count
        job.drift_detected = int(drift_detected)
        job.drift_statistic = drift_stat
        job.summary_narrative = summary
        job.completed_at = datetime.utcnow()
        session.commit()

        # Collect webhook data while session is still open, fire after close.
        org = session.get(Organisation, job.org_id)
        if org and org.webhook_url:
            _webhook_url = org.webhook_url
            _webhook_org_id = job.org_id
            _webhook_high = [
                {
                    "decision_id": d.id,
                    "external_ref": d.external_ref,
                    "anomaly_type": d.anomaly_type,
                    "anomaly_reason": d.anomaly_reason,
                }
                for d in decisions if d.anomaly_type in _HIGH_SEVERITY
            ]

    except Exception:
        session.rollback()
        job = session.get(AuditJob, job_id)
        if job:
            job.status = "failed"
            session.commit()
        raise
    finally:
        session.close()  # DB transaction fully closed before any outbound HTTP

    # Fire webhooks strictly after session is closed — no transaction isolation risk
    if _webhook_url and _webhook_high:
        _fire_webhooks(_webhook_url, _webhook_org_id, job_id, _webhook_high)


def _fit_proxy_model(X: np.ndarray, decisions: List[AuditedDecision]) -> RandomForestClassifier:
    """Fit a tiny RF on the submitted batch to approximate feature importances via SHAP."""
    outcomes = np.asarray(
        [1 if d.outcome not in ("REJECTED", "FLAGGED") else 0 for d in decisions]
    )
    # Need at least two classes to fit
    if len(set(outcomes.tolist())) < 2:
        outcomes[0] = 1 - outcomes[0]
    rf = RandomForestClassifier(n_estimators=20, max_depth=4, random_state=42)
    rf.fit(X, outcomes)
    return rf


def _compute_drift(session, job: AuditJob, current_shap: List[List[float]]):
    """Compare current batch SHAP distribution to the previous completed job for same model."""
    prev = (
        session.query(AuditJob)
        .filter(
            AuditJob.model_id == job.model_id,
            AuditJob.status == "complete",
            AuditJob.id != job.id,
        )
        .order_by(AuditJob.completed_at.desc())
        .first()
    )
    if prev is None:
        return False, 0.0

    prev_shap_flat = []
    for dec in session.query(AuditedDecision).filter_by(job_id=prev.id).all():
        if dec.shap_values:
            prev_shap_flat.extend(json.loads(dec.shap_values))

    current_flat = [v for row in current_shap for v in row]
    if not prev_shap_flat or not current_flat:
        return False, 0.0

    result = compute_drift(current_flat, prev_shap_flat)
    return result["drift_detected"], round(result["statistic"], 4)


def _anomaly_breakdown(decisions: List[AuditedDecision]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for d in decisions:
        if d.anomaly_type:
            counts[d.anomaly_type] = counts.get(d.anomaly_type, 0) + 1
    return counts


def _fire_webhooks(
    webhook_url: str,
    org_id: str,
    job_id: int,
    high_severity: List[dict],
) -> None:
    """POST anomaly alert to org webhook. Called after DB session is fully closed."""
    payload = {
        "event": "anomalies_detected",
        "org_id": org_id,
        "job_id": job_id,
        "high_severity_count": len(high_severity),
        "anomalies": high_severity,
    }
    try:
        http_requests.post(webhook_url, json=payload, timeout=5)
    except Exception:
        pass
