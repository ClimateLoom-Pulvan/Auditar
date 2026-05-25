"""Why-did-my-AI-fail investigation endpoints."""

import json
from typing import Any, Dict, List, Optional

from api.deps import verify_api_key
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from narrative.generator import generate_narrative
from storage.models import get_session
from storage.tenant_models import AuditedDecision, AuditJob, RegisteredModel

router = APIRouter(prefix="/orgs", tags=["investigate"])


class SHAPDriver(BaseModel):
    feature: str
    shap_impact: float
    direction: str          # push_approve | push_reject


class InvestigationReport(BaseModel):
    decision_id: int
    external_ref: Optional[str]
    org_id: str
    model_name: str
    use_case: str
    outcome: str
    probability: Optional[float]
    anomaly_type: Optional[str]
    anomaly_reason: Optional[str]
    shap_drivers: List[SHAPDriver]
    shap_expected_value: Optional[float]
    drift_context: Dict[str, Any]
    root_cause_narrative: str


@router.get("/{org_id}/investigate/{decision_id}", response_model=InvestigationReport)
def investigate_decision(org_id: str, decision_id: int, _: None = Depends(verify_api_key)) -> InvestigationReport:
    session = get_session()
    try:
        dec = session.get(AuditedDecision, decision_id)
        if not dec or dec.org_id != org_id:
            raise HTTPException(status_code=404, detail="Decision not found")
        if not dec.shap_values:
            raise HTTPException(status_code=400, detail="Audit not yet run for this decision")

        job = session.get(AuditJob, dec.job_id)
        model_rec = session.get(RegisteredModel, dec.model_id)
        feature_names = json.loads(model_rec.feature_names)
        shap_vals = json.loads(dec.shap_values)

        drivers = _top_drivers(feature_names, shap_vals)

        # Return cached narrative if already generated
        if dec.investigation_narrative:
            narrative = dec.investigation_narrative
        else:
            narrative = _build_narrative(dec, model_rec, drivers, job)
            dec.investigation_narrative = narrative
            session.commit()

        return InvestigationReport(
            decision_id=dec.id,
            external_ref=dec.external_ref,
            org_id=dec.org_id,
            model_name=model_rec.model_name,
            use_case=model_rec.use_case,
            outcome=dec.outcome,
            probability=dec.probability,
            anomaly_type=dec.anomaly_type,
            anomaly_reason=dec.anomaly_reason,
            shap_drivers=drivers,
            shap_expected_value=dec.shap_expected,
            drift_context={
                "drift_detected": bool(job.drift_detected) if job.drift_detected is not None else False,
                "drift_statistic": job.drift_statistic,
            },
            root_cause_narrative=narrative,
        )
    finally:
        session.close()


@router.get("/{org_id}/investigate/batch/{job_id}")
def investigate_batch(org_id: str, job_id: int, _: None = Depends(verify_api_key)) -> dict:
    session = get_session()
    try:
        job = session.get(AuditJob, job_id)
        if not job or job.org_id != org_id:
            raise HTTPException(status_code=404, detail="Job not found")

        anomalies = (
            session.query(AuditedDecision)
            .filter_by(job_id=job_id, is_anomaly=1)
            .all()
        )
        model_rec = session.get(RegisteredModel, job.model_id)
        feature_names = json.loads(model_rec.feature_names)

        by_type: Dict[str, List[dict]] = {}
        for d in anomalies:
            shap_vals = json.loads(d.shap_values) if d.shap_values else []
            drivers = _top_drivers(feature_names, shap_vals)
            entry = {
                "decision_id": d.id,
                "external_ref": d.external_ref,
                "outcome": d.outcome,
                "anomaly_reason": d.anomaly_reason,
                "top_driver": drivers[0].feature if drivers else None,
            }
            bucket = d.anomaly_type or "unknown"
            by_type.setdefault(bucket, []).append(entry)

        return {
            "job_id": job_id,
            "org_id": org_id,
            "model": model_rec.model_name,
            "total_anomalies": job.anomaly_count,
            "drift_detected": bool(job.drift_detected),
            "drift_statistic": job.drift_statistic,
            "summary_narrative": job.summary_narrative,
            "anomalies_by_type": by_type,
        }
    finally:
        session.close()


# --- helpers ---

def _top_drivers(feature_names: List[str], shap_vals: List[float]) -> List[SHAPDriver]:
    pairs = sorted(
        zip(feature_names, shap_vals),
        key=lambda x: abs(x[1]),
        reverse=True,
    )
    return [
        SHAPDriver(
            feature=name,
            shap_impact=round(val, 4),
            direction="push_approve" if val > 0 else "push_reject",
        )
        for name, val in pairs[:5]
    ]


def _build_narrative(
    dec: AuditedDecision,
    model_rec: RegisteredModel,
    drivers: List[SHAPDriver],
    job: AuditJob,
) -> str:
    return generate_narrative({
        "type": "decision_investigation",
        "model": model_rec.model_name,
        "use_case": model_rec.use_case,
        "outcome": dec.outcome,
        "probability": dec.probability,
        "anomaly_type": dec.anomaly_type,
        "anomaly_reason": dec.anomaly_reason,
        "top_shap_drivers": [
            {"feature": d.feature, "impact": d.shap_impact, "direction": d.direction}
            for d in drivers
        ],
        "shap_base_value": dec.shap_expected,
        "drift_detected": bool(job.drift_detected),
    })
