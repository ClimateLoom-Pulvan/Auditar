"""Audit batch submission, status, and export endpoints."""

import csv as csv_mod
import io
import json
from datetime import date, datetime, time as dt_time
from typing import Any, Dict, List, Optional

from api.deps import verify_api_key
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from core.audit_runner import run_audit
from storage.models import get_session
from storage.tenant_models import AuditJob, AuditedDecision, Organisation, RegisteredModel

FREE_TIER_DAILY_LIMIT = 2

router = APIRouter(prefix="/orgs", tags=["audit"])


# --- request / response models ---

class DecisionInput(BaseModel):
    external_ref: Optional[str] = None
    features: Dict[str, float]
    outcome: str
    probability: Optional[float] = None


class AuditSubmit(BaseModel):
    model_id: int
    decisions: List[DecisionInput]


class AuditStatusResponse(BaseModel):
    job_id: int
    status: str
    total_records: Optional[int]
    anomaly_count: Optional[int]
    drift_detected: Optional[bool]
    drift_statistic: Optional[float]
    summary_narrative: Optional[str]
    anomalies: List[Dict[str, Any]]


# --- endpoints ---

@router.post("/{org_id}/audit", status_code=202)
def submit_audit(org_id: str, body: AuditSubmit, background_tasks: BackgroundTasks, _: None = Depends(verify_api_key)) -> dict:
    session = get_session()
    try:
        if not session.get(Organisation, org_id):
            raise HTTPException(status_code=404, detail="Org not found")
        model_rec = session.get(RegisteredModel, body.model_id)
        if not model_rec or model_rec.org_id != org_id:
            raise HTTPException(status_code=404, detail="Model not found for this org")
        if not body.decisions:
            raise HTTPException(status_code=400, detail="decisions list cannot be empty")

        today_start = datetime.combine(date.today(), dt_time.min)
        today_count = (
            session.query(AuditJob)
            .filter(AuditJob.org_id == org_id, AuditJob.submitted_at >= today_start)
            .count()
        )
        if today_count >= FREE_TIER_DAILY_LIMIT:
            raise HTTPException(
                status_code=429,
                detail="Too Many Audits Requested. Upgrade to Enterprise Plan.",
            )

        job = AuditJob(org_id=org_id, model_id=body.model_id)
        session.add(job)
        session.flush()

        for d in body.decisions:
            session.add(AuditedDecision(
                job_id=job.id,
                org_id=org_id,
                model_id=body.model_id,
                external_ref=d.external_ref,
                features_json=json.dumps(d.features),
                outcome=d.outcome,
                probability=d.probability,
            ))
        session.commit()
        job_id = job.id
    finally:
        session.close()

    background_tasks.add_task(run_audit, job_id)
    return {"job_id": job_id, "status": "running"}


@router.get("/{org_id}/audit/{job_id}", response_model=AuditStatusResponse)
def get_audit_status(org_id: str, job_id: int, _: None = Depends(verify_api_key)) -> AuditStatusResponse:
    session = get_session()
    try:
        job = session.get(AuditJob, job_id)
        if not job or job.org_id != org_id:
            raise HTTPException(status_code=404, detail="Job not found")

        anomalies = [
            {
                "decision_id": d.id,
                "external_ref": d.external_ref,
                "outcome": d.outcome,
                "anomaly_type": d.anomaly_type,
                "anomaly_reason": d.anomaly_reason,
            }
            for d in session.query(AuditedDecision)
            .filter_by(job_id=job_id, is_anomaly=1)
            .all()
        ]

        return AuditStatusResponse(
            job_id=job.id,
            status=job.status,
            total_records=job.total_records,
            anomaly_count=job.anomaly_count,
            drift_detected=bool(job.drift_detected) if job.drift_detected is not None else None,
            drift_statistic=job.drift_statistic,
            summary_narrative=job.summary_narrative,
            anomalies=anomalies,
        )
    finally:
        session.close()


@router.get("/{org_id}/audit/{job_id}/export")
def export_audit(org_id: str, job_id: int, format: str = "jsonl", _: None = Depends(verify_api_key)):
    """Export all audited decisions for a job as JSONL (default) or CSV."""
    session = get_session()
    try:
        job = session.get(AuditJob, job_id)
        if not job or job.org_id != org_id:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status != "complete":
            raise HTTPException(status_code=400, detail="Audit not yet complete")
        decisions = session.query(AuditedDecision).filter_by(job_id=job_id).all()
        rows = [_decision_to_dict(d) for d in decisions]
    finally:
        session.close()

    if format == "csv":
        return _stream_csv(rows, job_id)
    return _stream_jsonl(rows, job_id)


def _decision_to_dict(d: AuditedDecision) -> dict:
    return {
        "decision_id": d.id,
        "job_id": d.job_id,
        "external_ref": d.external_ref,
        "outcome": d.outcome,
        "probability": d.probability,
        "is_anomaly": bool(d.is_anomaly),
        "anomaly_type": d.anomaly_type,
        "anomaly_reason": d.anomaly_reason,
        "shap_expected": d.shap_expected,
        "features": json.loads(d.features_json) if d.features_json else {},
        "shap_values": json.loads(d.shap_values) if d.shap_values else [],
        "submitted_at": d.submitted_at.isoformat() if d.submitted_at else None,
    }


def _stream_jsonl(rows: list, job_id: int) -> StreamingResponse:
    def generate():
        for row in rows:
            yield json.dumps(row) + "\n"
    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="audit_{job_id}.jsonl"'},
    )


def _stream_csv(rows: list, job_id: int) -> StreamingResponse:
    columns = ["decision_id","job_id","external_ref","outcome","probability",
               "is_anomaly","anomaly_type","anomaly_reason","shap_expected","submitted_at"]

    def generate():
        buf = io.StringIO()
        w = csv_mod.writer(buf)
        w.writerow(columns)
        yield buf.getvalue()
        for row in rows:
            buf = io.StringIO()
            w = csv_mod.writer(buf)
            w.writerow([row.get(c, "") for c in columns])
            yield buf.getvalue()

    return StreamingResponse(
        generate(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="audit_{job_id}.csv"'},
    )
