"""Org and model registration endpoints."""

import json

from api.deps import verify_api_key
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from storage.models import get_session
from storage.tenant_models import AuditJob, Organisation, RegisteredModel

router = APIRouter(prefix="/orgs", tags=["orgs"])


# --- request / response models ---

class OrgCreate(BaseModel):
    name: str
    org_type: str           # platform | bank | nbfc
    contact_email: Optional[str] = None
    webhook_url: Optional[str] = None


class OrgResponse(BaseModel):
    org_id: str
    name: str
    org_type: str
    api_key: str


class ModelCreate(BaseModel):
    model_name: str
    model_version: str = "1.0"
    use_case: str           # loan | fraud | collections
    feature_names: List[str]
    description: Optional[str] = None


class ModelResponse(BaseModel):
    model_id: int
    model_name: str
    model_version: str
    use_case: str
    feature_names: List[str]


# --- endpoints ---

@router.post("", response_model=OrgResponse, status_code=201)
def register_org(body: OrgCreate) -> OrgResponse:
    session = get_session()
    try:
        org = Organisation(
            name=body.name,
            org_type=body.org_type,
            contact_email=body.contact_email,
            webhook_url=body.webhook_url,
        )
        session.add(org)
        session.commit()
        session.refresh(org)
        return OrgResponse(
            org_id=org.id,
            name=org.name,
            org_type=org.org_type,
            api_key=org.api_key,
        )
    finally:
        session.close()


@router.get("/{org_id}", response_model=dict)
def get_org(org_id: str, _: None = Depends(verify_api_key)) -> dict:
    session = get_session()
    try:
        org = session.get(Organisation, org_id)
        if not org:
            raise HTTPException(status_code=404, detail="Org not found")
        models = session.query(RegisteredModel).filter_by(org_id=org_id).all()
        return {
            "org_id": org.id,
            "name": org.name,
            "org_type": org.org_type,
            "models": [
                {"model_id": m.id, "model_name": m.model_name,
                 "use_case": m.use_case, "version": m.model_version}
                for m in models
            ],
        }
    finally:
        session.close()


@router.post("/{org_id}/models", response_model=ModelResponse, status_code=201)
def register_model(org_id: str, body: ModelCreate, _: None = Depends(verify_api_key)) -> ModelResponse:
    session = get_session()
    try:
        if not session.get(Organisation, org_id):
            raise HTTPException(status_code=404, detail="Org not found")
        rec = RegisteredModel(
            org_id=org_id,
            model_name=body.model_name,
            model_version=body.model_version,
            use_case=body.use_case,
            feature_names=json.dumps(body.feature_names),
            description=body.description,
        )
        session.add(rec)
        session.commit()
        session.refresh(rec)
        return ModelResponse(
            model_id=rec.id,
            model_name=rec.model_name,
            model_version=rec.model_version,
            use_case=rec.use_case,
            feature_names=body.feature_names,
        )
    finally:
        session.close()


@router.get("/{org_id}/models", response_model=List[ModelResponse])
def list_models(org_id: str, _: None = Depends(verify_api_key)) -> List[ModelResponse]:
    session = get_session()
    try:
        if not session.get(Organisation, org_id):
            raise HTTPException(status_code=404, detail="Org not found")
        recs = session.query(RegisteredModel).filter_by(org_id=org_id).all()
        return [
            ModelResponse(
                model_id=r.id,
                model_name=r.model_name,
                model_version=r.model_version,
                use_case=r.use_case,
                feature_names=json.loads(r.feature_names),
            )
            for r in recs
        ]
    finally:
        session.close()


@router.get("/{org_id}/dashboard")
def get_dashboard(org_id: str, _: None = Depends(verify_api_key)) -> dict:
    session = get_session()
    try:
        org = session.get(Organisation, org_id)
        if not org:
            raise HTTPException(status_code=404, detail="Org not found")
        jobs = (
            session.query(AuditJob)
            .filter_by(org_id=org_id)
            .order_by(AuditJob.submitted_at.desc())
            .all()
        )
        total_decisions = sum(j.total_records or 0 for j in jobs)
        total_anomalies = sum(j.anomaly_count or 0 for j in jobs)
        return {
            "org_id": org_id,
            "name": org.name,
            "total_jobs": len(jobs),
            "total_decisions_audited": total_decisions,
            "total_anomalies": total_anomalies,
            "anomaly_rate": round(total_anomalies / total_decisions * 100, 1) if total_decisions else 0,
            "recent_jobs": [
                {
                    "job_id": j.id,
                    "status": j.status,
                    "total_records": j.total_records,
                    "anomaly_count": j.anomaly_count,
                    "drift_detected": bool(j.drift_detected),
                    "submitted_at": j.submitted_at.isoformat() if j.submitted_at else None,
                }
                for j in jobs[:5]
            ],
        }
    finally:
        session.close()
