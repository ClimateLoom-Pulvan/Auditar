"""FastAPI application for Pulvan Auditar."""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from api.routes.audit import router as audit_router
from api.routes.investigate import router as investigate_router
from api.routes.orgs import router as orgs_router
from api.routes.reports import router as reports_router
from core.tracer import Tracer
from demo.mock_model import credit_model
from narrative.generator import generate_narrative
from storage.models import CreditDecision, get_session, init_db

app = FastAPI(title="Pulvan Auditar API", version="0.1.0")
app.include_router(reports_router)
app.include_router(orgs_router)
app.include_router(audit_router)
app.include_router(investigate_router)
init_db()


class CreditRequest(BaseModel):
    applicant_name: str = Field(..., example="Harsh K")
    income: float = Field(..., gt=0, example=75000)
    credit_score: int = Field(..., ge=300, le=850, example=680)
    age: int = Field(..., ge=18, le=100, example=35)
    existing_debt: float = Field(..., ge=0, example=12000)


class CreditResponse(BaseModel):
    applicant_name: str
    approved: bool
    probability: float
    explanation: str
    trace: dict


_FRONTEND = Path(__file__).parent.parent / "frontend"


@app.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    return FileResponse(str(_FRONTEND / "index.html"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "pulvan-auditar"}


@app.post("/predict", response_model=CreditResponse)
def predict(request: CreditRequest) -> CreditResponse:
    """Predict credit approval, store the decision, and return a narrative explanation."""
    tracer = Tracer()

    @tracer.trace
    def run_prediction() -> float:
        return float(credit_model.predict_proba([
            request.income,
            request.credit_score,
            request.age,
            request.existing_debt,
        ])[0][1])

    probability = run_prediction()
    approved = probability >= 0.5

    @tracer.trace
    def run_narrative() -> str:
        return generate_narrative({
            "applicant_name": request.applicant_name,
            "income": request.income,
            "credit_score": request.credit_score,
            "age": request.age,
            "existing_debt": request.existing_debt,
            "approved": approved,
            "probability": round(probability, 3),
        })

    try:
        explanation = run_narrative()
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error))

    session = get_session()
    try:
        session.add(CreditDecision(
            applicant_name=request.applicant_name,
            income=request.income,
            credit_score=request.credit_score,
            age=request.age,
            existing_debt=request.existing_debt,
            approved=int(approved),
            probability=probability,
            explanation=explanation,
        ))
        session.commit()
    finally:
        session.close()

    return CreditResponse(
        applicant_name=request.applicant_name,
        approved=approved,
        probability=probability,
        explanation=explanation,
        trace={"entries": tracer.get_records()},
    )
