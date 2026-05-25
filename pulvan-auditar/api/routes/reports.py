"""Report generation routes for Pulvan Auditar."""

from fastapi import APIRouter, HTTPException, Response
from fpdf import FPDF
import numpy as np

from core.explainer import create_tree_explainer, explain_instance
from demo.mock_model import credit_model
from storage.models import CreditDecision, get_session

router = APIRouter(prefix="/report", tags=["reports"])



def _format_shap_drivers(feature_names, shap_values):
    """Return SHAP drivers sorted by absolute impact."""
    flattened = np.asarray(shap_values).reshape(-1)
    drivers = [
        (name, float(value)) for name, value in zip(feature_names, flattened.tolist())
    ]
    return sorted(drivers, key=lambda item: abs(item[1]), reverse=True)


def _render_pdf(decision: CreditDecision, drivers, expected_value: float) -> bytes:
    """Render a PDF report containing decision details and SHAP drivers."""
    pdf = FPDF()
    pdf.add_page()
    w = pdf.epw  # effective page width

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(w, 12, "Pulvan Auditar Decision Report", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_font("Helvetica", "", 11)
    for line in [
        f"Decision ID: {decision.id}",
        f"Applicant:   {decision.applicant_name}",
        f"Approved:    {'Yes' if decision.approved else 'No'}",
        f"Probability: {decision.probability:.3f}",
        f"SHAP base value: {expected_value:.4f}",
    ]:
        pdf.cell(w, 7, line, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(w, 8, "Decision Explanation", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(w, 6, decision.explanation or "No explanation available.")
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(w, 8, "Top SHAP Feature Drivers", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for feature_name, shap_weight in drivers[:5]:
        direction = "pushes APPROVE" if shap_weight > 0 else "pushes REJECT"
        pdf.cell(w, 7, f"  {feature_name}: {shap_weight:+.4f}  ({direction})",
                 new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())


@router.get("/{decision_id}")
def get_decision_report(decision_id: int) -> Response:
    """Generate a PDF report for the provided decision ID."""
    session = get_session()
    try:
        decision = session.get(CreditDecision, decision_id)
        if decision is None:
            raise HTTPException(status_code=404, detail="Decision not found.")

        feature_vector = np.asarray(
            [
                decision.income,
                decision.credit_score,
                decision.age,
                decision.existing_debt,
            ],
            dtype=float,
        )
        explainer = create_tree_explainer(credit_model._model)
        shap_values, expected_value = explain_instance(explainer, feature_vector)
        drivers = _format_shap_drivers(credit_model.feature_names, shap_values)
        pdf_bytes = _render_pdf(decision, drivers, float(expected_value))
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename=decision-{decision_id}-report.pdf"
            },
        )
    finally:
        session.close()
