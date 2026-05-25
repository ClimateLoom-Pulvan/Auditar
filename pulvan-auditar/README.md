# Pulvan Auditar

**Know exactly why your AI went wrong.**

Pulvan audits AI decisions for banks and fintechs — SHAP explainability, anomaly detection, and compliance-ready narratives. Plug in your model's outputs. Get answers in minutes.

> "Your AI made 1,000 decisions today. Pulvan tells you which ones were wrong and exactly why — before the regulator does."

---

## What it does

| Capability | How |
|---|---|
| **Anomaly detection** | Classifies each decision: false positive, policy violation, geographic bias, outlier driver |
| **SHAP root causes** | Shows exactly which features pushed each AI decision — and by how much |
| **Drift detection** | KS-test against previous batch; flags when model behaviour has shifted |
| **Compliance narratives** | Claude-powered plain-English explanation for every anomaly |
| **Web UI** | 3-screen interface — submit a batch, see results, investigate any decision |

---

## Why it matters

1. **False positives** — every fraud flag on a legitimate customer is a complaint, chargeback, or lost user
2. **Regulatory pressure** — RBI's explainability guidelines require AI decisions to be auditable
3. **Silent drift** — models degrade quietly; you only find out when the P&L moves

---

## Quickstart

```bash
# Install
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Configure (optional — works offline without keys)
cp .env.example .env  # add ANTHROPIC_API_KEY or AZURE_ANTHROPIC_* credentials

# Run the server
uvicorn api.main:app --reload

# Open the UI
open http://localhost:8000
```

Hit **Run Razorpay Demo** in the UI — it runs a full FraudShield audit in ~10 seconds.

---

## Run the CLI demo

```bash
python demo/demo_flow.py
```

Walks through: org registration → FraudShield model → 12-transaction audit → anomaly investigation. No browser required.

---

## API overview

```
POST /orgs                                    Register an org → returns api_key
POST /orgs/{org_id}/models                    Register an AI model
POST /orgs/{org_id}/audit                     Submit a batch for audit
GET  /orgs/{org_id}/audit/{job_id}            Results: anomaly list + drift + narrative
GET  /orgs/{org_id}/investigate/{decision_id} Deep-dive: SHAP drivers + root cause
GET  /orgs/{org_id}/dashboard                 Aggregate stats across all jobs

# Legacy credit decision endpoint (single prediction)
POST /predict
GET  /decisions/{id}/report                   PDF report
```

All `/orgs/{org_id}/*` routes require `X-API-Key: <your_key>` header.

Interactive docs: `http://localhost:8000/docs`

---

## What the audit finds

```
Input:  12 FraudShield decisions (4 fraud, 4 legit, 4 false positives)

Output:
  8 anomalies detected (67%)
  4 × false_positive   — flagged despite location + device match
  4 × (genuine fraud)  — correctly flagged, no anomaly

Investigation of txn-fp01:
  transaction_amount  ████████░░  +0.42 ▲ flag
  merchant_category   ██████░░░░  +0.31 ▲ flag
  location_match      ░░░░░█████  -0.19 ▼ approve
  device_match        ░░░░░████   -0.17 ▼ approve

  Root cause: "Transaction was flagged despite both identity signals matching.
  Amount and merchant category overwhelmed the identity confidence. Drift
  detected (KS=0.18) suggests feature weights have shifted since baseline."
```

---

## Decision input format

```json
{
  "model_id": 1,
  "decisions": [
    {
      "external_ref": "txn-001",
      "outcome": "FLAGGED",
      "probability": 0.87,
      "features": {
        "transaction_amount": 45000,
        "merchant_category": 3,
        "location_match": 0,
        "device_match": 1
      }
    }
  ]
}
```

---

## Stack

- **API**: FastAPI + SQLAlchemy (SQLite / Postgres)
- **Explainability**: SHAP TreeExplainer (fast) with KernelExplainer fallback
- **Drift**: KS-test, DB-backed baseline per (org, model) pair
- **Narratives**: Claude (Anthropic API / Azure-hosted / rule-based offline fallback)
- **UI**: Single-file HTML, no build step

---

## Interested in running this on your model?

Send 500 decisions your model made last month — just feature values and outcomes, no PII needed. We'll run the audit and share what we find. Free, takes 10 minutes.

Reach out: kritika.dagur@razorpay.com
