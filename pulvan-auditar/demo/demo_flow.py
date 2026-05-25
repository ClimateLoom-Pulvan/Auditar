"""
Pulvan Auditar — end-to-end demo script.

Run:
    python demo/demo_flow.py                        # default: Bajaj Finance
    python demo/demo_flow.py --company razorpay     # Razorpay FraudShield

Starts the API server, walks through a complete AI decision audit,
then shuts down cleanly.
"""

import argparse
import subprocess
import sys
import time

import requests

BASE = "http://127.0.0.1:8000"
W = 72


# ── formatting helpers ─────────────────────────────────────────────────────────

def header(title: str) -> None:
    print(f"\n{'━' * W}")
    print(f"  {title}")
    print(f"{'━' * W}")


def step(n: int, text: str) -> None:
    print(f"\n  [{n}]  {text}")
    print(f"  {'─' * (W - 6)}")


def kv(label: str, value) -> None:
    print(f"       {label:<28} {value}")


def anomaly_row(a: dict) -> None:
    ref = a['external_ref']
    atype = a['anomaly_type']
    reason = a['anomaly_reason'][:38]
    print(f"       {ref:<14}  {atype:<20}  {reason}…")


def shap_bar(name: str, impact: float, direction: str) -> None:
    bar_len = min(int(abs(impact) * 120), 28)
    bar = ("█" * bar_len) if impact > 0 else ("░" * bar_len)
    arrow = "▲ approve" if direction == "push_approve" else "▼ reject "
    print(f"       {name:<26}  {impact:+.4f}  {arrow}  {bar}")


def section(title: str) -> None:
    print(f"\n       ── {title}")


# ── demo presets ───────────────────────────────────────────────────────────────
#
# Each preset simulates a real-world AI decisioning scenario.
# Features, amounts, and outcomes are calibrated to match what these
# organisations actually use in production.

PRESETS: dict = {

    # ── Bajaj Finance: Personal Loan Approval ──────────────────────────────
    # India's largest NBFC. Primary AI use case: real-time loan decisioning
    # on bureau score (CIBIL), FOIR, income, employment type, DPD history.
    #
    # Anomaly class: "false rejections" — strong CIBIL profile (720+) denied,
    # likely due to model miscalibration on city_tier encoding.
    "bajaj_finance": {
        "label": "Bajaj Finance · LoanScore v2.1 · Personal Loan Approval",
        "first_anomaly_ref": "appln-fp01",
        "org": {
            "name": "Bajaj Finance",
            "org_type": "nbfc",
            "contact_email": "ml-risk@bajajfinance.in",
        },
        "model": {
            "model_name": "LoanScore",
            "model_version": "2.1",
            "use_case": "loan",
            "feature_names": [
                "bureau_score",         # CIBIL score (300–900)
                "foir",                 # Fixed Obligation-to-Income Ratio (0.0–1.0)
                "monthly_income",       # gross monthly income in INR
                "loan_amount",          # requested loan amount in INR
                "employment_type",      # 0=self-employed, 1=salaried, 2=professional
                "dpd_30_count",         # Days Past Due instances in last 30 days (0–3)
                "existing_loan_count",  # active EMIs / loans
                "city_tier",            # 1=metro, 2=tier-2, 3=tier-3
            ],
            "description": "Bajaj Finance real-time personal loan approval model",
        },
        # 12 applications: 4 genuine rejections, 4 legitimate approvals, 4 false rejections
        # False rejections = CIBIL 720+ AND foir < 0.45 AND dpd=0 but outcome=REJECTED
        "decisions": [
            # ── genuine rejections (correctly denied — bad credit) ──
            {"external_ref": "appln-r01", "outcome": "REJECTED", "probability": 0.92,
             "features": {"bureau_score": 520, "foir": 0.72, "monthly_income": 18000, "loan_amount": 500000,
                          "employment_type": 1, "dpd_30_count": 2, "existing_loan_count": 3, "city_tier": 3}},
            {"external_ref": "appln-r02", "outcome": "REJECTED", "probability": 0.88,
             "features": {"bureau_score": 490, "foir": 0.68, "monthly_income": 22000, "loan_amount": 750000,
                          "employment_type": 0, "dpd_30_count": 3, "existing_loan_count": 4, "city_tier": 2}},
            {"external_ref": "appln-r03", "outcome": "REJECTED", "probability": 0.81,
             "features": {"bureau_score": 545, "foir": 0.61, "monthly_income": 25000, "loan_amount": 300000,
                          "employment_type": 1, "dpd_30_count": 1, "existing_loan_count": 3, "city_tier": 3}},
            {"external_ref": "appln-r04", "outcome": "REJECTED", "probability": 0.76,
             "features": {"bureau_score": 580, "foir": 0.74, "monthly_income": 30000, "loan_amount": 400000,
                          "employment_type": 0, "dpd_30_count": 2, "existing_loan_count": 5, "city_tier": 2}},
            # ── legitimate approvals (correctly approved — strong profile) ──
            {"external_ref": "appln-a01", "outcome": "APPROVED", "probability": 0.05,
             "features": {"bureau_score": 780, "foir": 0.28, "monthly_income": 85000, "loan_amount": 300000,
                          "employment_type": 1, "dpd_30_count": 0, "existing_loan_count": 1, "city_tier": 1}},
            {"external_ref": "appln-a02", "outcome": "APPROVED", "probability": 0.04,
             "features": {"bureau_score": 815, "foir": 0.22, "monthly_income": 120000, "loan_amount": 500000,
                          "employment_type": 1, "dpd_30_count": 0, "existing_loan_count": 0, "city_tier": 1}},
            {"external_ref": "appln-a03", "outcome": "APPROVED", "probability": 0.08,
             "features": {"bureau_score": 755, "foir": 0.35, "monthly_income": 65000, "loan_amount": 200000,
                          "employment_type": 1, "dpd_30_count": 0, "existing_loan_count": 2, "city_tier": 1}},
            {"external_ref": "appln-a04", "outcome": "APPROVED", "probability": 0.07,
             "features": {"bureau_score": 770, "foir": 0.31, "monthly_income": 95000, "loan_amount": 400000,
                          "employment_type": 2, "dpd_30_count": 0, "existing_loan_count": 1, "city_tier": 1}},
            # ── false rejections (anomalies: strong CIBIL + clean DPD, still rejected) ──
            {"external_ref": "appln-fp01", "outcome": "REJECTED", "probability": 0.79,
             "features": {"bureau_score": 740, "foir": 0.38, "monthly_income": 55000, "loan_amount": 250000,
                          "employment_type": 1, "dpd_30_count": 0, "existing_loan_count": 1, "city_tier": 2}},
            {"external_ref": "appln-fp02", "outcome": "REJECTED", "probability": 0.73,
             "features": {"bureau_score": 722, "foir": 0.42, "monthly_income": 48000, "loan_amount": 200000,
                          "employment_type": 1, "dpd_30_count": 0, "existing_loan_count": 2, "city_tier": 2}},
            {"external_ref": "appln-fp03", "outcome": "REJECTED", "probability": 0.68,
             "features": {"bureau_score": 762, "foir": 0.33, "monthly_income": 72000, "loan_amount": 350000,
                          "employment_type": 2, "dpd_30_count": 0, "existing_loan_count": 1, "city_tier": 3}},
            {"external_ref": "appln-fp04", "outcome": "REJECTED", "probability": 0.71,
             "features": {"bureau_score": 738, "foir": 0.40, "monthly_income": 60000, "loan_amount": 280000,
                          "employment_type": 1, "dpd_30_count": 0, "existing_loan_count": 2, "city_tier": 2}},
        ],
    },

    # ── Razorpay: FraudShield v3.0 ─────────────────────────────────────────
    "razorpay": {
        "label": "Razorpay · FraudShield v3.0 · Real-time Fraud Detection",
        "first_anomaly_ref": "txn-fp01",
        "org": {
            "name": "Razorpay",
            "org_type": "platform",
            "contact_email": "ml-platform@razorpay.com",
        },
        "model": {
            "model_name": "FraudShield",
            "model_version": "3.0",
            "use_case": "fraud",
            "feature_names": [
                "transaction_amount", "merchant_category",
                "transactions_last_hour", "location_match",
                "device_match", "time_of_day",
            ],
            "description": "Razorpay real-time fraud detection model",
        },
        "decisions": [
            {"external_ref": "txn-f01",  "outcome": "FLAGGED",    "probability": 0.97,
             "features": {"transaction_amount": 480000, "merchant_category": 4, "transactions_last_hour": 14, "location_match": 0, "device_match": 0, "time_of_day": 3}},
            {"external_ref": "txn-f02",  "outcome": "FLAGGED",    "probability": 0.91,
             "features": {"transaction_amount": 310000, "merchant_category": 4, "transactions_last_hour": 12, "location_match": 0, "device_match": 0, "time_of_day": 2}},
            {"external_ref": "txn-f03",  "outcome": "FLAGGED",    "probability": 0.85,
             "features": {"transaction_amount": 95000,  "merchant_category": 3, "transactions_last_hour": 11, "location_match": 0, "device_match": 1, "time_of_day": 23}},
            {"external_ref": "txn-f04",  "outcome": "FLAGGED",    "probability": 0.78,
             "features": {"transaction_amount": 72000,  "merchant_category": 2, "transactions_last_hour": 9,  "location_match": 1, "device_match": 0, "time_of_day": 21}},
            {"external_ref": "txn-l01",  "outcome": "LEGITIMATE", "probability": 0.06,
             "features": {"transaction_amount": 320,    "merchant_category": 0, "transactions_last_hour": 1,  "location_match": 1, "device_match": 1, "time_of_day": 10}},
            {"external_ref": "txn-l02",  "outcome": "LEGITIMATE", "probability": 0.04,
             "features": {"transaction_amount": 1800,   "merchant_category": 1, "transactions_last_hour": 2,  "location_match": 1, "device_match": 1, "time_of_day": 14}},
            {"external_ref": "txn-l03",  "outcome": "LEGITIMATE", "probability": 0.11,
             "features": {"transaction_amount": 5400,   "merchant_category": 0, "transactions_last_hour": 3,  "location_match": 1, "device_match": 1, "time_of_day": 12}},
            {"external_ref": "txn-l04",  "outcome": "LEGITIMATE", "probability": 0.09,
             "features": {"transaction_amount": 890,    "merchant_category": 1, "transactions_last_hour": 1,  "location_match": 1, "device_match": 1, "time_of_day": 9}},
            {"external_ref": "txn-fp01", "outcome": "FLAGGED",    "probability": 0.81,
             "features": {"transaction_amount": 8200,   "merchant_category": 2, "transactions_last_hour": 3,  "location_match": 1, "device_match": 1, "time_of_day": 15}},
            {"external_ref": "txn-fp02", "outcome": "FLAGGED",    "probability": 0.74,
             "features": {"transaction_amount": 2900,   "merchant_category": 0, "transactions_last_hour": 2,  "location_match": 1, "device_match": 1, "time_of_day": 11}},
            {"external_ref": "txn-fp03", "outcome": "FLAGGED",    "probability": 0.69,
             "features": {"transaction_amount": 19500,  "merchant_category": 3, "transactions_last_hour": 5,  "location_match": 1, "device_match": 1, "time_of_day": 20}},
            {"external_ref": "txn-fp04", "outcome": "FLAGGED",    "probability": 0.72,
             "features": {"transaction_amount": 11000,  "merchant_category": 2, "transactions_last_hour": 4,  "location_match": 1, "device_match": 1, "time_of_day": 18}},
        ],
    },
}


# ── main flow ──────────────────────────────────────────────────────────────────

def run(preset_key: str = "bajaj_finance") -> None:
    preset    = PRESETS[preset_key]
    org_data  = preset["org"]
    model_data = preset["model"]
    decisions = preset["decisions"]
    first_ref = preset["first_anomaly_ref"]

    header("PULVAN AUDITAR  ·  AI Decision Audit Platform")
    print(f"  {'Client':.<28} {org_data['name']}")
    print(f"  {'Model':.<28} {model_data['model_name']} v{model_data['model_version']}")
    print(f"  {'Use case':.<28} {model_data['use_case'].replace('_', ' ').title()}")
    print(f"  {'Batch size':.<28} {len(decisions)} decisions")

    # ── 1. Register org ──────────────────────────────────────────────────────
    step(1, f"Registering {org_data['name']} as an organisation")
    r = requests.post(f"{BASE}/orgs", json=org_data)
    r.raise_for_status()
    org = r.json()
    org_id  = org["org_id"]
    api_key = org["api_key"]
    auth    = {"X-API-Key": api_key}
    kv("org_id",  org_id)
    kv("api_key", api_key)

    # ── 2. Register model ────────────────────────────────────────────────────
    step(2, f"Registering {model_data['model_name']} model")
    r = requests.post(f"{BASE}/orgs/{org_id}/models", json=model_data, headers=auth)
    r.raise_for_status()
    model    = r.json()
    model_id = model["model_id"]
    kv("model_id", model_id)
    kv("features", ", ".join(model["feature_names"]))

    # ── 3. Submit audit batch ────────────────────────────────────────────────
    step(3, f"Submitting {len(decisions)} decisions for audit")
    print("       Running SHAP explainer → anomaly classifier → drift check …")
    r = requests.post(
        f"{BASE}/orgs/{org_id}/audit",
        json={"model_id": model_id, "decisions": decisions},
        headers=auth,
    )
    r.raise_for_status()
    job    = r.json()
    job_id = job["job_id"]
    kv("job_id", job_id)
    kv("status", job["status"])

    # ── 4. Audit results ─────────────────────────────────────────────────────
    step(4, "Audit results")
    print("       Waiting for audit to complete …")
    while True:
        r = requests.get(f"{BASE}/orgs/{org_id}/audit/{job_id}", headers=auth)
        r.raise_for_status()
        if r.json()["status"] in ("complete", "failed"):
            break
        time.sleep(2)
    result = r.json()

    total  = result["total_records"]
    n_anom = result["anomaly_count"]
    rate   = round(n_anom / total * 100, 1)
    drift  = result["drift_detected"]

    kv("Total decisions audited", total)
    kv("Anomalies detected",      f"{n_anom}  ({rate}% of batch)")
    kv("Model drift detected",    "YES ⚠" if drift else "No")

    section("Summary")
    clean = result.get("summary_narrative", "").replace("[Offline narrative] ", "")
    for chunk in [clean[i:i+62] for i in range(0, len(clean), 62)]:
        print(f"       {chunk}")

    section("Anomalies flagged")
    print(f"       {'Ref':<14}  {'Type':<22}  Reason")
    print(f"       {'─'*14}  {'─'*22}  {'─'*28}")
    for a in result["anomalies"]:
        anomaly_row(a)

    # ── 5. Investigate first anomaly ─────────────────────────────────────────
    step(5, f"Deep-dive: why was {first_ref} flagged as an anomaly?")
    try:
        first_fp = next(a for a in result["anomalies"] if a["external_ref"] == first_ref)
    except StopIteration:
        first_fp = result["anomalies"][0] if result["anomalies"] else None

    if not first_fp:
        print("       (no anomalies to investigate)")
    else:
        dec_id = first_fp["decision_id"]
        r = requests.get(f"{BASE}/orgs/{org_id}/investigate/{dec_id}", headers=auth)
        r.raise_for_status()
        inv = r.json()

        kv("Decision ID",     inv["decision_id"])
        kv("External ref",    inv["external_ref"])
        kv("Model outcome",   inv["outcome"])
        kv("Model confidence",f"{inv['probability']:.0%}")
        kv("Anomaly type",    inv["anomaly_type"])

        section("What drove this decision  (SHAP)")
        kv("Base rate", f"{inv['shap_expected_value']:.1%}")
        print()
        for d in inv["shap_drivers"]:
            shap_bar(d["feature"], d["shap_impact"], d["direction"])

        section("Root cause")
        narrative = inv["root_cause_narrative"].replace("[Offline narrative] ", "")
        for chunk in [narrative[i:i+62] for i in range(0, len(narrative), 62)]:
            print(f"       {chunk}")

    # ── 6. Batch investigation ───────────────────────────────────────────────
    step(6, "Batch report — all anomalies grouped by failure type")
    r = requests.get(f"{BASE}/orgs/{org_id}/investigate/batch/{job_id}", headers=auth)
    r.raise_for_status()
    batch = r.json()

    for atype, cases in batch["anomalies_by_type"].items():
        print(f"\n       {atype.upper().replace('_', ' ')}  ({len(cases)} decisions)")
        for c in cases:
            print(f"         · {c['external_ref']:<14}  top driver → {c['top_driver']}")

    print(f"\n{'━' * W}")
    print("  Audit complete.")
    print(f"  To investigate any decision:")
    print(f"  GET /orgs/{org_id}/investigate/<decision_id>")
    print(f"{'━' * W}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pulvan Auditar demo runner")
    parser.add_argument(
        "--company",
        choices=list(PRESETS.keys()),
        default="bajaj_finance",
        help="Which preset to run (default: bajaj_finance)",
    )
    args = parser.parse_args()

    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app",
         "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(15):
        try:
            requests.get(f"{BASE}/health", timeout=1)
            break
        except requests.exceptions.ConnectionError:
            time.sleep(0.5)
    else:
        print("ERROR: server did not start")
        server.terminate()
        sys.exit(1)

    try:
        run(args.company)
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
