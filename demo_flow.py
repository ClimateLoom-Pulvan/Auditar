"""
Pulvan Auditar — end-to-end demo script.

Run:
    python demo/demo_flow.py

Starts the API server, walks through a full Razorpay fraud-model audit,
then shuts down cleanly.
"""

import json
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
    print(f"       txn {a['external_ref']:<12}  {a['anomaly_type']:<20}  {a['anomaly_reason'][:38]}…")


def shap_bar(name: str, impact: float, direction: str) -> None:
    bar_len = min(int(abs(impact) * 120), 28)
    bar = ("█" * bar_len) if impact > 0 else ("░" * bar_len)
    arrow = "▲ approve" if direction == "push_approve" else "▼ reject "
    print(f"       {name:<26}  {impact:+.4f}  {arrow}  {bar}")


def section(title: str) -> None:
    print(f"\n       ── {title}")


# ── demo data ──────────────────────────────────────────────────────────────────

ORG_PAYLOAD = {
    "name": "Razorpay",
    "org_type": "platform",
    "contact_email": "ml-platform@razorpay.com",
}

MODEL_PAYLOAD = {
    "model_name": "FraudShield",
    "model_version": "3.0",
    "use_case": "fraud",
    "feature_names": [
        "transaction_amount", "merchant_category",
        "transactions_last_hour", "location_match",
        "device_match", "time_of_day",
    ],
    "description": "Razorpay real-time fraud detection model",
}

# 12 decisions: 4 genuine fraud, 4 legitimate, 4 false positives
# False positives = location_match=1 AND device_match=1 but outcome=FLAGGED
DECISIONS = [
    # ── genuine fraud ──
    {"external_ref": "txn-f01", "outcome": "FLAGGED", "probability": 0.97,
     "features": {"transaction_amount": 480000, "merchant_category": 4,
                  "transactions_last_hour": 14, "location_match": 0, "device_match": 0, "time_of_day": 3}},
    {"external_ref": "txn-f02", "outcome": "FLAGGED", "probability": 0.91,
     "features": {"transaction_amount": 310000, "merchant_category": 4,
                  "transactions_last_hour": 12, "location_match": 0, "device_match": 0, "time_of_day": 2}},
    {"external_ref": "txn-f03", "outcome": "FLAGGED", "probability": 0.85,
     "features": {"transaction_amount": 95000,  "merchant_category": 3,
                  "transactions_last_hour": 11, "location_match": 0, "device_match": 1, "time_of_day": 23}},
    {"external_ref": "txn-f04", "outcome": "FLAGGED", "probability": 0.78,
     "features": {"transaction_amount": 72000,  "merchant_category": 2,
                  "transactions_last_hour": 9,  "location_match": 1, "device_match": 0, "time_of_day": 21}},
    # ── legitimate ──
    {"external_ref": "txn-l01", "outcome": "LEGITIMATE", "probability": 0.06,
     "features": {"transaction_amount": 320,    "merchant_category": 0,
                  "transactions_last_hour": 1,  "location_match": 1, "device_match": 1, "time_of_day": 10}},
    {"external_ref": "txn-l02", "outcome": "LEGITIMATE", "probability": 0.04,
     "features": {"transaction_amount": 1800,   "merchant_category": 1,
                  "transactions_last_hour": 2,  "location_match": 1, "device_match": 1, "time_of_day": 14}},
    {"external_ref": "txn-l03", "outcome": "LEGITIMATE", "probability": 0.11,
     "features": {"transaction_amount": 5400,   "merchant_category": 0,
                  "transactions_last_hour": 3,  "location_match": 1, "device_match": 1, "time_of_day": 12}},
    {"external_ref": "txn-l04", "outcome": "LEGITIMATE", "probability": 0.09,
     "features": {"transaction_amount": 890,    "merchant_category": 1,
                  "transactions_last_hour": 1,  "location_match": 1, "device_match": 1, "time_of_day": 9}},
    # ── false positives: both signals match, still flagged ──
    {"external_ref": "txn-fp01", "outcome": "FLAGGED", "probability": 0.81,
     "features": {"transaction_amount": 8200,   "merchant_category": 2,
                  "transactions_last_hour": 3,  "location_match": 1, "device_match": 1, "time_of_day": 15}},
    {"external_ref": "txn-fp02", "outcome": "FLAGGED", "probability": 0.74,
     "features": {"transaction_amount": 2900,   "merchant_category": 0,
                  "transactions_last_hour": 2,  "location_match": 1, "device_match": 1, "time_of_day": 11}},
    {"external_ref": "txn-fp03", "outcome": "FLAGGED", "probability": 0.69,
     "features": {"transaction_amount": 19500,  "merchant_category": 3,
                  "transactions_last_hour": 5,  "location_match": 1, "device_match": 1, "time_of_day": 20}},
    {"external_ref": "txn-fp04", "outcome": "FLAGGED", "probability": 0.72,
     "features": {"transaction_amount": 11000,  "merchant_category": 2,
                  "transactions_last_hour": 4,  "location_match": 1, "device_match": 1, "time_of_day": 18}},
]


# ── main flow ──────────────────────────────────────────────────────────────────

def run() -> None:
    header("PULVAN AUDITAR  ·  AI Decision Audit Platform")
    print(f"  {'Client':.<28} Razorpay")
    print(f"  {'Model':.<28} FraudShield v3.0")
    print(f"  {'Use case':.<28} Real-time fraud detection")
    print(f"  {'Batch size':.<28} {len(DECISIONS)} transactions")

    # ── 1. Register org ──────────────────────────────────────────────────────
    step(1, "Registering Razorpay as an organisation")
    r = requests.post(f"{BASE}/orgs", json=ORG_PAYLOAD)
    r.raise_for_status()
    org = r.json()
    org_id = org["org_id"]
    kv("org_id", org_id)
    kv("api_key", org["api_key"])

    # ── 2. Register model ────────────────────────────────────────────────────
    step(2, "Registering FraudShield model")
    r = requests.post(f"{BASE}/orgs/{org_id}/models", json=MODEL_PAYLOAD)
    r.raise_for_status()
    model = r.json()
    model_id = model["model_id"]
    kv("model_id", model_id)
    kv("features", ", ".join(model["feature_names"]))

    # ── 3. Submit audit batch ────────────────────────────────────────────────
    step(3, f"Submitting {len(DECISIONS)} decisions for audit")
    print("       Running SHAP explainer → anomaly classifier → drift check …")
    r = requests.post(
        f"{BASE}/orgs/{org_id}/audit",
        json={"model_id": model_id, "decisions": DECISIONS},
    )
    r.raise_for_status()
    job = r.json()
    job_id = job["job_id"]
    kv("job_id", job_id)
    kv("status", job["status"])

    # ── 4. Audit results ─────────────────────────────────────────────────────
    step(4, "Audit results")
    r = requests.get(f"{BASE}/orgs/{org_id}/audit/{job_id}")
    r.raise_for_status()
    result = r.json()

    total   = result["total_records"]
    n_anom  = result["anomaly_count"]
    rate    = round(n_anom / total * 100, 1)
    drift   = result["drift_detected"]

    kv("Total decisions audited", total)
    kv("Anomalies detected", f"{n_anom}  ({rate}% of batch)")
    kv("Model drift detected", "YES ⚠" if drift else "No")

    section("Summary")
    narrative = result.get("summary_narrative", "")
    # strip the offline prefix for cleaner display
    clean = narrative.replace("[Offline narrative] ", "")
    for chunk in [clean[i:i+62] for i in range(0, len(clean), 62)]:
        print(f"       {chunk}")

    section("Anomalies flagged")
    print(f"       {'Ref':<14}  {'Type':<22}  Reason")
    print(f"       {'─'*14}  {'─'*22}  {'─'*28}")
    for a in result["anomalies"]:
        anomaly_row(a)

    # ── 5. Investigate one false positive ────────────────────────────────────
    step(5, "Deep-dive: why did FraudShield flag txn-fp01?")
    first_fp = next(
        a for a in result["anomalies"] if a["external_ref"] == "txn-fp01"
    )
    dec_id = first_fp["decision_id"]

    r = requests.get(f"{BASE}/orgs/{org_id}/investigate/{dec_id}")
    r.raise_for_status()
    inv = r.json()

    kv("Decision ID", inv["decision_id"])
    kv("External ref", inv["external_ref"])
    kv("Model outcome", inv["outcome"])
    kv("Model confidence", f"{inv['probability']:.0%}")
    kv("Anomaly type", inv["anomaly_type"])

    section("What drove this decision  (SHAP)")
    kv("Base approval rate", f"{inv['shap_expected_value']:.1%}")
    print()
    for d in inv["shap_drivers"]:
        shap_bar(d["feature"], d["shap_impact"], d["direction"])

    section("Root cause")
    narrative = inv["root_cause_narrative"].replace("[Offline narrative] ", "")
    for chunk in [narrative[i:i+62] for i in range(0, len(narrative), 62)]:
        print(f"       {chunk}")

    # ── 6. Batch investigation ───────────────────────────────────────────────
    step(6, "Batch report — all anomalies grouped by failure type")
    r = requests.get(f"{BASE}/orgs/{org_id}/investigate/batch/{job_id}")
    r.raise_for_status()
    batch = r.json()

    for atype, cases in batch["anomalies_by_type"].items():
        print(f"\n       {atype.upper().replace('_', ' ')}  ({len(cases)} decisions)")
        for c in cases:
            print(f"         · {c['external_ref']:<12}  top driver → {c['top_driver']}")

    print(f"\n{'━' * W}")
    print("  Audit complete.")
    print(f"  To investigate any other decision:")
    print(f"  GET /orgs/{org_id}/investigate/<decision_id>")
    print(f"{'━' * W}\n")


def main() -> None:
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app",
         "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # wait for startup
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
        run()
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
