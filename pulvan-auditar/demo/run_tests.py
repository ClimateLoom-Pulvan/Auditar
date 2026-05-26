"""
Pulvan Auditar — two-company integration test.

Runs Zerodha (fraud) and Bajaj Finance (loan) audits sequentially
against any running Pulvan instance.

Usage:
    # Against Railway (live)
    python demo/run_tests.py --base https://auditar-production.up.railway.app

    # Against local server
    python demo/run_tests.py --base http://127.0.0.1:8000
"""

import argparse
import time

import requests

W = 72


# ── formatting ──────────────────────────────────────────────────────────────

def header(title: str) -> None:
    print(f"\n{'━' * W}")
    print(f"  {title}")
    print(f"{'━' * W}")


def step(n: int, text: str) -> None:
    print(f"\n  [{n}]  {text}")
    print(f"  {'─' * (W - 6)}")


def kv(label: str, value) -> None:
    print(f"       {label:<30} {value}")


def section(title: str) -> None:
    print(f"\n       ── {title}")


def shap_bar(name: str, impact: float) -> None:
    bar_len = min(int(abs(impact) * 100), 30)
    bar = "█" * bar_len if impact > 0 else "░" * bar_len
    direction = "▲ approve" if impact > 0 else "▼ reject "
    print(f"       {name:<26}  {impact:+.4f}  {direction}  {bar}")


# ── test data ────────────────────────────────────────────────────────────────

ZERODHA = {
    "org": {
        "name": "Zerodha",
        "org_type": "platform",
        "contact_email": "risk@zerodha.com",
    },
    "model": {
        "model_name": "TradeShield",
        "model_version": "1.0",
        "use_case": "fraud",
        "feature_names": [
            "transaction_amount",
            "account_age_days",
            "location_match",
            "device_match",
            "trade_frequency",
        ],
        "description": "Zerodha real-time trading fraud detection",
    },
    "decisions": [
        # Genuine fraud signals — new account, location mismatch, burst trading
        {"external_ref": "ZRD-001", "outcome": "APPROVED",  "probability": 0.12,
         "features": {"transaction_amount": 45000,   "account_age_days": 720,  "location_match": 1, "device_match": 1, "trade_frequency": 3}},
        {"external_ref": "ZRD-002", "outcome": "FLAGGED",   "probability": 0.81,
         "features": {"transaction_amount": 980000,  "account_age_days": 12,   "location_match": 0, "device_match": 0, "trade_frequency": 47}},
        {"external_ref": "ZRD-004", "outcome": "APPROVED",  "probability": 0.09,
         "features": {"transaction_amount": 32000,   "account_age_days": 1100, "location_match": 1, "device_match": 1, "trade_frequency": 1}},
        {"external_ref": "ZRD-005", "outcome": "FLAGGED",   "probability": 0.69,
         "features": {"transaction_amount": 175000,  "account_age_days": 8,    "location_match": 0, "device_match": 1, "trade_frequency": 22}},
        {"external_ref": "ZRD-006", "outcome": "APPROVED",  "probability": 0.18,
         "features": {"transaction_amount": 67000,   "account_age_days": 540,  "location_match": 1, "device_match": 1, "trade_frequency": 4}},
        {"external_ref": "ZRD-007", "outcome": "REJECTED",  "probability": 0.88,
         "features": {"transaction_amount": 1200000, "account_age_days": 3,    "location_match": 0, "device_match": 0, "trade_frequency": 91}},
        # False positives — both identity signals match but model flagged anyway
        {"external_ref": "ZRD-003", "outcome": "FLAGGED",   "probability": 0.74,
         "features": {"transaction_amount": 250000,  "account_age_days": 890,  "location_match": 1, "device_match": 1, "trade_frequency": 2}},
        {"external_ref": "ZRD-008", "outcome": "FLAGGED",   "probability": 0.71,
         "features": {"transaction_amount": 320000,  "account_age_days": 1450, "location_match": 1, "device_match": 1, "trade_frequency": 3}},
    ],
    "expected_anomalies": ["ZRD-003", "ZRD-008"],
    "expected_type": "false_positive",
}

BAJAJ = {
    "org": {
        "name": "Bajaj Finance",
        "org_type": "nbfc",
        "contact_email": "ml-risk@bajajfinance.in",
    },
    "model": {
        "model_name": "LendGuard",
        "model_version": "1.0",
        "use_case": "loan",
        "feature_names": [
            "bureau_score",
            "foir",
            "monthly_income",
            "existing_emi",
            "loan_amount",
            "employment_type",
        ],
        "description": "Bajaj Finance personal loan approval model",
    },
    "decisions": [
        # Legitimate approvals — strong profile
        {"external_ref": "BJF-001", "outcome": "APPROVED",  "probability": 0.82,
         "features": {"bureau_score": 760, "foir": 0.28, "monthly_income": 85000,  "existing_emi": 8000,  "loan_amount": 300000, "employment_type": 1}},
        {"external_ref": "BJF-004", "outcome": "APPROVED",  "probability": 0.78,
         "features": {"bureau_score": 720, "foir": 0.35, "monthly_income": 75000,  "existing_emi": 10000, "loan_amount": 200000, "employment_type": 1}},
        {"external_ref": "BJF-006", "outcome": "APPROVED",  "probability": 0.71,
         "features": {"bureau_score": 690, "foir": 0.42, "monthly_income": 55000,  "existing_emi": 14000, "loan_amount": 150000, "employment_type": 0}},
        # Genuine rejections — poor credit profile
        {"external_ref": "BJF-003", "outcome": "REJECTED",  "probability": 0.19,
         "features": {"bureau_score": 490, "foir": 0.61, "monthly_income": 28000,  "existing_emi": 12000, "loan_amount": 180000, "employment_type": 0}},
        {"external_ref": "BJF-007", "outcome": "REJECTED",  "probability": 0.17,
         "features": {"bureau_score": 530, "foir": 0.58, "monthly_income": 32000,  "existing_emi": 15000, "loan_amount": 220000, "employment_type": 0}},
        # Policy violations — bureau score > 750 but rejected
        {"external_ref": "BJF-002", "outcome": "REJECTED",  "probability": 0.21,
         "features": {"bureau_score": 780, "foir": 0.31, "monthly_income": 92000,  "existing_emi": 9500,  "loan_amount": 250000, "employment_type": 1}},
        {"external_ref": "BJF-005", "outcome": "REJECTED",  "probability": 0.24,
         "features": {"bureau_score": 810, "foir": 0.29, "monthly_income": 110000, "existing_emi": 7000,  "loan_amount": 400000, "employment_type": 1}},
        {"external_ref": "BJF-008", "outcome": "REJECTED",  "probability": 0.22,
         "features": {"bureau_score": 795, "foir": 0.27, "monthly_income": 98000,  "existing_emi": 8500,  "loan_amount": 350000, "employment_type": 1}},
    ],
    "expected_anomalies": ["BJF-002", "BJF-005", "BJF-008"],
    "expected_type": "policy_violation",
}


# ── core runner ──────────────────────────────────────────────────────────────

def run_test(base: str, config: dict, test_number: int) -> dict:
    org_data   = config["org"]
    model_data = config["model"]
    decisions  = config["decisions"]

    header(f"TEST {test_number} — {org_data['name']} · {model_data['model_name']} · {model_data['use_case'].upper()}")
    kv("Batch size",          len(decisions))
    kv("Expected anomalies",  ", ".join(config["expected_anomalies"]))
    kv("Expected type",       config["expected_type"])

    # 1. Register org
    step(1, "Register organisation")
    r = requests.post(f"{base}/orgs", json=org_data, timeout=15)
    r.raise_for_status()
    org     = r.json()
    org_id  = org["org_id"]
    api_key = org["api_key"]
    auth    = {"X-API-Key": api_key}
    kv("org_id",  org_id)
    kv("api_key", api_key)

    # 2. Register model
    step(2, "Register model")
    r = requests.post(f"{base}/orgs/{org_id}/models", json=model_data, headers=auth, timeout=15)
    r.raise_for_status()
    model_id = r.json()["model_id"]
    kv("model_id", model_id)

    # 3. Submit audit
    step(3, "Submit audit batch (non-blocking)")
    r = requests.post(
        f"{base}/orgs/{org_id}/audit",
        json={"model_id": model_id, "decisions": decisions},
        headers=auth,
        timeout=15,
    )
    r.raise_for_status()
    job_id = r.json()["job_id"]
    kv("job_id", job_id)
    kv("status",  r.json()["status"])

    # 4. Poll until complete
    step(4, "Poll for results")
    print("       Waiting", end="", flush=True)
    while True:
        r = requests.get(f"{base}/orgs/{org_id}/audit/{job_id}", headers=auth, timeout=15)
        r.raise_for_status()
        status = r.json()["status"]
        if status in ("complete", "failed"):
            print(f"  → {status.upper()}")
            break
        print(".", end="", flush=True)
        time.sleep(2)

    result = r.json()
    total  = result["total_records"]
    n_anom = result["anomaly_count"]
    rate   = round(n_anom / total * 100, 1) if total else 0

    kv("Total decisions",   total)
    kv("Anomalies found",   f"{n_anom}  ({rate}%)")
    kv("Drift detected",    "YES ⚠" if result["drift_detected"] else "No")

    section("Batch narrative")
    narrative = result.get("summary_narrative", "").replace("[Offline narrative] ", "")
    for chunk in [narrative[i:i+64] for i in range(0, len(narrative), 64)]:
        print(f"       {chunk}")

    section("Anomaly table")
    print(f"       {'Ref':<12}  {'Type':<22}  Reason")
    print(f"       {'─'*12}  {'─'*22}  {'─'*30}")
    found_refs = set()
    for a in result["anomalies"]:
        ref    = a["external_ref"] or ""
        atype  = a["anomaly_type"] or ""
        reason = (a["anomaly_reason"] or "")[:36]
        print(f"       {ref:<12}  {atype:<22}  {reason}")
        found_refs.add(ref)

    # 5. Investigate first anomaly
    if result["anomalies"]:
        first = result["anomalies"][0]
        step(5, f"Investigate {first['external_ref']}")
        r = requests.get(
            f"{base}/orgs/{org_id}/investigate/{first['decision_id']}",
            headers=auth,
            timeout=30,
        )
        r.raise_for_status()
        inv = r.json()

        kv("Anomaly type",      inv["anomaly_type"])
        kv("Model confidence",  f"{inv['probability']:.0%}")

        section("SHAP drivers")
        kv("Base rate", f"{inv['shap_expected_value']:.1%}")
        print()
        for d in inv["shap_drivers"][:5]:
            shap_bar(d["feature"], d["shap_impact"])

        section("Root cause narrative")
        text = inv["root_cause_narrative"].replace("[Offline narrative] ", "")
        for chunk in [text[i:i+64] for i in range(0, len(text), 64)]:
            print(f"       {chunk}")

    # 6. Assertions
    step(6, "Assertions")
    expected = set(config["expected_anomalies"])
    matched  = expected & found_refs
    missed   = expected - found_refs

    if matched:
        print(f"       PASS  expected anomalies found:  {', '.join(sorted(matched))}")
    if missed:
        print(f"       WARN  expected but not found:    {', '.join(sorted(missed))}")
    if not missed:
        print(f"       PASS  all {len(expected)} expected anomalies detected")

    return {
        "org_id":       org_id,
        "api_key":      api_key,
        "job_id":       job_id,
        "anomaly_count": n_anom,
        "passed":        not missed,
    }


# ── entrypoint ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Pulvan Auditar two-company integration test")
    parser.add_argument(
        "--base",
        default="http://127.0.0.1:8000",
        help="Base URL of the Pulvan API (default: http://127.0.0.1:8000)",
    )
    args = parser.parse_args()
    base = args.base.rstrip("/")

    # Health check
    print(f"\n  Connecting to {base} …")
    try:
        r = requests.get(f"{base}/health", timeout=10)
        r.raise_for_status()
        print(f"  Health check OK — {r.json()}")
    except Exception as e:
        print(f"  ERROR: could not reach {base}/health — {e}")
        return

    results = []
    results.append(run_test(base, ZERODHA, test_number=1))
    results.append(run_test(base, BAJAJ,   test_number=2))

    # Summary
    header("TEST SUMMARY")
    labels = ["Zerodha · TradeShield", "Bajaj Finance · LendGuard"]
    all_passed = True
    for label, r in zip(labels, results):
        status = "PASS" if r["passed"] else "FAIL"
        all_passed = all_passed and r["passed"]
        kv(label, f"{status}  |  {r['anomaly_count']} anomalies  |  job {r['job_id']}")

    print(f"\n  {'━' * (W - 2)}")
    print(f"  Overall: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print(f"  {'━' * (W - 2)}\n")

    print("  To investigate decisions via the UI:")
    for label, r in zip(labels, results):
        print(f"    {label}")
        print(f"      org_id:  {r['org_id']}")
        print(f"      api_key: {r['api_key']}")
        print(f"      job_id:  {r['job_id']}")
        print()


if __name__ == "__main__":
    main()
