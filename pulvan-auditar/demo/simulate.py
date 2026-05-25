"""Three-scenario simulation with anomaly detection and narrative generation."""

from random import Random
from typing import Any, Dict, List

import numpy as np

from core.explainer import create_explainer, explain_instance
from core.tracer import Tracer
from demo.mock_model import (
    collections_scenario,
    fraud_scenario,
    loan_scenario,
)
from narrative.generator import generate_narrative


def _print_header(text: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'='*80}")
    print(f"  {text}")
    print(f"{'='*80}\n")


def _print_separator() -> None:
    """Print a line separator."""
    print("-" * 80)


def _generate_loan_decisions(tracer: Tracer, count: int = 100) -> List[Dict[str, Any]]:
    """Generate loan rejection decisions with anomaly injection."""
    _print_header("SCENARIO 1: LOAN REJECTION (CREDIT SCORING)")
    decisions: List[Dict[str, Any]] = []
    rng = Random(42)

    for index in range(count):
        bureau_score = rng.uniform(500, 800)
        foir = rng.uniform(0.2, 0.8)
        employment_raw = rng.choice(["salaried", "self-employed", "contract"])
        employment_encoded = loan_scenario.employment_encoder.transform([employment_raw])[0]
        dpd_history = rng.randint(0, 6)
        loan_amount = rng.uniform(50000, 2000000)
        existing_loans = rng.randint(0, 5)

        features = [
            bureau_score,
            foir,
            employment_encoded,
            dpd_history,
            loan_amount,
            existing_loans,
        ]

        @tracer.trace
        def predict_loan() -> str:
            return loan_scenario.predict(features)

        outcome = predict_loan()
        decisions.append(
            {
                "scenario": "Loan Rejection",
                "index": index,
                "bureau_score": bureau_score,
                "foir": foir,
                "employment_type": employment_raw,
                "dpd_history": dpd_history,
                "loan_amount": loan_amount,
                "existing_loans": existing_loans,
                "outcome": outcome,
                "features": features,
                "is_anomaly": False,
            }
        )

    loan_scenario.inject_anomalies(decisions, count=5)
    anomalies = loan_scenario.detect_anomalies(decisions)

    print(f"Generated {count} decisions | Anomalies detected: {len(anomalies)}")
    _print_separator()

    for anomaly in anomalies[:3]:
        try:
            explanation = generate_narrative(
                {
                    "scenario": "Loan Rejection",
                    "decision": anomaly["outcome"],
                    "reason": anomaly.get("anomaly_reason", ""),
                    "bureau_score": anomaly["bureau_score"],
                    "foir": anomaly["foir"],
                }
            )
            print(f"\nANOMALY DETECTED: Loan #{anomaly['index']}")
            print(f"  Bureau Score: {anomaly['bureau_score']:.0f} | Decision: {anomaly['outcome']}")
            print(f"  Issue: {anomaly.get('anomaly_reason', 'N/A')}")
            print(f"  Narrative: {explanation[:120]}...")
        except Exception as error:
            print(f"\nANOMALY DETECTED: Loan #{anomaly['index']}")
            print(f"  Bureau Score: {anomaly['bureau_score']:.0f} | Decision: {anomaly['outcome']}")
            print(f"  Issue: {anomaly.get('anomaly_reason', 'N/A')}")
            print(f"  (Narrative generation unavailable: {str(error)[:50]})")

    return decisions


def _generate_fraud_decisions(tracer: Tracer, count: int = 100) -> List[Dict[str, Any]]:
    """Generate fraud detection decisions with false positive injection."""
    _print_header("SCENARIO 2: FRAUD DETECTION (TRANSACTION FLAGGING)")
    decisions: List[Dict[str, Any]] = []
    rng = Random(43)

    for index in range(count):
        amount = rng.uniform(100, 500000)
        merchant_raw = rng.choice(["grocery", "travel", "electronics", "gaming", "crypto"])
        merchant_encoded = fraud_scenario.merchant_encoder.transform([merchant_raw])[0]
        txn_last_hour = rng.randint(1, 16)
        location_match = rng.randint(0, 1)
        device_match = rng.randint(0, 1)
        time_of_day = rng.randint(0, 24)

        features = [
            amount,
            merchant_encoded,
            txn_last_hour,
            location_match,
            device_match,
            time_of_day,
        ]

        @tracer.trace
        def predict_fraud() -> str:
            return fraud_scenario.predict(features)

        outcome = predict_fraud()
        decisions.append(
            {
                "scenario": "Fraud Detection",
                "index": index,
                "transaction_amount": amount,
                "merchant_category": merchant_raw,
                "transactions_last_hour": txn_last_hour,
                "location_match": location_match,
                "device_match": device_match,
                "time_of_day": time_of_day,
                "outcome": outcome,
                "features": features,
                "is_anomaly": False,
            }
        )

    fraud_scenario.inject_anomalies(decisions, count=5)
    anomalies = fraud_scenario.detect_anomalies(decisions)

    print(f"Generated {count} decisions | Anomalies detected: {len(anomalies)}")
    _print_separator()

    for anomaly in anomalies[:3]:
        try:
            explanation = generate_narrative(
                {
                    "scenario": "Fraud Detection",
                    "decision": anomaly["outcome"],
                    "reason": anomaly.get("anomaly_reason", ""),
                    "location_match": anomaly["location_match"],
                    "device_match": anomaly["device_match"],
                }
            )
            print(f"\nANOMALY DETECTED: Transaction #{anomaly['index']}")
            print(f"  Amount: ${anomaly['transaction_amount']:,.0f} | Decision: {anomaly['outcome']}")
            print(f"  Issue: {anomaly.get('anomaly_reason', 'N/A')}")
            print(f"  Narrative: {explanation[:120]}...")
        except Exception as error:
            print(f"\nANOMALY DETECTED: Transaction #{anomaly['index']}")
            print(f"  Amount: ${anomaly['transaction_amount']:,.0f} | Decision: {anomaly['outcome']}")
            print(f"  Issue: {anomaly.get('anomaly_reason', 'N/A')}")
            print(f"  (Narrative generation unavailable: {str(error)[:50]})")

    return decisions


def _generate_collections_decisions(tracer: Tracer, count: int = 100) -> List[Dict[str, Any]]:
    """Generate collections prioritization decisions with geographic bias injection."""
    _print_header("SCENARIO 3: COLLECTIONS PRIORITIZATION (BIAS DETECTION)")
    decisions: List[Dict[str, Any]] = []
    rng = Random(44)

    for index in range(count):
        days_overdue = rng.uniform(1, 180)
        outstanding_amount = rng.uniform(1000, 500000)
        contact_attempts = rng.randint(0, 11)
        state_raw = rng.choice(["MH", "DL", "KA", "TN", "UP", "WB", "GJ"])
        state_encoded = collections_scenario.state_encoder.transform([state_raw])[0]
        repayment_score = rng.uniform(0, 100)
        response_rate = rng.uniform(0.0, 1.0)

        features = [
            days_overdue,
            outstanding_amount,
            contact_attempts,
            state_encoded,
            repayment_score,
            response_rate,
        ]

        @tracer.trace
        def predict_priority() -> float:
            return collections_scenario.predict(features)

        priority_score = predict_priority()
        decisions.append(
            {
                "scenario": "Collections Prioritization",
                "index": index,
                "days_overdue": days_overdue,
                "outstanding_amount": outstanding_amount,
                "previous_contact_attempts": contact_attempts,
                "state": state_raw,
                "repayment_history_score": repayment_score,
                "channel_response_rate": response_rate,
                "priority_score": priority_score,
                "features": features,
                "is_anomaly": False,
            }
        )

    collections_scenario.inject_anomalies(decisions, count=5)
    anomalies = collections_scenario.detect_anomalies(decisions)

    print(f"Generated {count} decisions | Anomalies detected: {len(anomalies)}")
    _print_separator()

    for anomaly in anomalies[:3]:
        try:
            explanation = generate_narrative(
                {
                    "scenario": "Collections Prioritization",
                    "state": anomaly["state"],
                    "reason": anomaly.get("anomaly_reason", ""),
                    "priority_score": anomaly["priority_score"],
                }
            )
            print(f"\nANOMALY DETECTED: Customer #{anomaly['index']}")
            print(f"  State: {anomaly['state']} | Priority Score: {anomaly['priority_score']:.3f}")
            print(f"  Issue: {anomaly.get('anomaly_reason', 'N/A')}")
            print(f"  Narrative: {explanation[:120]}...")
        except Exception as error:
            print(f"\nANOMALY DETECTED: Customer #{anomaly['index']}")
            print(f"  State: {anomaly['state']} | Priority Score: {anomaly['priority_score']:.3f}")
            print(f"  Issue: {anomaly.get('anomaly_reason', 'N/A')}")
            print(f"  (Narrative generation unavailable: {str(error)[:50]})")

    return decisions


def run_simulation() -> None:
    """Run all three scenarios with tracer and anomaly detection."""
    tracer = Tracer()
    scenarios_data: List[Dict[str, Any]] = []

    loan_decisions = _generate_loan_decisions(tracer, count=100)
    scenarios_data.append({
        "scenario": "Loan Rejection (Credit Scoring)",
        "total": 100,
        "anomalies": len(loan_scenario.detect_anomalies(loan_decisions)),
    })

    fraud_decisions = _generate_fraud_decisions(tracer, count=100)
    scenarios_data.append({
        "scenario": "Fraud Detection (Transaction Flagging)",
        "total": 100,
        "anomalies": len(fraud_scenario.detect_anomalies(fraud_decisions)),
    })

    collections_decisions = _generate_collections_decisions(tracer, count=100)
    scenarios_data.append({
        "scenario": "Collections Prioritization (Bias Detection)",
        "total": 100,
        "anomalies": len(collections_scenario.detect_anomalies(collections_decisions)),
    })

    _print_header("FINAL SUMMARY")
    print(f"{'Scenario':<40} | {'Total Decisions':^16} | {'Anomalies':^10}")
    print("-" * 68)
    for data in scenarios_data:
        print(f"{data['scenario']:<40} | {data['total']:^16} | {data['anomalies']:^10}")
    print()
    print(f"Total trace records: {len(tracer.get_records())}")
    print()


if __name__ == "__main__":
    run_simulation()
