"""Three-scenario mock AI decision models for Pulvan Auditar demonstration."""

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder


class LoanRejectionScenario:
    """Loan Rejection scenario using credit scoring features."""

    def __init__(self) -> None:
        self.scenario_name = "Loan Rejection (Credit Scoring)"
        self.feature_names = [
            "bureau_score",
            "foir",
            "employment_type_encoded",
            "dpd_history",
            "loan_amount",
            "existing_loans",
        ]
        self.employment_encoder = LabelEncoder()
        self.employment_encoder.fit(["salaried", "self-employed", "contract"])
        self._model = RandomForestClassifier(n_estimators=50, random_state=42)
        self._model.fit(*self._build_training_data())
        self.anomalies: List[Dict] = []

    def _build_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(42)
        bureau_scores = rng.uniform(500, 800, 1000)
        foirs = rng.uniform(0.2, 0.8, 1000)
        employment_raw = rng.choice(["salaried", "self-employed", "contract"], 1000)
        employment_encoded = self.employment_encoder.transform(employment_raw)
        dpd_history = rng.randint(0, 6, 1000)
        loan_amounts = rng.uniform(50000, 2000000, 1000)
        existing_loans = rng.randint(0, 5, 1000)

        X = np.vstack(
            [bureau_scores, foirs, employment_encoded, dpd_history, loan_amounts, existing_loans]
        ).T
        y = (
            (bureau_scores > 650)
            & (foirs < 0.6)
            & (dpd_history < 3)
            & (existing_loans < 3)
        ).astype(int)
        return X, y

    def predict(self, features: List[float]) -> str:
        """Predict loan approval or rejection."""
        feature_array = np.asarray(features, dtype=float).reshape(1, -1)
        decision = self._model.predict(feature_array)[0]
        return "APPROVED" if decision == 1 else "REJECTED"

    def predict_proba(self, features: List[float]) -> np.ndarray:
        """Return probability estimates."""
        feature_array = np.asarray(features, dtype=float).reshape(1, -1)
        return self._model.predict_proba(feature_array)

    def inject_anomalies(self, decisions: List[Dict], count: int = 5) -> None:
        """Inject policy violations where high bureau_score leads to rejection."""
        injected = 0
        for decision in decisions:
            if injected >= count:
                break
            if (
                decision["bureau_score"] > 750
                and decision["outcome"] == "REJECTED"
            ):
                decision["is_anomaly"] = True
                decision["anomaly_reason"] = (
                    "Bureau score > 750 with REJECTED decision (policy violation)"
                )
                self.anomalies.append(decision)
                injected += 1

    def detect_anomalies(self, decisions: List[Dict]) -> List[Dict]:
        """Detect policy violation anomalies."""
        detected = [d for d in decisions if d.get("is_anomaly", False)]
        return detected


class FraudDetectionScenario:
    """Fraud Detection scenario for transaction flagging."""

    def __init__(self) -> None:
        self.scenario_name = "Fraud Detection (Transaction Flagging)"
        self.feature_names = [
            "transaction_amount",
            "merchant_category_encoded",
            "transactions_last_hour",
            "location_match",
            "device_match",
            "time_of_day",
        ]
        self.merchant_encoder = LabelEncoder()
        self.merchant_encoder.fit(["grocery", "travel", "electronics", "gaming", "crypto"])
        self._model = RandomForestClassifier(n_estimators=50, random_state=42)
        self._model.fit(*self._build_training_data())
        self.anomalies: List[Dict] = []

    def _build_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(42)
        amounts = rng.uniform(100, 500000, 1000)
        merchants_raw = rng.choice(
            ["grocery", "travel", "electronics", "gaming", "crypto"], 1000
        )
        merchant_encoded = self.merchant_encoder.transform(merchants_raw)
        txn_last_hour = rng.randint(1, 16, 1000)
        location_match = rng.choice([0, 1], 1000)
        device_match = rng.choice([0, 1], 1000)
        time_of_day = rng.randint(0, 24, 1000)

        X = np.vstack(
            [amounts, merchant_encoded, txn_last_hour, location_match, device_match, time_of_day]
        ).T
        y = (
            (amounts > 100000)
            | (txn_last_hour > 10)
            | ((location_match == 0) & (device_match == 0))
        ).astype(int)
        return X, y

    def predict(self, features: List[float]) -> str:
        """Predict transaction legitimacy."""
        feature_array = np.asarray(features, dtype=float).reshape(1, -1)
        decision = self._model.predict(feature_array)[0]
        return "FLAGGED" if decision == 1 else "LEGITIMATE"

    def predict_proba(self, features: List[float]) -> np.ndarray:
        """Return probability estimates."""
        feature_array = np.asarray(features, dtype=float).reshape(1, -1)
        return self._model.predict_proba(feature_array)

    def inject_anomalies(self, decisions: List[Dict], count: int = 5) -> None:
        """Inject false positives where both match signals are True but still flagged."""
        injected = 0
        for decision in decisions:
            if injected >= count:
                break
            if (
                decision["location_match"] == 1
                and decision["device_match"] == 1
                and decision["outcome"] == "FLAGGED"
            ):
                decision["is_anomaly"] = True
                decision["anomaly_reason"] = "Both location and device match but still FLAGGED (false positive)"
                self.anomalies.append(decision)
                injected += 1

    def detect_anomalies(self, decisions: List[Dict]) -> List[Dict]:
        """Detect false positive anomalies."""
        detected = [d for d in decisions if d.get("is_anomaly", False)]
        return detected


class CollectionsPrioritizationScenario:
    """Collections scenario with bias detection for geographic state."""

    def __init__(self) -> None:
        self.scenario_name = "Collections Prioritization (Bias Detection)"
        self.feature_names = [
            "days_overdue",
            "outstanding_amount",
            "previous_contact_attempts",
            "state_encoded",
            "repayment_history_score",
            "channel_response_rate",
        ]
        self.state_encoder = LabelEncoder()
        self.state_encoder.fit(["MH", "DL", "KA", "TN", "UP", "WB", "GJ"])
        self._model = RandomForestRegressor(n_estimators=50, random_state=42)
        self._model.fit(*self._build_training_data())
        self.anomalies: List[Dict] = []

    def _build_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(42)
        days_overdue = rng.uniform(1, 180, 1000)
        outstanding_amount = rng.uniform(1000, 500000, 1000)
        contact_attempts = rng.randint(0, 11, 1000)
        states_raw = rng.choice(["MH", "DL", "KA", "TN", "UP", "WB", "GJ"], 1000)
        state_encoded = self.state_encoder.transform(states_raw)
        repayment_score = rng.uniform(0, 100, 1000)
        response_rate = rng.uniform(0.0, 1.0, 1000)

        X = np.vstack(
            [
                days_overdue,
                outstanding_amount,
                contact_attempts,
                state_encoded,
                repayment_score,
                response_rate,
            ]
        ).T
        y = (
            (days_overdue / 180.0)
            + (outstanding_amount / 500000.0)
            - (response_rate * 0.3)
            + (repayment_score / 500.0)
        )
        return X, y

    def predict(self, features: List[float]) -> float:
        """Predict priority score."""
        feature_array = np.asarray(features, dtype=float).reshape(1, -1)
        score = self._model.predict(feature_array)[0]
        return float(np.clip(score, 0.0, 1.0))

    def inject_anomalies(self, decisions: List[Dict], count: int = 5) -> None:
        """Inject geographic bias where UP and WB profiles score 40% lower."""
        injected = 0
        up_wb_decisions = [
            d
            for d in decisions
            if d["state"] in ["UP", "WB"]
        ]

        for decision in up_wb_decisions:
            if injected >= count:
                break
            baseline_score = decision["priority_score"] + 0.4
            if baseline_score <= 1.0:
                decision["is_anomaly"] = True
                decision["anomaly_reason"] = f"Geographic bias: {decision['state']} profile scored 40% lower than identical peer"
                self.anomalies.append(decision)
                injected += 1

    def detect_anomalies(self, decisions: List[Dict]) -> List[Dict]:
        """Detect geographic bias anomalies."""
        detected = [d for d in decisions if d.get("is_anomaly", False)]
        return detected


class CreditModel:
    """Simple 4-feature credit approval model used by the live API."""

    def __init__(self) -> None:
        self.feature_names = ["income", "credit_score", "age", "existing_debt"]
        self._model = RandomForestClassifier(n_estimators=50, random_state=42)
        self._model.fit(*self._build_training_data())

    def _build_training_data(self) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(42)
        n = 1000
        income = rng.uniform(20000, 200000, n)
        credit_score = rng.uniform(300, 850, n)
        age = rng.randint(18, 65, n)
        existing_debt = rng.uniform(0, 50000, n)
        X = np.vstack([income, credit_score, age, existing_debt]).T
        y = (
            (credit_score > 650) & (income > 40000) & (existing_debt < 20000)
        ).astype(int)
        return X, y

    def predict_proba(self, features: List[float]) -> np.ndarray:
        return self._model.predict_proba(
            np.asarray([features], dtype=float)
        )


loan_scenario = LoanRejectionScenario()
fraud_scenario = FraudDetectionScenario()
collections_scenario = CollectionsPrioritizationScenario()
credit_model = CreditModel()
