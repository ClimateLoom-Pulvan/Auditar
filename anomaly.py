"""Rule-based anomaly classifier for audited decisions."""

import statistics
from typing import Dict, List, Optional


def classify(
    features: Dict[str, float],
    outcome: str,
    shap_values: List[float],
    feature_names: List[str],
    use_case: str,
    batch_shap_mean: Optional[List[float]] = None,
    batch_shap_std: Optional[List[float]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Return (anomaly_type, reason) or (None, None) if no anomaly detected."""

    anomaly_type, reason = _use_case_rules(features, outcome, use_case)
    if anomaly_type:
        return anomaly_type, reason

    # Generic: any feature SHAP > 2σ from batch mean is an outlier driver
    if batch_shap_mean and batch_shap_std:
        for i, (val, mean, std) in enumerate(zip(shap_values, batch_shap_mean, batch_shap_std)):
            if std > 0 and abs(val - mean) > 2 * std:
                name = feature_names[i] if i < len(feature_names) else f"feature_{i}"
                return "outlier_driver", (
                    f"{name} SHAP impact ({val:+.4f}) is more than 2σ "
                    f"from batch mean ({mean:+.4f})"
                )

    return None, None


def _use_case_rules(
    features: Dict[str, float],
    outcome: str,
    use_case: str,
) -> tuple[Optional[str], Optional[str]]:
    if use_case == "loan":
        bureau = features.get("bureau_score", 0)
        if bureau > 750 and outcome == "REJECTED":
            return (
                "policy_violation",
                f"Bureau score {bureau:.0f} > 750 but decision is REJECTED",
            )

    elif use_case == "fraud":
        loc = features.get("location_match", 0)
        dev = features.get("device_match", 0)
        if loc == 1 and dev == 1 and outcome == "FLAGGED":
            return (
                "false_positive",
                "Both location and device match the customer profile but transaction was FLAGGED",
            )

    elif use_case == "collections":
        state = features.get("state", features.get("state_encoded", -1))
        # States encoded as UP=5, WB=6 in the mock LabelEncoder fit order
        if state in [5, 6, "UP", "WB"] and features.get("priority_score", 1) < 0.5:
            label = state if isinstance(state, str) else ("UP" if state == 5 else "WB")
            return (
                "geographic_bias",
                f"State {label} profile has low priority score — "
                "possible geographic bias against this region",
            )

    return None, None


def batch_shap_stats(
    all_shap_values: List[List[float]],
) -> tuple[List[float], List[float]]:
    """Return per-feature (mean, std) across a batch of SHAP value lists."""
    if not all_shap_values:
        return [], []
    n_features = len(all_shap_values[0])
    means, stds = [], []
    for i in range(n_features):
        col = [row[i] for row in all_shap_values]
        means.append(statistics.mean(col))
        stds.append(statistics.pstdev(col))
    return means, stds
