"""SHAP explanation utilities supporting TreeExplainer (fast) and KernelExplainer (fallback)."""

from typing import Callable, Sequence, Tuple, Union

import numpy as np
import shap


def create_tree_explainer(model) -> shap.TreeExplainer:
    """Create a fast TreeExplainer for sklearn tree-based models."""
    return shap.TreeExplainer(model)


def create_explainer(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    background_data: Sequence[Sequence[float]],
) -> shap.KernelExplainer:
    """Create a KernelExplainer for non-tree models (slow — use TreeExplainer when possible)."""
    data = np.asarray(background_data, dtype=float)
    return shap.KernelExplainer(
        lambda X: np.asarray(predict_fn(np.asarray(X, dtype=float)))[:, 1],
        data,
    )


def explain_instance(
    explainer: Union[shap.TreeExplainer, shap.KernelExplainer],
    instance: Sequence[float],
) -> Tuple[np.ndarray, float]:
    """Return SHAP values and expected value for one instance.

    Handles both TreeExplainer (returns list per class) and KernelExplainer outputs.
    """
    instance_array = np.asarray([instance], dtype=float)
    raw = explainer.shap_values(instance_array)
    raw_arr = np.asarray(raw)
    if isinstance(raw, list):
        # older SHAP: list of [class_0_arr, class_1_arr]
        values = np.asarray(raw[1])
    elif raw_arr.ndim == 3:
        # newer SHAP: shape (n_samples, n_features, n_classes)
        values = raw_arr[:, :, 1]
    else:
        values = raw_arr
    expected = explainer.expected_value
    expected_val = float(expected[1] if isinstance(expected, (list, np.ndarray)) else expected)
    return values, expected_val
