"""Drift detection for Pulvan Auditar using a lightweight ledger and KS-test."""

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import ks_2samp

LEDGER_PATH = Path(__file__).resolve().parent.parent / "storage" / "drift_ledger.json"


def _ensure_ledger() -> Dict[str, List[Dict[str, object]]]:
    """Ensure the drift ledger exists and return its contents."""
    if not LEDGER_PATH.exists():
        LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
        LEDGER_PATH.write_text(json.dumps({"entries": []}, indent=2))
    with LEDGER_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_ledger(ledger: Dict[str, List[Dict[str, object]]]) -> None:
    """Persist ledger contents to disk."""
    with LEDGER_PATH.open("w", encoding="utf-8") as handle:
        json.dump(ledger, handle, indent=2)


def append_baseline(shap_weights: List[float], date: Optional[str] = None) -> None:
    """Append a new baseline SHAP distribution to the ledger."""
    ledger = _ensure_ledger()
    entry_date = date or datetime.utcnow().date().isoformat()
    new_entry = {
        "date": entry_date,
        "weights": [float(value) for value in shap_weights],
    }
    ledger["entries"].append(new_entry)
    _write_ledger(ledger)


def load_baseline(days: int = 7) -> List[float]:
    """Load the recent baseline distribution from the ledger."""
    ledger = _ensure_ledger()
    cutoff = datetime.utcnow().date() - timedelta(days=days)
    baseline_values: List[float] = []
    for entry in ledger.get("entries", []):
        entry_date = datetime.fromisoformat(entry["date"]).date()
        if entry_date >= cutoff:
            baseline_values.extend([float(value) for value in entry.get("weights", [])])
    return baseline_values


def compute_drift(current_weights: List[float], baseline_weights: List[float]) -> Dict[str, object]:
    """Compute drift statistics between the current and baseline SHAP distributions."""
    if not current_weights or not baseline_weights:
        raise ValueError("Both current and baseline weight lists must contain values.")
    current_array = np.asarray(current_weights, dtype=float)
    baseline_array = np.asarray(baseline_weights, dtype=float)
    statistic, pvalue = ks_2samp(current_array, baseline_array)
    return {
        "statistic": float(statistic),
        "p_value": float(pvalue),
        "drift_detected": pvalue < 0.05,
        "current_count": int(current_array.size),
        "baseline_count": int(baseline_array.size),
    }


def compare_to_baseline(current_weights: List[float], days: int = 7) -> Dict[str, object]:
    """Compare current SHAP weights against a 7-day baseline stored in the ledger."""
    baseline = load_baseline(days=days)
    if not baseline:
        raise RuntimeError("No baseline drift data is available in the ledger.")
    return compute_drift(current_weights, baseline)
