"""Validated loader and prediction wrapper for the Section 5-9 workflow model."""
import json
import hashlib
import math
import os
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "workflow_failure_model.joblib"))
SCHEMA_PATH = Path(os.getenv("FEATURE_SCHEMA_PATH", ROOT / "models" / "feature_schema.json"))
METRICS_PATH = Path(os.getenv("MODEL_METRICS_PATH", ROOT / "models" / "model_metrics.json"))


class RiskModel:
    def __init__(self, model=None, schema=None, metrics=None, threshold=None,
                 low_risk_max=None, medium_risk_max=None):
        self.schema = schema or json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.metrics = metrics or json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        loaded_from_artifact = model is None
        self.model = model if model is not None else joblib.load(MODEL_PATH)
        schema_numeric = [item["name"] for item in self.schema["features"]["numeric"]]
        schema_categorical = [item["name"] for item in self.schema["features"]["categorical"]]
        # The serialized estimator's recorded input columns are authoritative.
        # This also prevents stale schema-only columns from being treated as model inputs.
        self.feature_names = list(getattr(self.model, "feature_names_in_", schema_numeric + schema_categorical))
        if not set(self.feature_names).issubset(set(schema_numeric + schema_categorical)):
            raise ValueError("saved model expects features absent from feature_schema.json")
        self.numeric = [name for name in schema_numeric if name in self.feature_names]
        self.categorical = [name for name in schema_categorical if name in self.feature_names]
        self.threshold = self._range(threshold if threshold is not None else os.getenv(
            "FAILURE_CLASSIFICATION_THRESHOLD", self.metrics["threshold_for_reported_classification_metrics"]),
            "FAILURE_CLASSIFICATION_THRESHOLD")
        self.low_risk_max = self._range(low_risk_max if low_risk_max is not None else os.getenv("LOW_RISK_MAX", "0.30"), "LOW_RISK_MAX")
        self.medium_risk_max = self._range(medium_risk_max if medium_risk_max is not None else os.getenv("MEDIUM_RISK_MAX", "0.60"), "MEDIUM_RISK_MAX")
        if self.low_risk_max >= self.medium_risk_max:
            raise ValueError("LOW_RISK_MAX must be less than MEDIUM_RISK_MAX")
        version_digest = (hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:12]
                          if loaded_from_artifact else self.metrics.get("dataset", {}).get("sha256", "unknown")[:12])
        self.model_version = f"{self.metrics.get('selected_model', 'unknown')}:{version_digest}"

    @staticmethod
    def _range(value, name):
        try:
            result = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a number in [0, 1]") from exc
        if not math.isfinite(result) or not 0 <= result <= 1:
            raise ValueError(f"{name} must be a number in [0, 1]")
        return result

    def predict(self, features):
        if not isinstance(features, dict):
            raise ValueError("features must be an object")
        unknown = set(features) - set(self.feature_names)
        if unknown:
            raise ValueError(f"unknown feature(s): {', '.join(sorted(unknown))}")
        if "event" not in features or not isinstance(features["event"], str) or not features["event"].strip():
            raise ValueError("event is required and must be a non-empty string")
        row = {name: None for name in self.numeric}
        row.update({name: features.get(name) for name in self.categorical})
        for name in self.numeric:
            value = features.get(name)
            if value is None:
                continue  # same null representation expected by the training imputer
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number or null")
            row[name] = float(value)
        probabilities = self.model.predict_proba(pd.DataFrame([row], columns=self.feature_names))[0]
        classes = list(self.model.classes_)
        if 1 not in classes:
            raise RuntimeError("loaded model has no positive failure class (1)")
        probability = float(probabilities[classes.index(1)])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise RuntimeError("model returned an invalid probability")
        risk = "low" if probability < self.low_risk_max else "medium" if probability < self.medium_risk_max else "high"

        # FR15: compute per-feature contributions via leave-one-out perturbation
        contributions = self._compute_contributions(row, probability, classes.index(1))

        return {
            "predicted_failure_probability": probability,
            "predicted_failure": probability >= self.threshold,
            "classification_threshold": self.threshold,
            "risk_level": risk,
            "model_version": self.model_version,
            "missing_features": [name for name in self.numeric if features.get(name) is None],
            "contributions": contributions,
        }

    def _compute_contributions(self, base_row: dict, base_probability: float,
                               positive_class_index: int) -> dict:
        """For each numeric feature, set it to null (median-imputed by the pipeline),
        re-predict, and report delta = base_probability - perturbed_probability.
        Positive delta means the feature INCREASED the risk.
        Returns top 8 contributions by absolute magnitude."""
        deltas = {}
        for name in self.numeric:
            original_value = base_row.get(name)
            if original_value is None:
                # Feature was already null, perturbation would be no-op
                continue
            perturbed = dict(base_row)
            perturbed[name] = None
            try:
                probs = self.model.predict_proba(
                    pd.DataFrame([perturbed], columns=self.feature_names)
                )[0]
                perturbed_prob = float(probs[positive_class_index])
                if math.isfinite(perturbed_prob):
                    deltas[name] = round(base_probability - perturbed_prob, 6)
            except Exception:
                continue

        # Return top 8 by absolute magnitude
        sorted_items = sorted(deltas.items(), key=lambda item: abs(item[1]), reverse=True)[:8]
        return dict(sorted_items)

