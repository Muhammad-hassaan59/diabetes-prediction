import threading

import numpy as np
import pandas as pd

from ml.artifacts import load_bundle
from ml.explain import Explainer
from ml.feature_spec import FEATURE_NAMES, FEATURES, SPEC, schema_hash
from ml.sample import SAMPLE_PROFILE

DISCLAIMER = "Educational research tool. This score reflects patterns in historical survey data; it is not a diagnosis or a validated estimate of your future diabetes risk."


class PredictionService:
    def __init__(self, settings):
        self.bundle = load_bundle(settings.artifacts_dir)
        self.meta = self.bundle["metadata"]
        self.explainer = Explainer(self.bundle["base"])
        self.capacity = threading.BoundedSemaphore(settings.max_concurrent_predictions)
        sample = pd.DataFrame([SAMPLE_PROFILE], columns=FEATURE_NAMES)
        _, _, base_probability = self.explainer.explain(sample)
        embedded = self.bundle["model"].calibrated_classifiers_[0].estimator
        if not np.allclose(embedded.predict_proba(sample)[:, 1], base_probability, atol=1e-12):
            raise ValueError("Calibration and SHAP refer to different base estimators.")
        self.bundle["model"].predict_proba(sample)

    def metadata(self):
        return {
            "model_version": self.meta["model_version"],
            "schema_version": SPEC["schema_version"],
            "schema_sha256": schema_hash(),
            "features": FEATURES,
            "feature_names": FEATURE_NAMES,
            "groups": SPEC["groups"],
            "sample_profile": SAMPLE_PROFILE,
            "threshold": self.meta["threshold"],
            "baselines": self.bundle["baselines"],
            "global_importance": self.bundle["importance"],
            "test_metrics": self.bundle["metrics"],
            "calibration": self.meta["calibration"],
            "target": self.meta["target"],
            "limitations": self.meta["limitations"],
            "disclaimer": DISCLAIMER,
            "dataset": "CDC BRFSS 2015 • processed publisher CSV",
            "fixture": self.meta["fixture"],
        }

    def predict(self, values, request_id):
        frame = pd.DataFrame([values], columns=FEATURE_NAMES)
        probability = float(self.bundle["model"].predict_proba(frame)[0, 1])
        contributions, expected, outputs = self.explainer.explain(frame)
        base_probability = float(outputs[0])
        items = [
            {
                "feature": f["name"],
                "label": f["label"],
                "raw_value": values[f["name"]],
                "value": float(v),
                "direction": "increases" if v > 0 else "decreases" if v < 0 else "neutral",
            }
            for f, v in zip(FEATURES, contributions[0], strict=True)
        ]
        prediction = int(probability >= self.meta["threshold"]["value"])
        return {
            "request_id": request_id,
            "model_version": self.meta["model_version"],
            "prediction": prediction,
            "prediction_label": (
                "Elevated risk pattern detected"
                if prediction == 1
                else "No elevated risk pattern detected"
            ),
            "base_probability": base_probability,
            "probability": probability,
            "adjusted_probability": None,
            "adjustment": {
                "status": "unavailable",
                "reason": "No independently justified target-population prior is configured.",
                "source_prior": self.meta["calibration"]["source_prior"],
            },
            "threshold": self.meta["threshold"],
            "input": values,
            "explanation": {
                "explained_model": "uncalibrated_random_forest",
                "output_space": "base_probability",
                "units": "probability_points",
                "expected_value": expected,
                "model_output": base_probability,
                "contributions": items,
                "top_positive": sorted(
                    (i for i in items if i["value"] > 0), key=lambda i: -i["value"]
                )[:5],
                "top_negative": sorted(
                    (i for i in items if i["value"] < 0), key=lambda i: i["value"]
                )[:5],
                "additivity_residual": float(expected + contributions[0].sum() - base_probability),
            },
            "warnings": self.meta["limitations"],
        }
