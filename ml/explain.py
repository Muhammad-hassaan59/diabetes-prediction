"""Tree SHAP in uncalibrated positive-class Random Forest probability units."""

import numpy as np
import shap


def positive_output(values, expected, classes, n_features):
    classes = list(classes)
    if classes != [0, 1]:
        raise ValueError("Only binary models with ordered classes [0, 1] are supported.")
    positive_index = classes.index(1)
    if isinstance(values, list):
        contributions = np.asarray(values[positive_index])
    else:
        values = np.asarray(values)
        if values.ndim == 3:
            if values.shape[-1] != len(classes):
                raise ValueError("Unknown SHAP output class axis.")
            contributions = values[:, :, positive_index]
        elif values.ndim == 2:
            contributions = values
        else:
            raise ValueError("Unknown SHAP output shape.")
    if contributions.ndim != 2 or contributions.shape[1] != n_features:
        raise ValueError("SHAP feature dimensions disagree with the model.")
    base = np.asarray(expected)
    base = float(base.ravel()[positive_index] if base.size > 1 else base.item())
    return contributions, base


class Explainer:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.forest = pipeline.named_steps["classifier"]
        self.explainer = shap.TreeExplainer(
            self.forest, model_output="raw", feature_perturbation="tree_path_dependent"
        )

    def explain(self, frame):
        transformed = self.pipeline[:-1].transform(frame)
        values = self.explainer.shap_values(transformed, check_additivity=True)
        contributions, expected = positive_output(
            values, self.explainer.expected_value, self.forest.classes_, transformed.shape[1]
        )
        output = self.forest.predict_proba(transformed)[:, 1]
        if not np.allclose(expected + contributions.sum(axis=1), output, atol=1e-6, rtol=1e-5):
            raise ValueError("SHAP additivity check failed for the explained base model.")
        return contributions, expected, output
