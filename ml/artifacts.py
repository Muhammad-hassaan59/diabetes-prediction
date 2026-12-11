"""Atomic exports and fail-closed loading of trusted, hash-checked model bundles."""

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import joblib
import numpy as np

from ml.data import file_sha256
from ml.feature_spec import FEATURE_NAMES, SPEC, schema_hash

COMPAT_PACKAGES = ["scikit-learn", "numpy", "scipy", "pandas", "joblib", "shap"]
REQUIRED = {
    "model.joblib",
    "base_model.joblib",
    "scaler.joblib",
    "imputer.joblib",
    "feature_spec.json",
    "feature_names.json",
    "model_metadata.json",
    "baselines.json",
    "metrics.json",
    "data_report.json",
    "split_manifest.json",
    "global_feature_importance.json",
}


def dependencies():
    return {name: importlib.metadata.version(name) for name in COMPAT_PACKAGES}


def pipeline_signature(pipeline):
    """Hash meaningful fitted arrays, avoiding pickle memoization/tree-struct padding."""
    digest = hashlib.sha256()
    forest = pipeline.named_steps["classifier"]
    digest.update(json.dumps(forest.get_params(), sort_keys=True).encode())
    arrays = [pipeline.named_steps["scaler"].mean_, pipeline.named_steps["scaler"].scale_]
    arrays += [
        pipeline.named_steps["imputer"].named_transformers_[f"impute_{name}"].statistics_
        for name in FEATURE_NAMES
    ]
    for estimator in forest.estimators_:
        tree = estimator.tree_
        arrays.extend(
            [
                tree.children_left,
                tree.children_right,
                tree.feature,
                tree.threshold,
                tree.value,
                tree.weighted_n_node_samples,
                tree.missing_go_to_left,
            ]
        )
    for array in arrays:
        array = np.ascontiguousarray(array)
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def write_json(path: Path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def seal_bundle(directory: Path):
    write_json(
        directory / "artifact_manifest.json",
        {
            "format_version": 1,
            "python_minor": ".".join(platform.python_version_tuple()[:2]),
            "dependencies": dependencies(),
            "schema_sha256": schema_hash(),
            "files": {
                p.name: file_sha256(p)
                for p in sorted(directory.iterdir())
                if p.is_file() and p.name != "artifact_manifest.json"
            },
        },
    )


def resolve_directory(path: Path) -> Path:
    if (path / "artifact_manifest.json").is_file():
        return path
    if (path / "latest.json").is_file():
        version = json.loads((path / "latest.json").read_text())["version"]
        if not isinstance(version, str) or Path(version).name != version or version in {".", ".."}:
            raise ValueError("Invalid artifact version pointer.")
        return path / version
    raise FileNotFoundError(
        f"No model bundle in {path}. Run python -m ml.train --data-path data/diabetes_binary_5050split_health_indicators_BRFSS2015.csv"
    )


def load_bundle(path: Path) -> dict:
    directory = resolve_directory(path)
    manifest = json.loads((directory / "artifact_manifest.json").read_text())
    if manifest.get("format_version") != 1 or manifest["schema_sha256"] != schema_hash():
        raise ValueError("Artifact format or schema mismatch; retrain with this source revision.")
    if manifest["python_minor"] != ".".join(platform.python_version_tuple()[:2]):
        raise ValueError("Artifact Python major/minor differs; use Python 3.11 and the lock file.")
    if manifest["dependencies"] != dependencies():
        raise ValueError(
            "ML dependency versions differ. Install the provided requirements.lock.txt."
        )
    if not REQUIRED <= manifest["files"].keys():
        raise ValueError("Artifact manifest is missing required files.")
    for name, digest in manifest["files"].items():
        if Path(name).name != name or not (directory / name).is_file():
            raise ValueError("Invalid or missing artifact file.")
        if file_sha256(directory / name) != digest:
            raise ValueError(f"Artifact hash mismatch: {name}")

    # Hashes detect corruption, not malicious replacement: directory must be trusted.
    def read(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    if read("feature_names.json") != FEATURE_NAMES or read("feature_spec.json") != SPEC:
        raise ValueError("Artifact feature contract differs from application code.")
    model = joblib.load(directory / "model.joblib")
    base = joblib.load(directory / "base_model.joblib")
    scaler = joblib.load(directory / "scaler.joblib")
    metadata = read("model_metadata.json")
    if list(model.classes_) != [0, 1] or list(base.classes_) != [0, 1]:
        raise ValueError("Artifact class labels mismatch.")
    if model.n_features_in_ != len(FEATURE_NAMES) or list(base.feature_names_in_) != FEATURE_NAMES:
        raise ValueError("Artifact feature dimensions/order mismatch.")
    embedded = model.calibrated_classifiers_[0].estimator.estimator
    if pipeline_signature(base) != pipeline_signature(embedded):
        raise ValueError("Exported SHAP model differs from the calibrated base estimator.")
    if not np.array_equal(scaler.mean_, base.named_steps["scaler"].mean_) or not np.array_equal(
        scaler.scale_, base.named_steps["scaler"].scale_
    ):
        raise ValueError("Exported scaler differs from the inference pipeline.")
    threshold = metadata["threshold"]
    if (
        not 0 <= threshold["value"] <= 1
        or threshold["operator"] != ">="
        or threshold["score_space"] != "calibrated_source_probability"
    ):
        raise ValueError("Invalid threshold semantics in model metadata.")
    return {
        "path": directory,
        "model": model,
        "base": base,
        "metadata": metadata,
        "metrics": read("metrics.json"),
        "baselines": read("baselines.json"),
        "importance": read("global_feature_importance.json"),
    }
