import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from backend.tests.conftest import synthetic_frame
from ml.artifacts import load_bundle, seal_bundle
from ml.data import (
    audit,
    check_partitions,
    partition,
    profile_groups,
    read_data,
    training_baselines,
    validate_frame,
)
from ml.evaluation import cluster_bootstrap, prior_adjust, select_threshold
from ml.explain import Explainer, positive_output
from ml.feature_spec import FEATURE_NAMES, FEATURES, SPEC, TARGET, schema_hash
from ml.sample import SAMPLE_PROFILE
from ml.train import make_pipeline, train


def test_schema_contract():
    assert (
        schema_hash()
        == SPEC["schema_sha256"]
        == "7004d01a613eb80b21011eba113c2c8b82d7c1282f5782daca044ffad2b70a58"
    )
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 21
    assert [f["name"] for f in FEATURES] == FEATURE_NAMES
    assert all(f["default"] is None for f in FEATURES)
    for f in FEATURES:
        if f["options"]:
            assert [o["value"] for o in f["options"]] == list(range(f["minimum"], f["maximum"] + 1))


@pytest.mark.parametrize(
    "column,value",
    [
        ("BMI", 9),
        ("BMI", np.inf),
        ("Age", 3.2),
        ("Sex", 2),
        (TARGET, None),
        ("HighBP", "not-numeric"),
    ],
)
def test_bad_data(frame, column, value):
    broken = frame.copy().astype(object)
    broken.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_frame(broken)


def test_data_missing_columns_and_classes(frame, tmp_path):
    with pytest.raises(ValueError):
        validate_frame(frame.drop(columns="BMI"))
    with pytest.raises(ValueError):
        validate_frame(frame.assign(extra=1))
    with pytest.raises(ValueError):
        validate_frame(frame.assign(Diabetes_binary=1))
    with pytest.raises(ValueError):
        validate_frame(frame.assign(BMI=np.nan))
    path = tmp_path / "duplicate.csv"
    path.write_text("BMI,BMI\n20,20\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_data(path)


def test_imputation_training_only(frame):
    train_frame = frame.iloc[:400].copy()
    train_frame.loc[0, "BMI"] = np.nan
    train_frame.loc[1, "HighBP"] = np.nan
    validated = validate_frame(train_frame)
    with pytest.raises(ValueError):
        validate_frame(train_frame, missing_policy="error")
    pipeline = make_pipeline(trees=5).fit(validated[FEATURE_NAMES], validated[TARGET])
    assert (
        pipeline.named_steps["imputer"].named_transformers_["impute_BMI"].statistics_[0]
        == train_frame.BMI.median()
    )
    original = pipeline.named_steps["scaler"].mean_.copy()
    altered = frame.iloc[400:].copy().assign(BMI=100)
    pipeline.predict_proba(altered[FEATURE_NAMES])
    np.testing.assert_array_equal(pipeline.named_steps["scaler"].mean_, original)
    baseline = training_baselines(train_frame)
    assert baseline["features"]["BMI"]["mean"] == pytest.approx(train_frame.BMI.mean())


def test_audit_and_disjoint_partitions(frame):
    report = audit(frame, "test")
    assert report["mixed_label_profiles"] >= 1 and report["exact_duplicate_rows"] >= 1
    parts, info = partition(frame, "test", 42)
    groups = profile_groups(frame)
    y = frame[TARGET].to_numpy()
    check_partitions(parts, y, groups)
    assert info["profiles_disjoint"]
    tr = parts["train"]
    for fit, valid in StratifiedGroupKFold(3, shuffle=True, random_state=42).split(
        frame.iloc[tr], y[tr], groups[tr]
    ):
        assert not set(groups[tr][fit]) & set(groups[tr][valid])
    broken = {k: v.copy() for k, v in parts.items()}
    broken["test"][0] = broken["train"][0]
    with pytest.raises(ValueError):
        check_partitions(broken, y, groups)


def test_saved_split_rejects_wrong_dataset(frame, tmp_path):
    _, info = partition(frame, "hash", 42)
    path = tmp_path / "split.json"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        partition(frame, "other-hash", 42, path)


def test_threshold_constraint_ties_and_boundary():
    y = np.array([0, 1, 0, 1])
    p = np.array([0.1, 0.4, 0.4, 0.8])
    chosen = select_threshold(y, p, 1)
    assert chosen["value"] == 0.4 and chosen["selection_precision"] == pytest.approx(2 / 3)
    assert np.sum((p >= chosen["value"]) & (y == 1)) == 2
    assert select_threshold(y, np.full(4, 0.5), 0.8)["all_positive"]
    assert select_threshold(y, np.array([0, 0, 1, 1]), 1)["value"] == 0
    # Independently enumerate all unique-score/boundary candidates and tie order.
    rng = np.random.default_rng(9)
    for _ in range(20):
        p = np.round(rng.random(4), 1)
        candidates = []
        for t in np.unique(np.r_[0, p, 1]):
            pred = p >= t
            tp = np.sum(pred & (y == 1))
            rec = tp / 2
            if rec >= 0.5:
                candidates.append((tp / pred.sum(), rec, t))
        expected = max(candidates)
        got = select_threshold(y, p, 0.5)
        assert (got["selection_precision"], got["selection_recall"], got["value"]) == expected


@pytest.mark.parametrize("target", [0, -0.1, 1.1, np.nan])
def test_threshold_invalid_targets(target):
    with pytest.raises(ValueError):
        select_threshold(np.array([0, 1]), np.array([0.2, 0.8]), target)


def test_threshold_absent_class_and_bad_scores():
    with pytest.raises(ValueError):
        select_threshold(np.array([1, 1]), np.array([0.2, 0.8]), 0.8)
    with pytest.raises(ValueError):
        select_threshold(np.array([0, 1]), np.array([0.2, np.nan]), 0.8)


def test_prior_adjustment():
    p = np.array([0, 0.1, 0.5, 0.9, 1])
    np.testing.assert_allclose(prior_adjust(p, 0.5, 0.5), p, atol=1e-15)
    adjusted = prior_adjust(p, 0.5, 0.1)
    assert adjusted[0] == 0 and adjusted[-1] == 1 and adjusted[2] == pytest.approx(0.1)
    assert np.all(np.diff(adjusted) > 0)
    np.testing.assert_array_equal(p >= 0.3, adjusted >= prior_adjust(0.3, 0.5, 0.1))
    for source, target in [(0, 0.1), (0.5, 1), (np.nan, 0.2)]:
        with pytest.raises(ValueError):
            prior_adjust(p, source, target)
    with pytest.raises(ValueError):
        prior_adjust([1.2], 0.5, 0.1)


def test_artifact_roundtrip_and_shap(bundle_path):
    bundle = load_bundle(bundle_path)
    frame = pd.DataFrame([SAMPLE_PROFILE], columns=FEATURE_NAMES)
    values, expected, p = Explainer(bundle["base"]).explain(frame)
    np.testing.assert_allclose(expected + values.sum(axis=1), p, atol=1e-6)
    np.testing.assert_array_equal(
        bundle["model"].predict_proba(frame),
        joblib.load(bundle_path / "model.joblib").predict_proba(frame),
    )
    assert bundle["metadata"]["fixture"] is True


@pytest.mark.parametrize("mode", ["list", "2d", "3d"])
def test_shap_adapters(mode):
    positive = np.arange(21, dtype=float)[None, :]
    values = (
        [-positive, positive]
        if mode == "list"
        else positive
        if mode == "2d"
        else np.stack([-positive, positive], axis=2)
    )
    actual, expected = positive_output(values, [0.3, 0.7], [0, 1], 21)
    np.testing.assert_array_equal(actual, positive)
    assert expected == 0.7


def test_invalid_shap_shapes():
    with pytest.raises(ValueError):
        positive_output(np.ones(21), 0.5, [0, 1], 21)
    with pytest.raises(ValueError):
        positive_output(np.ones((1, 20)), 0.5, [0, 1], 21)
    with pytest.raises(ValueError):
        positive_output(np.ones((1, 21)), 0.5, [1, 0], 21)


def test_tamper_and_compatibility_rejected(bundle_path, tmp_path):
    directory = tmp_path / "copy"
    shutil.copytree(bundle_path, directory)
    (directory / "metrics.json").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_bundle(directory)
    shutil.copy(bundle_path / "metrics.json", directory / "metrics.json")
    manifest = json.loads((directory / "artifact_manifest.json").read_text())
    manifest["dependencies"]["scikit-learn"] = "0.0"
    (directory / "artifact_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="versions differ"):
        load_bundle(directory)


def test_wrong_base_model_rejected_even_with_resealed_hashes(bundle_path, tmp_path, frame):
    directory = tmp_path / "copy"
    shutil.copytree(bundle_path, directory)
    wrong = make_pipeline(seed=999, trees=5).fit(frame[FEATURE_NAMES], frame[TARGET])
    joblib.dump(wrong, directory / "base_model.joblib")
    seal_bundle(directory)
    with pytest.raises(ValueError, match="differs"):
        load_bundle(directory)


def test_invalid_training_configuration(tmp_path):
    with pytest.raises(ValueError):
        train(tmp_path / "no.csv", tmp_path, recall_target=1.2)


def test_degenerate_bootstrap_and_missing_subgroup_summary(frame):
    result = cluster_bootstrap(
        np.array([0, 1, 0, 1]), np.zeros(4), np.arange(4), 0.5, 42, repeats=30
    )
    assert result["precision"] is None
    assert result["recall"] == [0.0, 0.0]
    changed = frame.copy()
    changed.loc[changed[TARGET] == 1, "BMI"] = np.nan
    result = training_baselines(changed)
    assert result["by_class"]["1"]["BMI"]["mean"] is None
    json.dumps(result, allow_nan=False)


def test_isotonic_training_roundtrip(tmp_path):
    csv = tmp_path / "synthetic-isotonic.csv"
    synthetic_frame(n=7200).to_csv(csv, index=False)
    directory = train(
        csv,
        tmp_path / "artifacts",
        candidates=1,
        folds=2,
        jobs=1,
        trees=5,
        calibration="isotonic",
        fixture=True,
        version="synthetic-isotonic-only",
    )
    bundle = load_bundle(directory)
    assert bundle["metadata"]["calibration"]["method"] == "isotonic"
    scores = bundle["model"].predict_proba(pd.DataFrame([SAMPLE_PROFILE], columns=FEATURE_NAMES))
    assert np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))
