import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from ml.feature_spec import FEATURES, TARGET
from ml.train import train


def synthetic_frame(n=600, seed=5):
    """Synthetic software-test data; never used as the application's real model."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            f["name"]: rng.integers(f["minimum"], f["maximum"] + 1, size=n)
            if f["dtype"] == "integer"
            else rng.uniform(18, 45, n)
            for f in FEATURES
        }
    )
    score = 0.07 * (frame.BMI - 28) + 0.8 * frame.HighBP + 0.2 * frame.Age - 1.8
    frame[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)
    # One identical and one mixed-label profile exercise conservative grouping.
    frame = pd.concat([frame, frame.iloc[[0, 1]]], ignore_index=True)
    frame.loc[len(frame) - 1, TARGET] = 1 - frame.loc[1, TARGET]
    return frame


@pytest.fixture(scope="session")
def frame():
    return synthetic_frame()


@pytest.fixture(scope="session")
def bundle_path(tmp_path_factory, frame):
    root = tmp_path_factory.mktemp("synthetic-model")
    data = root / "synthetic.csv"
    frame.to_csv(data, index=False)
    return train(
        data,
        root / "artifacts",
        candidates=1,
        folds=2,
        jobs=1,
        trees=12,
        fixture=True,
        version="synthetic-test-only",
    )


@pytest.fixture(scope="session")
def client(bundle_path):
    app = create_app(Settings(artifacts_dir=bundle_path))
    with TestClient(app) as client:
        yield client


@pytest.fixture(scope="session")
def bundle_meta(bundle_path):
    return json.loads((bundle_path / "model_metadata.json").read_text())
