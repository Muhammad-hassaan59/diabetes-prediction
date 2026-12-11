import json
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.schemas import PredictionRequest
from ml.feature_spec import FEATURE_NAMES, FEATURES
from ml.sample import SAMPLE_PROFILE


@pytest.mark.parametrize("feature", FEATURES, ids=lambda f: f["name"])
def test_all_field_boundaries(feature):
    for value in [feature["minimum"], feature["maximum"]]:
        assert PredictionRequest(**{**SAMPLE_PROFILE, feature["name"]: value})
    for value in [feature["minimum"] - 1, feature["maximum"] + 1, True, "1", None, np.inf, np.nan]:
        with pytest.raises(ValidationError):
            PredictionRequest(**{**SAMPLE_PROFILE, feature["name"]: value})
    if feature["dtype"] == "integer":
        with pytest.raises(ValidationError):
            PredictionRequest(**{**SAMPLE_PROFILE, feature["name"]: 1.0})


def test_endpoint_contract(client):
    for path in ["/health", "/ready", "/metadata", "/version", "/openapi.json", "/docs"]:
        assert client.get(path).status_code == 200
    meta = client.get("/metadata").json()
    assert meta["feature_names"] == FEATURE_NAMES and meta["fixture"] is True
    assert all(f["default"] is None for f in meta["features"])
    schema = client.get("/openapi.json").json()["components"]["schemas"]["PredictionRequest"]
    assert len(schema["required"]) == 21 and schema["additionalProperties"] is False
    response = client.post("/predict", json=SAMPLE_PROFILE)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == int(data["probability"] >= data["threshold"]["value"])
    assert len(data["explanation"]["contributions"]) == 21
    assert data["adjusted_probability"] is None
    assert data["request_id"] == response.headers["x-request-id"]
    assert response.headers["cache-control"] == "no-store"
    assert all(c["value"] > 0 for c in data["explanation"]["top_positive"])
    assert all(c["value"] < 0 for c in data["explanation"]["top_negative"])
    assert abs(data["explanation"]["additivity_residual"]) < 1e-6


def test_errors_do_not_echo_inputs(client):
    secret = "SENSITIVE_SAMPLE_923140000000"
    for payload in [{**SAMPLE_PROFILE, "BMI": secret}, {**SAMPLE_PROFILE, "secret": secret}, {}]:
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
        assert secret not in response.text and '"input"' not in response.text
        assert response.json()["error"]["code"] == "validation_error"
    assert client.post("/predict", content="{bad json").status_code == 422


def test_cors(client):
    for origin, allowed in [("http://localhost:5173", True), ("https://unexpected.invalid", False)]:
        response = client.options(
            "/predict", headers={"Origin": origin, "Access-Control-Request-Method": "POST"}
        )
        assert (response.headers.get("access-control-allow-origin") == origin) == allowed
    with pytest.raises(ValidationError):
        Settings(cors_origins=["*"])


def test_body_limit_and_logs(client):
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    logger = logging.getLogger("diabetes.requests")
    handler = Capture()
    logger.addHandler(handler)
    try:
        response = client.post("/predict", content="x" * 20000)
        assert response.status_code == 413
        client.post("/predict", json=SAMPLE_PROFILE)
    finally:
        logger.removeHandler(handler)
    assert records
    for record in records:
        assert set(json.loads(record)) == {"event", "request_id", "route", "status", "duration_ms"}
        assert "29.5" not in record and "BMI" not in record


def test_capacity_backpressure(client):
    service = client.app.state.service
    service.capacity.acquire()
    service.capacity.acquire()
    try:
        response = client.post("/predict", json=SAMPLE_PROFILE)
        assert response.status_code == 503 and response.headers["retry-after"] == "2"
    finally:
        service.capacity.release()
        service.capacity.release()


def test_missing_artifacts_fail_startup(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m ml.train"):
        with TestClient(create_app(Settings(artifacts_dir=tmp_path))):
            pass
