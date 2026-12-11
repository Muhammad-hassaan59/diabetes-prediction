"""Real-artifact API smoke check without a listening network server."""

from fastapi.testclient import TestClient

from backend.app.main import create_app
from ml.sample import SAMPLE_PROFILE


def main():
    with TestClient(create_app()) as client:
        assert client.get("/ready").status_code == 200
        response = client.post("/predict", json=SAMPLE_PROFILE)
        assert response.status_code == 200, response.text
        result = response.json()
        assert len(result["explanation"]["contributions"]) == 21
        assert abs(result["explanation"]["additivity_residual"]) < 1e-6
        assert client.post("/predict", json={"BMI": 1}).status_code == 422
        print(f"API smoke passed for {result['model_version']}.")


if __name__ == "__main__":
    main()
