"""Smoke tests: the suite runs and the app answers."""

from fastapi.testclient import TestClient

from neuronlab_api.main import app

client = TestClient(app)


def test_dummy() -> None:
    """Placeholder test so `pytest` has something to collect."""
    assert True


def test_health() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": "0.1.0"}
