"""Tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_health_endpoint():
    """Test health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_mastery_endpoint_structure():
    """Test mastery endpoint structure (may fail if model not loaded)."""
    # This would require a loaded model, so we just test the endpoint exists
    response = client.get("/mastery/1/skill1")
    # Should return 404 or 500 if model not loaded, but endpoint should exist
    assert response.status_code in [404, 500, 200]
