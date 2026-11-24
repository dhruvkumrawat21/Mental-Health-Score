import pytest
from fastapi.testclient import TestClient
from main import app
from core.config import API_KEY

client = TestClient(app)

valid_payload = {
    "age": 21,
    "gender": "Male",
    "country": "India",
    "academic_level": "Undergraduate",
    "most_used_platform": "Instagram",
    "purpose_of_use": "Entertainment",
    "avg_daily_usage_hours": 4.5,
    "daily_unlocks": 80,
    "study_hours": 4.0,
    "physical_activity_hours": 1.5,
    "sleep_hours_per_night": 7.0,
    "stress_level": "Medium"
}

def test_health_check():
    """Verify system health, DB connection, and model loading."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["database_connected"] is True
    assert data["model_loaded"] is True
    assert data["version"] == "2.0.0"

def test_predict_success():
    """Verify successful inference with SHAP explanations and RAG action plan."""
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    data = response.json()
    
    # Check score bounds
    assert 1.0 <= data["predicted_mental_health_score"] <= 10.0
    assert data["risk_level"] in ["Severe", "High", "Moderate", "Thriving"]
    assert data["assessment_id"] is not None
    
    # Check SHAP feature attributions
    assert len(data["feature_contributions"]) > 0
    assert "feature" in data["feature_contributions"][0]
    assert "impact_points" in data["feature_contributions"][0]

    # Check RAG wellness plan
    assert "wellness_action_plan" in data
    assert len(data["wellness_action_plan"]["action_items"]) > 0
    assert len(data["wellness_action_plan"]["grounded_guidelines"]) > 0

def test_predict_validation_error_negative_age():
    """Verify Pydantic rejects invalid age under boundary (< 10)."""
    invalid = valid_payload.copy()
    invalid["age"] = 5
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422

def test_predict_validation_error_excessive_sleep():
    """Verify Pydantic rejects invalid sleep over boundary (> 24 hrs)."""
    invalid = valid_payload.copy()
    invalid["sleep_hours_per_night"] = 28.0
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422

def test_sql_benchmark_unauthorized():
    """Verify protected benchmark route requires valid API key header."""
    response = client.get("/api/benchmark-sql")
    assert response.status_code == 401

def test_sql_benchmark_authorized():
    """Verify protected benchmark route executes with valid API key header."""
    response = client.get("/api/benchmark-sql", headers={"X-API-KEY": API_KEY})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "SEARCH TABLE USING INDEX" in data["indexed_query"]["plan_type"]
    assert "SCAN TABLE" in data["unindexed_query"]["plan_type"]
