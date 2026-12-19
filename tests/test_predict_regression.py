import pytest
from fastapi.testclient import TestClient

from core.config import API_KEY
from main import app

client = TestClient(app)

FIXED_PREDICT_CASES = [
    {
        "name": "balanced_student",
        "payload": {
            "age": 21,
            "gender": "Male",
            "country": "India",
            "academic_level": "Undergraduate",
            "most_used_platform": "YouTube",
            "purpose_of_use": "Education",
            "avg_daily_usage_hours": 2.5,
            "daily_unlocks": 70,
            "study_hours": 5.5,
            "physical_activity_hours": 1.5,
            "sleep_hours_per_night": 8.0,
            "stress_level": "Low",
        },
        "expected_score": 7.78,
        "expected_risk": "Thriving",
        "expect_warnings": False,
    },
    {
        "name": "exam_burnout",
        "payload": {
            "age": 22,
            "gender": "Female",
            "country": "India",
            "academic_level": "Graduate",
            "most_used_platform": "Instagram",
            "purpose_of_use": "Entertainment",
            "avg_daily_usage_hours": 7.5,
            "daily_unlocks": 215,
            "study_hours": 7.5,
            "physical_activity_hours": 0.2,
            "sleep_hours_per_night": 4.5,
            "stress_level": "Very High",
        },
        "expected_score": 5.00,
        "expected_risk": "High",
        "expect_warnings": False,
    },
    {
        "name": "screen_overload",
        "payload": {
            "age": 20,
            "gender": "Male",
            "country": "USA",
            "academic_level": "Undergraduate",
            "most_used_platform": "TikTok",
            "purpose_of_use": "Entertainment",
            "avg_daily_usage_hours": 8.5,
            "daily_unlocks": 240,
            "study_hours": 2.5,
            "physical_activity_hours": 0.5,
            "sleep_hours_per_night": 5.5,
            "stress_level": "High",
        },
        "expected_score": 5.22,
        "expected_risk": "High",
        "expect_warnings": False,
    },
    {
        "name": "sleep_deprived",
        "payload": {
            "age": 21,
            "gender": "Female",
            "country": "UK",
            "academic_level": "Undergraduate",
            "most_used_platform": "YouTube",
            "purpose_of_use": "Education",
            "avg_daily_usage_hours": 2.0,
            "daily_unlocks": 85,
            "study_hours": 5.0,
            "physical_activity_hours": 1.2,
            "sleep_hours_per_night": 4.0,
            "stress_level": "High",
        },
        "expected_score": 8.07,
        "expected_risk": "Thriving",
        "expect_warnings": False,
    },
    {
        "name": "out_of_range_age_and_screen",
        "payload": {
            "age": 16,
            "gender": "Male",
            "country": "Canada",
            "academic_level": "High School",
            "most_used_platform": "Instagram",
            "purpose_of_use": "Entertainment",
            "avg_daily_usage_hours": 9.5,
            "daily_unlocks": 150,
            "study_hours": 4.0,
            "physical_activity_hours": 1.0,
            "sleep_hours_per_night": 7.0,
            "stress_level": "Medium",
        },
        "expected_score": 5.32,
        "expected_risk": "High",
        "expect_warnings": True,
    },
]


@pytest.mark.parametrize("case", FIXED_PREDICT_CASES, ids=[str(c["name"]) for c in FIXED_PREDICT_CASES])
def test_predict_regression_five_fixed_inputs(case):
    """Regression test across 5 fixed student profiles with exact score (+/-0.01) and risk_level."""
    response = client.post("/predict", json=case["payload"])
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_mental_health_score"] == pytest.approx(case["expected_score"], abs=0.01)
    assert data["risk_level"] == case["expected_risk"]
    assert len(data["feature_contributions"]) > 0
    assert len(data["wellness_action_plan"]["cited_source_ids"]) == 3
    assert len(data["wellness_action_plan"]["action_items"]) == 3
    if case["expect_warnings"]:
        assert len(data["range_warnings"]) >= 1
    else:
        assert data["range_warnings"] == []


def test_401_does_not_leak_api_key():
    """Verify 401 responses never expose the configured admin key."""
    response = client.get("/api/benchmark-sql")
    assert response.status_code == 401
    assert API_KEY not in response.text


def test_recent_assessments_requires_admin_key_and_caps_limit():
    """Verify /api/assessments/recent requires X-API-KEY and enforces limit <= 50."""
    unauth = client.get("/api/assessments/recent")
    assert unauth.status_code == 401
    assert API_KEY not in unauth.text

    too_high = client.get("/api/assessments/recent?limit=100", headers={"X-API-KEY": API_KEY})
    assert too_high.status_code == 422

    ok = client.get("/api/assessments/recent?limit=5", headers={"X-API-KEY": API_KEY})
    assert ok.status_code == 200
    assert isinstance(ok.json(), list)
    assert len(ok.json()) <= 5
