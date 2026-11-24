import pytest
import pandas as pd
import joblib
from core.config import MODEL_PATH
from services.shap_explainer import ShapExplainerService
from services.rag_advisor import RagAdvisorService

@pytest.fixture
def model():
    return joblib.load(MODEL_PATH)

@pytest.fixture
def sample_row():
    return pd.DataFrame([{
        'Age': 22,
        'Gender': 'Female',
        'Country': 'USA',
        'Academic_Level': 'Graduate',
        'Most_Used_Platform': 'YouTube',
        'Purpose_Of_Use': 'Education',
        'Avg_Daily_Usage_Hours': 3.5,
        'Daily_Unlocks': 45,
        'Study_Hours': 5.0,
        'Physical_Activity_Hours': 2.0,
        'Sleep_Hours_Per_Night': 8.0,
        'Stress_Level': 'Low',
        'Grouped_country': 'USA'
    }])

def test_model_inference_bounds(model, sample_row):
    """Verify model prediction output falls within valid mental health score range."""
    prediction = model.predict(sample_row)[0]
    assert isinstance(float(prediction), float)
    assert 1.0 <= float(prediction) <= 10.0

def test_shap_explanation_integrity(sample_row):
    """Verify SHAP explainer returns non-empty sorted feature impacts."""
    explainer = ShapExplainerService()
    contributions = explainer.explain_instance(sample_row)
    assert len(contributions) >= 3
    # Check that highest absolute impact comes first
    assert abs(contributions[0].impact_points) >= abs(contributions[-1].impact_points)

def test_rag_guidelines_retrieval():
    """Verify RAG advisor retrieves valid evidence-backed guidelines."""
    advisor = RagAdvisorService()
    student = {
        'sleep_hours_per_night': 4.0,  # Critical sleep trigger
        'daily_unlocks': 120,          # Critical screen trigger
        'avg_daily_usage_hours': 6.0,
        'physical_activity_hours': 0.2,
        'stress_level': 'Very High'
    }
    plan = advisor.generate_plan(student, score=3.8)
    assert plan.risk_level in ["Severe", "High"]
    assert len(plan.action_items) == 3
    assert any("Sleep" in item.title or "Sleep" in item.target_metric for item in plan.action_items)
