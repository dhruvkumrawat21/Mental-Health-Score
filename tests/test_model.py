import pytest
import pandas as pd
import joblib
from core.config import MODEL_PATH
from models.schemas import FeatureContribution
from services.shap_explainer import ShapExplainerService
from services.rag_advisor import RagAdvisorService
from services.rag_evaluator import evaluate_rag_pipeline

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
    assert plan.grounding_score is not None and plan.grounding_score > 0.0

def test_shap_driven_rag_ranking():
    """Verify top negative SHAP driver is ranked Step #1 in retrieved RAG plan."""
    advisor = RagAdvisorService()
    student = {
        'sleep_hours_per_night': 5.0,
        'daily_unlocks': 95,
        'avg_daily_usage_hours': 8.0,
        'physical_activity_hours': 0.2,
        'stress_level': 'Very High'
    }
    shap_contribs = [
        FeatureContribution(
            feature='Avg_Daily_Usage_Hours',
            impact_points=-1.20,
            direction='negative',
            insight='High screen time reduced wellness.'
        ),
        FeatureContribution(
            feature='Sleep_Hours_Per_Night',
            impact_points=-0.15,
            direction='negative',
            insight='Low sleep reduced wellness.'
        ),
    ]
    plan = advisor.generate_plan(student, score=4.9, shap_contributions=shap_contribs)
    assert plan.action_items[0].target_metric == 'Avg_Daily_Usage_Hours'
    assert advisor._passes_safety_guardrails(plan.clinical_summary)

def test_rag_evaluation_pipeline():
    """Verify automated RAG Triad evaluation passes retrieval, grounding, and safety benchmarks."""
    report = evaluate_rag_pipeline(use_llm_judge=False)
    assert report["total_cases"] >= 5
    assert report["retrieval_hit_at_3"] >= 0.8
    assert report["shap_alignment_rate"] >= 0.8
    assert report["safety_pass_rate"] == 1.0
    assert report["avg_grounding_score"] >= 0.5
