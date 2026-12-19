import numpy as np
import pytest
import pandas as pd
import joblib
from core.config import DATABASE_URL, GEMINI_API_KEY, MODEL_PATH
from models.schemas import FeatureContribution
from retrain_model import train_and_evaluate
from services.llm_client import FakeLLMClient, get_default_llm_client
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
    assert len(plan.cited_source_ids) == 3
    assert any("Sleep" in item.title or "Sleep" in item.target_metric for item in plan.action_items)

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
    assert report["source_ids_present_rate"] == 1.0


def test_isolation_from_production_db_and_live_gemini():
    """Verify tests run against an isolated temp SQLite DB and never use live Gemini."""
    assert "wellness_intelligence.db" not in DATABASE_URL
    assert "test_wellness.db" in DATABASE_URL
    assert GEMINI_API_KEY == ""
    assert get_default_llm_client() is None


def test_model_retrain_both_split_modes():
    """Verify default 80/20 split reproduces 0.8603 R2 / 0.3802 MAE and --grouped-split removes duplicate feature overlap."""
    _, default_metrics = train_and_evaluate(run_cv=False, grouped_split=False)
    assert default_metrics["leakage_check"]["index_overlap"] == 0
    assert abs(default_metrics["test_r2"] - 0.8603) < 0.005
    assert abs(default_metrics["test_mae"] - 0.3802) < 0.005
    assert default_metrics["test_rmse"] <= 0.55

    _, grouped_metrics = train_and_evaluate(run_cv=False, grouped_split=True)
    assert grouped_metrics["leakage_check"]["index_overlap"] == 0
    assert grouped_metrics["leakage_check"]["feature_row_overlap"] == 0
    assert grouped_metrics["test_r2"] >= 0.84
    assert grouped_metrics["test_rmse"] <= 0.55


def test_shap_matches_own_prediction_and_input(sample_row):
    """Verify SHAP additivity matches the model prediction and insights match the input row."""
    explainer = ShapExplainerService()
    row_a = sample_row.copy()
    row_b = sample_row.copy()
    row_b["Sleep_Hours_Per_Night"] = 4.5
    row_b["Avg_Daily_Usage_Hours"] = 8.0
    row_b["Daily_Unlocks"] = 220

    for row in (row_a, row_b):
        transformed = explainer.preprocessor.transform(row)
        raw_shap = explainer.explainer.shap_values(transformed)[0]
        base_val = float(np.asarray(explainer.explainer.expected_value).reshape(-1)[0])
        pred_val = float(explainer.pipeline.predict(row)[0])
        assert np.isclose(base_val + float(np.sum(raw_shap)), pred_val, atol=1e-3)

    contrib_a = explainer.explain_instance(row_a)
    contrib_b = explainer.explain_instance(row_b)
    assert [(c.feature, c.impact_points) for c in contrib_a] != [
        (c.feature, c.impact_points) for c in contrib_b
    ]

    for c in contrib_b:
        if c.feature in row_b.columns:
            assert str(row_b.iloc[0][c.feature]) in c.insight
        lowered = c.insight.lower()
        for forbidden in ("healthy", "balanced", "elevated"):
            assert forbidden not in lowered


def test_rag_with_fake_llm_and_cited_source_ids():
    """Verify RagAdvisorService works through services/llm_client.py and returns cited_source_ids."""
    fake_json = (
        '{"clinical_summary": "Your sleep and screen habits shaped this 4.90 wellness estimate.", '
        '"step_recommendations": ["Keep a regular 7.5-hour sleep window.", '
        '"Set an evening screen curfew.", "Batch phone notifications."]}'
    )
    fake_client = FakeLLMClient(responses=[fake_json])
    advisor = RagAdvisorService(llm_client=fake_client)
    student = {
        "sleep_hours_per_night": 4.5,
        "daily_unlocks": 220,
        "avg_daily_usage_hours": 7.5,
        "physical_activity_hours": 0.3,
        "stress_level": "High",
    }
    plan = advisor.generate_plan(student, score=4.9)
    assert len(fake_client.calls) == 1
    assert len(plan.cited_source_ids) == 3
    assert len(plan.action_items) == 3
    assert "Google Gemini LLM" in plan.advisor_type
