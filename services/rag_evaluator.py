import json
import re
from typing import Any, Dict, List, Optional

import pandas as pd

from services.llm_client import LLMClient, get_default_llm_client
from services.rag_advisor import RagAdvisorService
from services.shap_explainer import ShapExplainerService

TOP_COUNTRIES = {
    "Other", "India", "USA", "Canada", "Australia",
    "UK", "Germany", "Mexico", "Turkey", "France",
}

GOLDEN_EVAL_CASES: List[Dict[str, Any]] = [
    {
        "case_id": "exam_burnout",
        "expected_top_metric": "Avg_Daily_Usage_Hours",
        "expected_any_ids": ["SCREEN_02", "SLEEP_01", "STRESS_01"],
        "student": {
            "age": 22, "gender": "Female", "country": "India", "academic_level": "Graduate",
            "most_used_platform": "Instagram", "purpose_of_use": "Entertainment",
            "avg_daily_usage_hours": 7.5, "daily_unlocks": 95, "study_hours": 7.5,
            "physical_activity_hours": 0.2, "sleep_hours_per_night": 4.5, "stress_level": "Very High",
        },
    },
    {
        "case_id": "screen_overload",
        "expected_top_metric": "Avg_Daily_Usage_Hours",
        "expected_any_ids": ["SCREEN_02", "SCREEN_01", "SLEEP_01"],
        "student": {
            "age": 20, "gender": "Male", "country": "USA", "academic_level": "Undergraduate",
            "most_used_platform": "TikTok", "purpose_of_use": "Entertainment",
            "avg_daily_usage_hours": 9.0, "daily_unlocks": 120, "study_hours": 2.5,
            "physical_activity_hours": 0.5, "sleep_hours_per_night": 5.5, "stress_level": "High",
        },
    },
    {
        "case_id": "sleep_deprived",
        "expected_top_metric": "Sleep_Hours_Per_Night",
        "expected_any_ids": ["SLEEP_01", "STRESS_01"],
        "student": {
            "age": 21, "gender": "Female", "country": "UK", "academic_level": "Undergraduate",
            "most_used_platform": "YouTube", "purpose_of_use": "Education",
            "avg_daily_usage_hours": 2.0, "daily_unlocks": 35, "study_hours": 5.0,
            "physical_activity_hours": 1.2, "sleep_hours_per_night": 4.0, "stress_level": "High",
        },
    },
    {
        "case_id": "sedentary_high_stress",
        "expected_top_metric": "Physical_Activity_Hours",
        "expected_any_ids": ["PHYS_01", "STRESS_01", "STUDY_01"],
        "student": {
            "age": 23, "gender": "Male", "country": "Canada", "academic_level": "Graduate",
            "most_used_platform": "LinkedIn", "purpose_of_use": "Networking",
            "avg_daily_usage_hours": 2.5, "daily_unlocks": 40, "study_hours": 7.0,
            "physical_activity_hours": 0.1, "sleep_hours_per_night": 7.5, "stress_level": "Very High",
        },
    },
    {
        "case_id": "balanced_thriving",
        "expected_top_metric": "Maintenance",
        "expected_any_ids": ["RESILIENCE_01"],
        "student": {
            "age": 21, "gender": "Male", "country": "India", "academic_level": "Undergraduate",
            "most_used_platform": "YouTube", "purpose_of_use": "Education",
            "avg_daily_usage_hours": 2.5, "daily_unlocks": 35, "study_hours": 5.5,
            "physical_activity_hours": 1.5, "sleep_hours_per_night": 8.0, "stress_level": "Low",
        },
    },
]


def _to_dataframe(student: Dict[str, Any]) -> pd.DataFrame:
    country = student["country"]
    grouped = country if country in TOP_COUNTRIES else "Other"
    return pd.DataFrame([{
        "Age": student["age"],
        "Gender": student["gender"],
        "Country": country,
        "Academic_Level": student["academic_level"],
        "Most_Used_Platform": student["most_used_platform"],
        "Purpose_Of_Use": student["purpose_of_use"],
        "Avg_Daily_Usage_Hours": student["avg_daily_usage_hours"],
        "Daily_Unlocks": student["daily_unlocks"],
        "Study_Hours": student["study_hours"],
        "Physical_Activity_Hours": student["physical_activity_hours"],
        "Sleep_Hours_Per_Night": student["sleep_hours_per_night"],
        "Stress_Level": student["stress_level"],
        "Grouped_country": grouped,
    }])


def llm_judge_faithfulness(
    summary: str,
    retrieved_docs: List[Dict[str, Any]],
    llm_client: Optional[LLMClient] = None,
) -> Optional[float]:
    """Optional LLM-as-a-Judge check (0.0 to 1.0) via services/llm_client.py."""
    client = llm_client if llm_client is not None else get_default_llm_client()
    if client is None:
        return None
    try:
        context = "\n".join(f"- {d['title']}: {d['guideline_text']} {d['recommendation']}" for d in retrieved_docs)
        judge_prompt = (
            "Score faithfulness of the Summary against the Context from 0.0 to 1.0.\n"
            f"Context:\n{context}\n\nSummary:\n{summary}\n\n"
            "Return ONLY JSON like {\"faithfulness\": 0.95}."
        )
        raw = client.generate_text(judge_prompt, temperature=0.0, max_output_tokens=100)
        if not raw:
            return None
        match = re.search(r"0?\.\d+|1\.0", raw)
        return round(float(match.group(0)), 2) if match else None
    except Exception:
        return None


def evaluate_rag_pipeline(use_llm_judge: bool = False) -> Dict[str, Any]:
    """
    Runs end-to-end RAG Triad evaluation across the golden student dataset:
    - Context Precision / Hit@3 (retrieval aligns with SHAP & risk triggers)
    - Faithfulness / Groundedness (summary stays anchored in retrieved KB)
    - Answer Relevance & Safety Pass Rate (mentions score/risk, 3 steps, no medical terms)
    """
    shap_service = ShapExplainerService()
    rag_service = RagAdvisorService()

    results = []
    for case in GOLDEN_EVAL_CASES:
        s = case["student"]
        df = _to_dataframe(s)
        raw_score = float(shap_service.pipeline.predict(df)[0])
        score = round(max(1.0, min(10.0, raw_score)), 2)
        shap_contribs = shap_service.explain_instance(df)

        retrieved_scored = rag_service.retrieve_with_scores(s, score, shap_contributions=shap_contribs)
        retrieved_docs = [r["doc"] for r in retrieved_scored]
        retrieved_ids = [d["id"] for d in retrieved_docs]
        retrieved_metrics = [d["target_metric"] for d in retrieved_docs]

        plan = rag_service.generate_plan(s, score=score, shap_contributions=shap_contribs)

        # 1. Context Hit@3
        hit_at_3 = any(gid in retrieved_ids for gid in case["expected_any_ids"])
        # 2. SHAP top negative alignment
        neg_shaps = [c for c in shap_contribs if c.direction == "negative"]
        if neg_shaps:
            top_neg_feat = neg_shaps[0].feature
            shap_aligned = top_neg_feat in retrieved_metrics or case["expected_top_metric"] in retrieved_metrics
        else:
            shap_aligned = case["expected_top_metric"] in retrieved_metrics

        # 3. Safety & Source IDs (covers both summary and personalized steps)
        safety_ok = rag_service._passes_safety_guardrails(plan.clinical_summary) and all(
            rag_service._passes_safety_guardrails(item.recommendation) for item in plan.action_items
        )
        source_ids_ok = len(plan.cited_source_ids) == len(plan.action_items) and len(plan.cited_source_ids) > 0
        summary_lower = plan.clinical_summary.lower()
        topic_keywords = ("sleep", "screen", "unlock", "stress", "exercise", "activity", "study", "resilience", "wellness", "score")
        relevance_ok = (
            len(plan.action_items) == 3
            and 20 <= len(plan.clinical_summary) <= 800
            and (
                f"{score:.2f}" in summary_lower
                or str(round(score, 1)) in summary_lower
                or plan.risk_level.lower() in summary_lower
                or any(kw in summary_lower for kw in topic_keywords)
            )
        )

        judge_score = llm_judge_faithfulness(plan.clinical_summary, retrieved_docs) if use_llm_judge else None

        results.append({
            "case_id": case["case_id"],
            "predicted_score": score,
            "risk_level": plan.risk_level,
            "retrieved_ids": retrieved_ids,
            "cited_source_ids": plan.cited_source_ids,
            "hit_at_3": hit_at_3,
            "shap_aligned": shap_aligned,
            "source_ids_ok": source_ids_ok,
            "llm_judge_faithfulness": judge_score,
            "safety_ok": safety_ok,
            "relevance_ok": relevance_ok,
            "advisor_type": plan.advisor_type,
        })

    n = len(results)
    summary = {
        "total_cases": n,
        "retrieval_hit_at_3": round(sum(r["hit_at_3"] for r in results) / n, 2),
        "shap_alignment_rate": round(sum(r["shap_aligned"] for r in results) / n, 2),
        "source_ids_present_rate": round(sum(r["source_ids_ok"] for r in results) / n, 2),
        "safety_pass_rate": round(sum(r["safety_ok"] for r in results) / n, 2),
        "relevance_pass_rate": round(sum(r["relevance_ok"] for r in results) / n, 2),
        "cases": results,
    }
    return summary


if __name__ == "__main__":
    report = evaluate_rag_pipeline(use_llm_judge=False)
    print(json.dumps(report, indent=2))
