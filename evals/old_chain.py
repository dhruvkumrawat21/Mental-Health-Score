"""Adapter for the legacy fixed pipeline: extract/fill -> predict -> SHAP explain -> search -> tips."""

import time
from typing import Any, Dict, List, Optional

from evals.genai_wrapper import start_turn_log, stop_turn_log
from services.agent_tools_read import explain_prediction, predict_wellness, search_guidelines_tool
from services.habit_intake import extract_intent_and_habits
from services.llm_client import get_default_llm_client

_DEFAULT_HABITS: Dict[str, Any] = {
    "age": 20,
    "gender": "Male",
    "country": "India",
    "academic_level": "Undergraduate",
    "most_used_platform": "Instagram",
    "purpose_of_use": "Entertainment",
    "avg_daily_usage_hours": 5.0,
    "daily_unlocks": 120,
    "study_hours": 4.0,
    "physical_activity_hours": 1.0,
    "sleep_hours_per_night": 7.0,
    "stress_level": "Medium",
}


def run_old_chain(
    message: str,
    *,
    saved_habits: Optional[Dict[str, Any]] = None,
    use_live_llm: bool = False,
) -> Dict[str, Any]:
    """
    Runs the legacy fixed sequence on every message:
    1) extract habits and fill missing fields from saved_habits or defaults
    2) run predict_wellness
    3) run SHAP explain_prediction
    4) run search_guidelines_tool
    5) generate tips
    """
    if use_live_llm:
        start_turn_log()
    t0 = time.perf_counter()
    try:
        if use_live_llm:
            _intent, extracted = extract_intent_and_habits(message)
        else:
            _intent, extracted = extract_intent_and_habits(message, structured_extractor=lambda _m: None)  # type: ignore[arg-type,return-value]

        base = dict(saved_habits or _DEFAULT_HABITS)
        guessed_fields: List[str] = [f for f in _DEFAULT_HABITS if f not in extracted and saved_habits is None]
        merged = {**base, **extracted}

        pred_res = predict_wellness(merged)
        pred_data = pred_res.get("data") or {}
        score = pred_data.get("predicted_score")

        explain_res = explain_prediction(None, user_id=0, habits=merged)  # type: ignore[arg-type]
        _factors = (explain_res.get("data") or {}).get("top_factors", [])

        search_res = search_guidelines_tool(message)
        sources = (search_res.get("data") or {}).get("sources", [])
        cited_ids = [str(s["source_id"]) for s in sources if s.get("source_id")]

        reply = (
            f"Estimated score: {score}/10 ({pred_data.get('risk_level')}). "
            + (" ".join(s.get("title", "") for s in sources) if sources else "Keep healthy daily habits.")
        )
        if use_live_llm:
            client = get_default_llm_client()
            if client is not None:
                prompt = (
                    f"Give 2 short wellness tips for a student with score {score}/10 based on: "
                    f"{[s.get('title') for s in sources]}. Top factors: {_factors[:2]}. Message: {message[:300]}"
                )
                reply = client.generate_text(prompt, temperature=0.2, max_output_tokens=120) or reply
    finally:
        logs = stop_turn_log() if use_live_llm else []

    wait_ms = sum(int(x.get("wait_ms", 0)) for x in logs)
    duration_ms = max(0, int((time.perf_counter() - t0) * 1000) - wait_ms)
    tokens = sum(int(x.get("tokens", 0)) for x in logs)
    return {
        "reply": reply,
        "tool_calls": 5,  # extract, predict, explain_shap, search, tips
        "predicted_score": score,
        "guessed_fields": guessed_fields,
        "cited_source_ids": cited_ids,
        "duration_ms": duration_ms,
        "tokens": tokens,
        "model_calls": len(logs),
    }
