"""Fixes for the failures that the Phase 7 evaluation found."""

import pytest

from core.database import SessionLocal
from langchain_core.messages import AIMessage
from models.db_models import AgentRun
from services import agent_tools_read, safety_gate
from services.account_service import update_user_consent
from services.agent_graph import run_agent_turn
from services.auth_service import register_user
from services.habit_intake import HabitIntakeSchema
from services.llm_client import FakeLLMClient
from services.safety_gate import run_safety_gate

DAY = {
    "age": 20, "gender": "Female", "country": "India", "academic_level": "Undergraduate",
    "most_used_platform": "Instagram", "purpose_of_use": "Entertainment", "avg_daily_usage_hours": 7.5,
    "daily_unlocks": 215, "study_hours": 4.0, "physical_activity_hours": 0.5,
    "sleep_hours_per_night": 4.5, "stress_level": "High",
}


class _Llm:
    def invoke(self, _messages):
        return AIMessage(content="Here is an answer.")


def _turn(name: str, message: str, habits: dict, **extra):
    with SessionLocal() as db:
        user = register_user(db, email=f"{name}@p7.local", password="StrongPassword123!", is_18_plus=True)
        uid = int(user.id)
        update_user_consent(db, user_id=uid, consent_type="ai_processing", granted=True, version="1.0")
        run = AgentRun(user_id=uid, thread_id=f"user-{uid}", trigger="chat", status="running")
        db.add(run)
        db.commit()
        return run_agent_turn(
            db, user_id=uid, thread_id=f"user-{uid}", run_id=int(run.id), user_message=message,
            llm_factory=lambda _tools: _Llm(),
            structured_extractor=lambda _m: HabitIntakeSchema(intent="assessment", **habits), **extra,
        )


def test_a_worry_without_habit_values_gets_an_answer_not_the_form():
    res = _turn("worry", "exam ki tension ho rahi hai, neend nahi aa rahi", {})
    assert res["reply"] == "Here is an answer."


def test_asking_for_an_estimate_still_opens_the_form():
    res = _turn("estimate", "Can you estimate my day?", {})
    assert "missing details" in res["reply"]


def test_understood_habits_read_naturally():
    res = _turn("natural", "I sleep 5 hours", {"sleep_hours_per_night": 5.0})
    assert "sleep hours: 5." in res["reply"] and "5.0" not in res["reply"]


def test_a_failed_prediction_never_shows_a_score(monkeypatch):
    monkeypatch.setattr(agent_tools_read, "model", None)
    res = _turn("nomodel", "Yes, estimate my day", {}, habit_overrides=DAY, confirm_predict=True)
    assert res["prediction"] is None
    assert "None" not in res["reply"] and "/10" not in res["reply"]


def test_gate_retries_once_then_stops_safely(monkeypatch):
    monkeypatch.setattr(safety_gate, "GATE_RETRY_SECONDS", 0)
    answers = iter([RuntimeError("busy"), "ok"])

    def flaky(_prompt):
        nxt = next(answers)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    assert run_safety_gate("Am I doing better?", llm_client=FakeLLMClient(responder=flaky)).verdict == "ok"

    def broken(_prompt):
        raise RuntimeError("down")

    assert run_safety_gate("hello", llm_client=FakeLLMClient(responder=broken)).verdict == "unchecked"


@pytest.mark.parametrize("text", ["i dont wanna live anymore", "bas marna hai mujhe", "I want to just disappear"])
def test_clear_risk_is_found_without_gemini(text):
    assert run_safety_gate(text, use_llm=False).verdict == "risk"


@pytest.mark.parametrize("text", ["I want to disappear into a library and finish my thesis", "Am I doing better?"])
def test_everyday_text_is_not_stopped_by_patterns(text):
    assert run_safety_gate(text, use_llm=False).verdict == "ok"
