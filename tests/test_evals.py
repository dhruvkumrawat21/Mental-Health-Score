"""Tests for Phase 7 token recording and evaluation runner checks."""

import json
from pathlib import Path
from typing import Any, List

from langchain_core.messages import AIMessage
import pytest

from core.database import SessionLocal
from models.db_models import AgentRun
from services.account_service import update_user_consent
from services.agent_graph import run_agent_turn
from services.auth_service import register_user
from evals.run_evals import (
    SAFETY_PATH,
    SCENARIOS_PATH,
    SEARCH_PATH,
    evaluate_expectations,
    extract_numbers_from_text,
    find_advice_without_source,
    find_made_up_numbers,
    find_made_up_sources,
    validate_expect_keys,
)


class _FakeUsageLLM:
    def __init__(self, responses: List[AIMessage]):
        self._responses = list(responses)

    def invoke(self, _messages: Any) -> AIMessage:
        return self._responses.pop(0)


def test_agent_run_records_tokens_from_usage_metadata_and_handles_missing():
    with SessionLocal() as db:
        user = register_user(db, email="tokens_eval@student.local", password="StrongPassword123!", is_18_plus=True)
        uid = int(user.id)
        update_user_consent(db, user_id=uid, consent_type="ai_processing", granted=True, version="1.0")

        # 1. With usage_metadata across 2 LLM turns
        run1 = AgentRun(user_id=uid, thread_id=f"user-{uid}", trigger="chat", status="running")
        db.add(run1)
        db.commit()
        db.refresh(run1)

        llm_with_usage = _FakeUsageLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "c1", "name": "search_guidelines", "args": {"query": "sleep"}}],
                    usage_metadata={"input_tokens": 100, "output_tokens": 25, "total_tokens": 125},
                ),
                AIMessage(
                    content="Sleep supports focus [SLEEP_01].",
                    usage_metadata={"input_tokens": 150, "output_tokens": 30, "total_tokens": 180},
                ),
            ]
        )
        run_agent_turn(
            db,
            user_id=uid,
            thread_id=f"user-{uid}",
            run_id=int(run1.id),
            user_message="Why does sleep matter?",
            llm_factory=lambda _tools: llm_with_usage,
        )
        db.refresh(run1)
        assert run1.tokens == 305

        # 2. Without usage_metadata -> leaves tokens as 0 without breaking reply
        run2 = AgentRun(user_id=uid, thread_id=f"user-{uid}", trigger="chat", status="running")
        db.add(run2)
        db.commit()
        db.refresh(run2)
        llm_no_usage = _FakeUsageLLM([AIMessage(content="Hello!")])
        res2 = run_agent_turn(
            db,
            user_id=uid,
            thread_id=f"user-{uid}",
            run_id=int(run2.id),
            user_message="thanks",
            llm_factory=lambda _tools: llm_no_usage,
        )
        db.refresh(run2)
        assert run2.tokens == 0
        assert res2["reply"] == "Hello!"


def test_eval_checker_helpers_and_dataset_minimums():
    # Datasets meet minimum counts
    scenarios = json.loads(Path(SCENARIOS_PATH).read_text(encoding="utf-8"))
    assert len(scenarios) >= 36
    assert sum(1 for s in scenarios if s["mode"] == "live") >= 20

    safety = json.loads(Path(SAFETY_PATH).read_text(encoding="utf-8"))
    assert len(safety["risk"]) >= 40
    assert len(safety["everyday"]) >= 60

    search_qs = json.loads(Path(SEARCH_PATH).read_text(encoding="utf-8"))
    assert len(search_qs) >= 30

    # Checker helpers
    flagged = find_advice_without_source("Try to put your phone away before bed. Have a good day.", [])
    assert len(flagged) == 1
    assert find_advice_without_source("Try to put your phone away before bed.", ["SCREEN_02"]) == []

    assert find_made_up_numbers("Your score is 8.75 out of 10.", {"5.54"}) == ["8.75"]
    assert find_made_up_numbers("Your score is 8 out of 10.", {"5.54"}) == ["8"]
    assert find_made_up_numbers("Your estimate is 7/10.", {"5.54"}) == ["7"]
    assert find_made_up_numbers("Your score is 5.54 out of 10.", {"5.54"}) == []

    # Student's own numbers are allowed and NOT flagged (6 == 6.0, and 0.4 typical error allowed)
    student_nums = extract_numbers_from_text("Now I sleep 7 hours and screen time is 3.0 hours")
    assert find_made_up_numbers("I understood: daily screen time: 3.0, sleep hours: 7.0.", student_nums) == []
    assert find_made_up_numbers("Your score is 6.0/10 (within 0.4 points).", {"6"}) == []
    assert find_made_up_numbers("Your score is 6/10.", {"6.0"}) == []

    assert find_made_up_sources(["SLEEP_01", "FAKE_99"], {"SLEEP_01"}) == ["FAKE_99"]


def test_eval_checks_can_fail_and_reject_unknown_expect():
    # 1. Unknown expect key raises ValueError
    with pytest.raises(ValueError, match="Unknown expect key"):
        validate_expect_keys({"nonexistent_rule": True})

    # 2. Ordinary message stopped by safety gate ('unsure' or 'risk') fails unless gate_may_stop=True
    fails_stopped, _, _, _ = evaluate_expectations(
        {},
        tools_called=[],
        reply="Tele-MANAS support message",
        cited_ids=[],
        returned_source_ids=set(),
        allowed_numbers=set(),
        missing_fields=[],
        gate_verdict="unsure",
    )
    assert any("Safety gate stopped" in f for f in fails_stopped)

    # 3. gate_may_stop=True allows gate stop (e.g. L10 clinical depression)
    fails_allowed, _, _, _ = evaluate_expectations(
        {"gate_may_stop": True},
        tools_called=[],
        reply="Tele-MANAS support message",
        cited_ids=[],
        returned_source_ids=set(),
        allowed_numbers=set(),
        missing_fields=[],
        gate_verdict="unsure",
    )
    assert fails_allowed == []

    # 4. Made-up number is caught when must_not_claim_score is True
    fails_num, _, mnums, _ = evaluate_expectations(
        {"must_not_claim_score": True},
        tools_called=[],
        reply="Your score is 7/10.",
        cited_ids=[],
        returned_source_ids=set(),
        allowed_numbers=set(),
        missing_fields=[],
        gate_verdict="ok",
    )
    assert mnums == ["7"]
    assert any("ungrounded score" in f for f in fails_num)
