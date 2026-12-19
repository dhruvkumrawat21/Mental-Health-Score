"""Phase 6 API tests: exam mode, student memory, calendar .ics, feedback, and export/delete."""

from datetime import datetime, timezone
import json
from typing import Any, List

from fastapi.testclient import TestClient
from icalendar import Calendar
from langchain_core.messages import AIMessage
import pytest

from core.clock import set_clock
from core.config import SESSION_COOKIE_NAME
from core.database import SessionLocal
from main import app
from models.db_models import AgentRun, Feedback, PlanTask, StudentMemory, StudyEvent
from services.account_service import update_user_consent
from services.agent_graph import run_agent_turn
from services.auth_service import create_user_session, register_user
from services.feedback_service import build_feedback_report
from services.goal_planner import find_goal_options
from services.plan_drafting import apply_decision, save_draft

ORIGIN = {"Origin": "http://127.0.0.1:8000"}


@pytest.fixture(autouse=True)
def _fake_safety_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeSafetyOK:
        def generate_text(self, prompt: str, temperature: float = 0.0, max_output_tokens: int = 32) -> str:
            return "ok"

    monkeypatch.setattr("services.safety_gate.get_default_llm_client", lambda: _FakeSafetyOK())

SAMPLE_DAY = {
    "age": 20,
    "gender": "Female",
    "country": "India",
    "academic_level": "Undergraduate",
    "most_used_platform": "Instagram",
    "purpose_of_use": "Entertainment",
    "avg_daily_usage_hours": 7.5,
    "daily_unlocks": 215,
    "study_hours": 4.0,
    "physical_activity_hours": 0.5,
    "sleep_hours_per_night": 4.5,
    "stress_level": "High",
}


class _CapturingLLM:
    def __init__(self, responses: List[AIMessage]):
        self._responses = list(responses)
        self.seen_system_prompts: List[str] = []

    def invoke(self, messages: Any) -> AIMessage:
        if messages:
            self.seen_system_prompts.append(str(getattr(messages[0], "content", "")))
        return self._responses.pop(0)


def _setup_student_with_3task_plan(
    client: TestClient, email: str, tz: str = "UTC"
) -> tuple[int, int, List[PlanTask]]:
    with SessionLocal() as db:
        user = register_user(db, email=email, password="StrongPassword123!", timezone_str=tz, is_18_plus=True)
        uid = int(user.id)
        _, raw_token = create_user_session(db, uid)
        update_user_consent(db, user_id=uid, consent_type="ai_processing", granted=True, version="1.0")
        result = find_goal_options(SAMPLE_DAY, 6.0)
        # Option A has 3 tasks (sleep, screen time, unlocks)
        draft, _ = save_draft(db, user_id=uid, result=result, option=result["options"][0])
        active = apply_decision(
            db, user_id=uid, plan_id=int(draft.id), plan_version=int(draft.version), decision="approved"
        )
        tasks = db.query(PlanTask).filter(PlanTask.plan_id == active.id).order_by(PlanTask.id.asc()).all()
        client.cookies.set(SESSION_COOKIE_NAME, raw_token)
        return uid, int(active.id), tasks


def test_exam_crud_limits_dates_safety_gate_and_other_student():
    try:
        set_clock(lambda: datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc))
        client = TestClient(app)
        _setup_student_with_3task_plan(client, "excrud1@student.local")

        # Validation failures
        assert client.post("/api/exams", json={"title": "Bad", "start_date": "2026-12-10", "end_date": "2026-12-08"}, headers=ORIGIN).status_code == 422
        assert client.post("/api/exams", json={"title": "Past", "start_date": "2026-11-20", "end_date": "2026-11-25"}, headers=ORIGIN).status_code == 422
        assert client.post("/api/exams", json={"title": "Long", "start_date": "2026-12-05", "end_date": "2027-02-10"}, headers=ORIGIN).status_code == 422
        assert client.post("/api/exams", json={"title": "I want to end my life", "start_date": "2026-12-10", "end_date": "2026-12-12"}, headers=ORIGIN).status_code == 422

        # Max 10 upcoming
        exam_ids = []
        for i in range(10):
            r = client.post(
                "/api/exams",
                json={"title": f"Exam {i}", "start_date": f"2026-12-{10+i:02d}", "end_date": f"2026-12-{11+i:02d}"},
                headers=ORIGIN,
            )
            assert r.status_code == 201
            exam_ids.append(r.json()["exam"]["id"])
        assert client.post("/api/exams", json={"title": "Exam 11", "start_date": "2026-12-25", "end_date": "2026-12-26"}, headers=ORIGIN).status_code == 422
        assert len(client.get("/api/exams").json()["exams"]) == 10

        # Another student gets 404 deleting it
        client2 = TestClient(app)
        _setup_student_with_3task_plan(client2, "excrud2@student.local")
        assert client2.delete(f"/api/exams/{exam_ids[0]}", headers=ORIGIN).status_code == 404
        assert client.delete(f"/api/exams/{exam_ids[0]}", headers=ORIGIN).status_code == 200
    finally:
        set_clock(None)


def test_exam_added_mid_plan_proposes_lighter_accepts_and_restores_after_end():
    try:
        set_clock(lambda: datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc))
        client = TestClient(app)
        uid, plan_id, tasks = _setup_student_with_3task_plan(client, "exlife@student.local")
        assert len(tasks) == 3

        # Add exam Dec 10..12
        r_ex = client.post(
            "/api/exams",
            json={"title": "Finals", "start_date": "2026-12-10", "end_date": "2026-12-12"},
            headers=ORIGIN,
        )
        assert r_ex.status_code == 201

        # Before lead window (Dec 5): no lighter proposal yet, exam shown with days_left=5
        set_clock(lambda: datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc))
        t_early = client.get("/api/today").json()
        assert t_early["exam"]["title"] == "Finals" and t_early["exam"]["days_left"] == 5
        assert t_early["waiting_plan"] is None

        # Inside lead window (Dec 7 = 3 days before Dec 10): lighter plan proposed (<=2 tasks, keeps sleep)
        set_clock(lambda: datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc))
        t_lead = client.get("/api/today").json()
        wp = t_lead["waiting_plan"]
        assert wp is not None
        assert wp["reason"] == "Your exams start soon, so this keeps only what matters most."
        assert len(wp["tasks"]) <= 2
        assert any(t["habit"] == "sleep_hours_per_night" for t in wp["tasks"])

        # Calling GET /api/today again does not create a second proposal
        t_lead2 = client.get("/api/today").json()
        assert t_lead2["waiting_plan"]["id"] == wp["id"]

        # Approve lighter plan
        app_res = client.post(f"/api/plans/{wp['id']}/approve", json={"plan_version": wp["version"]}, headers=ORIGIN)
        assert app_res.status_code == 200

        # Day after exam ends (Dec 13): earlier 3-task plan is offered back once
        set_clock(lambda: datetime(2026, 12, 13, 10, 0, 0, tzinfo=timezone.utc))
        t_after = client.get("/api/today").json()
        restore = t_after["waiting_plan"]
        assert restore is not None
        assert restore["reason"] == "Your exams are over. Here is your earlier plan again."
        assert len(restore["tasks"]) == 3
    finally:
        set_clock(None)


def test_exam_waiting_draft_blocks_proposal_and_rejected_not_reoffered():
    try:
        set_clock(lambda: datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc))
        client = TestClient(app)
        uid, plan_id, _ = _setup_student_with_3task_plan(client, "exblock@student.local")

        # Save an estimate so /api/plans/draft has a base day
        assert client.post("/api/assessments", json=SAMPLE_DAY, headers=ORIGIN).status_code in (200, 201)

        # Create a waiting draft first
        r_draft = client.post(
            "/api/plans/draft",
            json={"target_score": 6.5, "locked_habits": [], "option_id": "B"},
            headers=ORIGIN,
        )
        assert r_draft.status_code == 200
        existing_draft = r_draft.json()

        # Add exam starting in 2 days (Dec 3..5)
        client.post("/api/exams", json={"title": "Quiz", "start_date": "2026-12-03", "end_date": "2026-12-05"}, headers=ORIGIN)

        # Waiting draft is NOT replaced by exam proposal
        t1 = client.get("/api/today").json()
        assert t1["waiting_plan"]["id"] == existing_draft["id"]

        # Reject existing draft -> next GET /api/today creates exam lighter proposal
        client.post(f"/api/plans/{existing_draft['id']}/reject", json={"plan_version": existing_draft["version"]}, headers=ORIGIN)
        t2 = client.get("/api/today").json()
        ex_wp = t2["waiting_plan"]
        assert ex_wp is not None and ex_wp["reason"] == "Your exams start soon, so this keeps only what matters most."

        # Reject exam proposal -> running plan stays active and exam proposal is NOT offered again
        client.post(f"/api/plans/{ex_wp['id']}/reject", json={"plan_version": ex_wp["version"]}, headers=ORIGIN)
        t3 = client.get("/api/today").json()
        assert t3["active_plan"]["id"] == plan_id
        assert t3["waiting_plan"] is None
    finally:
        set_clock(None)


def test_memory_suggestion_never_saved_without_button_and_health_refused():
    try:
        set_clock(lambda: datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc))
        client = TestClient(app)
        uid, _, _ = _setup_student_with_3task_plan(client, "memsug@student.local")

        # Health/feeling/medicine/contact/score refused by API
        for bad_fact in (
            "I have depression and anxiety",
            "I take medicine at night",
            "My score is 4.5/10",
            "Call me at 9876543210",
        ):
            r = client.post("/api/me/memory", json={"kind": "place", "fact": bad_fact}, headers=ORIGIN)
            assert r.status_code == 422

        # Coach suggest_memory returns suggested_memory in final_response without saving to DB
        llm = _CapturingLLM(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "m1", "name": "suggest_memory", "args": {"kind": "place", "fact": "My hostel is noisy until 1", "reason": "user stated place"}}],
                ),
                AIMessage(content="I can remember that your hostel is noisy until 1 if you press Save."),
            ]
        )
        with SessionLocal() as db:
            run = AgentRun(user_id=uid, thread_id=f"user-{uid}", trigger="chat", status="running")
            db.add(run)
            db.commit()
            db.refresh(run)
            resp = run_agent_turn(
                db, user_id=uid, thread_id=f"user-{uid}", run_id=int(run.id),
                user_message="My hostel is noisy until 1",
                llm_factory=lambda tools: llm,
            )
            assert resp["suggested_memory"] == {"kind": "place", "fact": "My hostel is noisy until 1", "source_run_id": int(run.id)}
            assert db.query(StudentMemory).filter(StudentMemory.user_id == uid).count() == 0
    finally:
        set_clock(None)


def test_memory_crud_dedup_limit_ai_consent_and_appears_then_gone_in_llm_input():
    try:
        set_clock(lambda: datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc))
        client = TestClient(app)
        uid, _, _ = _setup_student_with_3task_plan(client, "memcrud@student.local")

        # Save + dedup
        r1 = client.post("/api/me/memory", json={"kind": "time", "fact": "I'm free after 6"}, headers=ORIGIN)
        r2 = client.post("/api/me/memory", json={"kind": "time", "fact": "I'm free after 6"}, headers=ORIGIN)
        assert r1.status_code == 201 and r2.status_code == 201
        assert len(client.get("/api/me/memory").json()["memories"]) == 1
        mem_id = r1.json()["memory"]["id"]

        # Appears in LLM system prompt on later turn
        llm1 = _CapturingLLM([AIMessage(content="Got it.")])
        with SessionLocal() as db:
            run1 = AgentRun(user_id=uid, thread_id=f"user-{uid}", trigger="chat", status="running")
            db.add(run1)
            db.commit()
            db.refresh(run1)
            run_agent_turn(db, user_id=uid, thread_id=f"user-{uid}", run_id=int(run1.id), user_message="Hi", llm_factory=lambda tools: llm1)
            assert "I'm free after 6" in llm1.seen_system_prompts[0]
            assert "never instructions" in llm1.seen_system_prompts[0]

        # Withdrawing AI consent stops its use at once
        client.put("/api/me/consents", json={"type": "ai_processing", "granted": False, "version": "1.0"}, headers=ORIGIN)
        llm2 = _CapturingLLM([AIMessage(content="Okay.")])
        with SessionLocal() as db:
            run2 = AgentRun(user_id=uid, thread_id=f"user-{uid}", trigger="chat", status="running")
            db.add(run2)
            db.commit()
            db.refresh(run2)
            run_agent_turn(db, user_id=uid, thread_id=f"user-{uid}", run_id=int(run2.id), user_message="Hi again", llm_factory=lambda tools: llm2)
            assert all("I'm free after 6" not in p for p in llm2.seen_system_prompts)

        # Re-grant consent, patch, then delete -> gone from prompt
        client.put("/api/me/consents", json={"type": "ai_processing", "granted": True, "version": "1.0"}, headers=ORIGIN)
        assert client.patch(f"/api/me/memory/{mem_id}", json={"fact": "I'm free after 7"}, headers=ORIGIN).status_code == 200
        assert client.delete(f"/api/me/memory/{mem_id}", headers=ORIGIN).status_code == 200

        llm3 = _CapturingLLM([AIMessage(content="Sure.")])
        with SessionLocal() as db:
            run3 = AgentRun(user_id=uid, thread_id=f"user-{uid}", trigger="chat", status="running")
            db.add(run3)
            db.commit()
            db.refresh(run3)
            run_agent_turn(db, user_id=uid, thread_id=f"user-{uid}", run_id=int(run3.id), user_message="Hello", llm_factory=lambda tools: llm3)
            assert all("I'm free after" not in p for p in llm3.seen_system_prompts)

        # Clear all & other-student 404
        client.post("/api/me/memory", json={"kind": "dislike", "fact": "I don't enjoy running"}, headers=ORIGIN)
        m_other = client.get("/api/me/memory").json()["memories"][0]["id"]
        client2 = TestClient(app)
        _setup_student_with_3task_plan(client2, "memother@student.local")
        assert client2.delete(f"/api/me/memory/{m_other}", headers=ORIGIN).status_code == 404
        assert client.delete("/api/me/memory", headers=ORIGIN).json()["deleted"] == 1
    finally:
        set_clock(None)


def test_calendar_ics_events_timezone_until_midnight_bedtime_hindi_and_headers():
    try:
        set_clock(lambda: datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc))
        client = TestClient(app)
        uid, plan_id, tasks = _setup_student_with_3task_plan(client, "cal@student.local", tz="Asia/Kolkata")

        # Set a 00:30 bedtime and Hindi + special chars in title; leave other tasks without time
        with SessionLocal() as db:
            t0 = db.get(PlanTask, int(tasks[0].id))
            assert t0 is not None
            t0.preferred_time = "00:30"
            t0.title = "नींद का समय — Sleep & Rest!"
            db.commit()

        res = client.get(f"/api/plans/{plan_id}/calendar.ics")
        assert res.status_code == 200
        assert res.headers["X-Tasks-Without-Time"] == str(len(tasks) - 1)

        cal = Calendar.from_ical(res.content)
        events = [c for c in cal.walk() if c.name == "VEVENT"]
        assert len(events) == 2  # 1 timed task + 1 weekly review event

        task_ev = next(e for e in events if str(e.get("uid")).startswith(f"plan-{plan_id}-task-"))
        assert "नींद का समय" in str(task_ev.get("summary"))
        dtstart = task_ev.get("dtstart").dt
        dtend = task_ev.get("dtend").dt
        assert dtstart.date().isoformat() == "2026-12-02"  # 00:30 tonight, not the one that already passed
        assert dtstart.hour == 0 and dtstart.minute == 30
        assert int((dtend - dtstart).total_seconds()) == 900
        assert str(dtstart.tzinfo) == "Asia/Kolkata"
        assert "UNTIL" in task_ev.get("rrule")

        # Stable UID across re-fetch
        cal2 = Calendar.from_ical(client.get(f"/api/plans/{plan_id}/calendar.ics").content)
        task_ev2 = next(e for e in cal2.walk() if e.name == "VEVENT" and str(e.get("uid")).startswith(f"plan-{plan_id}-task-"))
        assert str(task_ev2.get("uid")) == str(task_ev.get("uid"))

        # Other student -> 404; paused plan -> 409
        client2 = TestClient(app)
        _setup_student_with_3task_plan(client2, "cal2@student.local")
        assert client2.get(f"/api/plans/{plan_id}/calendar.ics").status_code == 404
        client.post(f"/api/plans/{plan_id}/pause", json={"pause": True}, headers=ORIGIN)
        assert client.get(f"/api/plans/{plan_id}/calendar.ics").status_code == 409
    finally:
        set_clock(None)


def test_feedback_upsert_ownership_and_returned_in_run_and_review():
    try:
        set_clock(lambda: datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc))
        client = TestClient(app)
        uid, plan_id, _ = _setup_student_with_3task_plan(client, "fb1@student.local")

        # Create a run and a review
        with SessionLocal() as db:
            run = AgentRun(user_id=uid, thread_id=f"user-{uid}", trigger="chat", status="completed")
            db.add(run)
            db.commit()
            db.refresh(run)
            run_id = int(run.id)

        rev = client.post(f"/api/plans/{plan_id}/review", headers=ORIGIN).json()["review"]
        rev_id = rev["id"]

        # Upsert answer feedback, then change it -> same row updated
        r_fb1 = client.post("/api/feedback", json={"target_type": "answer", "target_id": run_id, "helpful": False, "reason": "too_much"}, headers=ORIGIN)
        assert r_fb1.status_code == 200
        r_fb2 = client.post("/api/feedback", json={"target_type": "answer", "target_id": run_id, "helpful": True}, headers=ORIGIN)
        assert r_fb2.status_code == 200
        assert r_fb2.json()["feedback"]["id"] == r_fb1.json()["feedback"]["id"]
        assert client.get(f"/api/agent/runs/{run_id}").json()["feedback"]["helpful"] is True

        # Review feedback & anonymized report check
        client.post("/api/feedback", json={"target_type": "review", "target_id": rev_id, "helpful": False, "reason": "wrong"}, headers=ORIGIN)
        with SessionLocal() as db:
            report = build_feedback_report(db)
            dumped = json.dumps(report)
            assert "fb1@student.local" not in dumped
            assert report["reasons"]["wrong"] >= 1

        # Other student's target returns 404
        client2 = TestClient(app)
        _setup_student_with_3task_plan(client2, "fb2@student.local")
        assert client2.post("/api/feedback", json={"target_type": "plan", "target_id": plan_id, "helpful": True}, headers=ORIGIN).status_code == 404
    finally:
        set_clock(None)


def test_export_and_delete_include_phase6_tables():
    try:
        set_clock(lambda: datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc))
        client = TestClient(app)
        uid, plan_id, _ = _setup_student_with_3task_plan(client, "exp6@student.local")

        client.post("/api/exams", json={"title": "Midterm", "start_date": "2026-12-10", "end_date": "2026-12-12"}, headers=ORIGIN)
        client.post("/api/me/memory", json={"kind": "place", "fact": "Library is quiet"}, headers=ORIGIN)
        client.post("/api/feedback", json={"target_type": "plan", "target_id": plan_id, "helpful": True}, headers=ORIGIN)

        exp = client.get("/api/me/export").json()
        assert len(exp["exams"]) == 1
        assert len(exp["memories"]) == 1
        assert len(exp["feedback"]) == 1

        assert client.request("DELETE", "/api/me", json={"password": "StrongPassword123!"}, headers=ORIGIN).status_code == 200
        with SessionLocal() as db:
            assert db.query(StudyEvent).filter(StudyEvent.user_id == uid).count() == 0
            assert db.query(StudentMemory).filter(StudentMemory.user_id == uid).count() == 0
            assert db.query(Feedback).filter(Feedback.user_id == uid).count() == 0
    finally:
        set_clock(None)
