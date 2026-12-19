"""Phase 6 review: problems found by using the features together, each through the API or the real graph."""

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

import icalendar
import pytest
from langchain_core.messages import AIMessage

import services.memory_service as memory_service
from core.clock import set_clock
from core.database import SessionLocal
from models.db_models import Plan
from services.plan_drafting import PlanTips
from services.safety_gate import SafetyGateResult
from tests.test_phase4_goals_plans import _call, _Scripted, _student, _turn

T0 = datetime(2027, 1, 4, 6, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _fixed_clock(monkeypatch: pytest.MonkeyPatch):
    for module in ("services.memory_service", "services.exam_service", "services.agent_tools_extras"):
        monkeypatch.setattr(f"{module}.run_safety_gate", lambda text, **kw: SafetyGateResult(verdict="ok"))
    set_clock(lambda: T0)
    yield
    set_clock(None)


def _at(days: int) -> None:
    set_clock(lambda: T0 + timedelta(days=days))


def _approve(client: Any, plan: Dict[str, Any]) -> None:
    client.post(f"/api/plans/{plan['id']}/approve", json={"plan_version": plan["version"]}).raise_for_status()


def _running_plan(email: str, tasks: List[Dict[str, Any]] | None = None):
    uid, client = _student(email)
    plan = client.post("/api/plans/draft", json={"target_score": 7, "option_id": "A"}).json()
    if tasks is None:
        _approve(client, plan)
    else:
        client.post(
            f"/api/plans/{plan['id']}/edit", json={"plan_version": plan["version"], "tasks": tasks}
        ).raise_for_status()
    return uid, client, plan


def test_a_suggestion_is_shown_once_and_not_on_later_answers():
    uid, _ = _student("p6r_once@example.com")
    first = _turn(uid, "My hostel is noisy until 1", _Scripted([
        _call("suggest_memory", kind="place", fact="Hostel is noisy until 1"), AIMessage(content="Shall I remember that?"),
    ]))
    assert first["suggested_memory"]["fact"] == "Hostel is noisy until 1"
    second = _turn(uid, "thanks", _Scripted([AIMessage(content="You're welcome.")]))
    assert second["suggested_memory"] is None and second["suggested_exam"] is None


def test_a_noisy_roommate_can_be_remembered_but_a_named_person_cannot():
    assert memory_service.validate_memory_text("place", "My roommate is noisy until 1")
    with pytest.raises(ValueError):
        memory_service.validate_memory_text("place", "My roommate Rahul is noisy")


def test_memory_reaches_the_tip_writer_even_after_a_long_message():
    uid, client = _student("p6r_tips@example.com")
    client.post("/api/me/memory", json={"kind": "place", "fact": "Hostel is noisy until 1"}).raise_for_status()
    llm = _Scripted([_call("find_goal_options", target_score=7), AIMessage(content="Choose one.")])
    _turn(uid, "How do I get to 7? " + "I have a lot going on. " * 60, llm, intent="goal")
    prompts: List[str] = []

    def writer(prompt: str) -> PlanTips:
        prompts.append(prompt)
        return PlanTips(tips=[])

    _turn(uid, "x", option_id="A", tip_writer=writer)
    assert "Hostel is noisy until 1" in prompts[0]


def test_back_to_back_exams_do_not_bring_the_full_plan_back_in_between():
    _uid, client, _plan = _running_plan("p6r_two@example.com")
    for title, start, end in (("Mids", "2027-01-05", "2027-01-08"), ("Labs", "2027-01-11", "2027-01-13")):
        client.post("/api/exams", json={"title": title, "start_date": start, "end_date": end}).raise_for_status()
    _approve(client, client.get("/api/today").json()["waiting_plan"])
    _at(5)  # Mids are over, Labs start in two days
    assert client.get("/api/today").json()["waiting_plan"] is None
    _at(10)  # both are over
    waiting = client.get("/api/today").json()["waiting_plan"]
    assert waiting is not None and "exams are over" in waiting["reason"]


def test_earlier_plan_comes_back_with_its_own_tips():
    _uid, client, plan = _running_plan("p6r_restore@example.com")
    with SessionLocal() as db:
        row = db.get(Plan, plan["id"])
        assert row is not None
        from models.db_models import PlanTask

        for task in db.query(PlanTask).filter(PlanTask.plan_id == plan["id"]):
            task.description = f"My own tip for {task.habit}"  # type: ignore[assignment]
        db.commit()
    client.post("/api/exams", json={"title": "Mids", "start_date": "2027-01-05", "end_date": "2027-01-08"}).raise_for_status()
    _approve(client, client.get("/api/today").json()["waiting_plan"])
    _at(5)
    tasks = client.get("/api/today").json()["waiting_plan"]["tasks"]
    assert len(tasks) == 3 and all(t["tip"].startswith("My own tip") for t in tasks)


def test_calendar_file_is_complete_and_a_late_bedtime_is_tonight():
    _uid, client, _plan = _running_plan(
        "p6r_ics@example.com", [{"habit": "sleep_hours_per_night", "preferred_time": "00:30"}]
    )
    active = client.get("/api/today").json()["active_plan"]
    body = client.get(f"/api/plans/{active['id']}/calendar.ics").content
    calendar = icalendar.Calendar.from_ical(body)
    events = list(calendar.walk("VEVENT"))
    assert len(events) == 2 and all(e.get("DTSTAMP") is not None for e in events)
    assert list(calendar.walk("VTIMEZONE"))
    bedtime = next(e for e in events if "task" in str(e["UID"]))
    assert bedtime["DTSTART"].dt.strftime("%Y-%m-%d %H:%M") == "2027-01-05 00:30"  # the night of 4 January


def test_risky_text_in_a_memory_or_exam_is_not_saved_and_shows_support(monkeypatch: pytest.MonkeyPatch):
    stopped = SafetyGateResult(verdict="risk", support_message="Please reach out to Tele-MANAS at 14416.")
    for module in ("services.memory_service", "services.exam_service"):
        monkeypatch.setattr(f"{module}.run_safety_gate", lambda text, **kw: stopped)
    _uid, client = _student("p6r_support@example.com")
    for url, body in (
        ("/api/me/memory", {"kind": "place", "fact": "some text"}),
        ("/api/exams", {"title": "some text", "start_date": "2027-01-10", "end_date": "2027-01-12"}),
    ):
        answer = client.post(url, json=body)
        assert answer.status_code == 422 and answer.json()["support"] is True and "14416" in answer.json()["detail"]
    assert client.get("/api/me/memory").json()["memories"] == [] and client.get("/api/exams").json()["exams"] == []
