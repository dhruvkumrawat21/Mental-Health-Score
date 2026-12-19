"""Generates RFC 5545 .ics calendar files for a student's running plan."""

from datetime import datetime, time, timedelta, timezone
from typing import Tuple

from icalendar import Calendar, Event
from sqlalchemy.orm import Session

from core.clock import resolve_zone, student_timezone_for_user, student_today_for_user, utc_now
from models.db_models import PlanTask
from services.plan_service import get_plan_for_user


def build_plan_ics(db: Session, *, user_id: int, plan_id: int) -> Tuple[bytes, int]:
    """
    Builds an iCalendar (.ics) file for the student's active plan.
    Raises NotFoundError if missing/not owned, or ValueError if plan is not active.
    """
    plan = get_plan_for_user(db, user_id, plan_id)
    if plan.status != "active":
        raise ValueError("Calendar export is only available for an active plan.")

    tz_str = student_timezone_for_user(db, user_id)
    zone = resolve_zone(tz_str)
    today = student_today_for_user(db, user_id)
    end_d = plan.end_date or (today + timedelta(days=6))

    tasks = (
        db.query(PlanTask)
        .filter(PlanTask.plan_id == plan.id, PlanTask.status == "active")
        .order_by(PlanTask.id.asc())
        .all()
    )

    cal = Calendar()
    cal.add("prodid", "-//Student Wellness Agent//EN")
    cal.add("version", "2.0")
    cal.add("x-wr-timezone", tz_str)

    without_time = 0
    stamp = utc_now()  # required for every event, some calendar apps refuse the file without it
    # RRULE UNTIL in UTC covers the full end_date in the student's timezone
    until_utc = datetime.combine(end_d, time(23, 59, 59), tzinfo=zone).astimezone(timezone.utc)

    for task in tasks:
        if not task.preferred_time:
            without_time += 1
            continue
        try:
            hh, mm = str(task.preferred_time).split(":")
            task_time = time(int(hh), int(mm))
        except ValueError:
            without_time += 1
            continue

        # 00:30 is the night of the day before, so the first one is tonight and the last is after the final day
        after_midnight = timedelta(days=1) if task_time.hour < 5 else timedelta(0)
        start_dt = datetime.combine(today + after_midnight, task_time, tzinfo=zone)
        end_dt = start_dt + timedelta(minutes=15)

        ev = Event()
        ev.add("uid", f"plan-{plan.id}-task-{task.id}@student-wellness.local")
        ev.add("summary", str(task.title))
        if task.description:
            ev.add("description", str(task.description))
        ev.add("dtstart", start_dt)
        ev.add("dtend", end_dt)
        ev.add("dtstamp", stamp)
        ev.add("rrule", {"freq": "daily", "until": until_utc + after_midnight})
        cal.add_component(ev)

    # Next weekly review event at 18:00 on plan.end_date
    review_start = datetime.combine(end_d, time(18, 0), tzinfo=zone)
    review_ev = Event()
    review_ev.add("uid", f"plan-{plan.id}-review@student-wellness.local")
    review_ev.add("summary", "Weekly wellness plan review")
    review_ev.add("dtstart", review_start)
    review_ev.add("dtend", review_start + timedelta(minutes=15))
    review_ev.add("dtstamp", stamp)
    cal.add_component(review_ev)
    cal.add_missing_timezones()

    return cal.to_ical(), without_time
