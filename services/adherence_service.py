import json
from collections import Counter
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Set

from sqlalchemy.orm import Session

from core.clock import student_today_for_user
from models.db_models import Checkin, Plan, PlanTask
from services.plan_service import get_plan_for_user


def get_paused_dates(plan: Plan, as_of: date) -> Set[date]:
    """Returns all calendar dates on which this plan was paused up to `as_of`."""
    paused: Set[date] = set()
    if plan.paused_dates_json:
        try:
            for iso in json.loads(str(plan.paused_dates_json)):
                paused.add(date.fromisoformat(str(iso)))
        except (ValueError, TypeError):
            pass

    if plan.status == "paused" and plan.paused_at_date is not None:
        cur: date = plan.paused_at_date  # type: ignore[assignment]
        end: date = min(as_of, plan.end_date) if plan.end_date is not None else as_of  # type: ignore[type-var,assignment]
        while cur <= end:
            paused.add(cur)
            cur += timedelta(days=1)
    return paused


def _last_counted_day(plan: Plan, today: date) -> date:
    """A replaced or finished plan stops counting on its last day."""
    if plan.status in ("superseded", "completed") and plan.end_date is not None:
        return min(today, plan.end_date)  # type: ignore[return-value,type-var]
    return today


def _task_consecutive_missed(
    task_checkins: List[Checkin],
    paused_dates: Set[date],
) -> int:
    """Counts consecutive 'missed' days for a single task, skipping paused dates."""
    if not task_checkins:
        return 0
    ordered = sorted(task_checkins, key=lambda c: c.date, reverse=True)
    streak = 0
    expected_date: Optional[date] = None
    for c in ordered:
        d: date = c.date  # type: ignore[assignment]
        if expected_date is not None:
            while expected_date > d and expected_date in paused_dates:
                expected_date -= timedelta(days=1)
            if d != expected_date:
                break
        if c.status == "missed":
            streak += 1
            expected_date = d - timedelta(days=1)
        else:
            break
    return streak


def evaluate_adherence(
    db: Session,
    *,
    user_id: int,
    plan_id: int,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    as_of_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Calculates honest completion, answered rates, streaks, and obstacle patterns in pure Python."""
    plan = get_plan_for_user(db, user_id, plan_id)
    today = _last_counted_day(plan, as_of_date or student_today_for_user(db, user_id))
    paused_dates = get_paused_dates(plan, today)

    tasks = (
        db.query(PlanTask)
        .filter(PlanTask.plan_id == plan.id, PlanTask.status == "active")
        .order_by(PlanTask.id.asc())
        .all()
    )
    num_tasks = max(len(tasks), 1)

    query = (
        db.query(Checkin)
        .join(PlanTask, PlanTask.id == Checkin.task_id)
        .filter(PlanTask.plan_id == plan.id, Checkin.user_id == user_id)
    )
    if start_date is not None:
        query = query.filter(Checkin.date >= start_date)  # type: ignore[arg-type]
    if end_date is not None:
        query = query.filter(Checkin.date <= end_date)  # type: ignore[arg-type]

    checkins = query.order_by(Checkin.date.asc(), Checkin.id.asc()).all()
    total = len(checkins)

    done_count = sum(1 for c in checkins if c.status == "done")
    partly_count = sum(1 for c in checkins if c.status == "partly")
    missed_count = sum(1 for c in checkins if c.status == "missed")
    answered_count = done_count + partly_count + missed_count

    if plan.start_date is not None:
        win_start = max(plan.start_date, start_date) if start_date else plan.start_date
        yesterday = today - timedelta(days=1)
        bounds = [d for d in (yesterday, end_date) if d is not None]
        win_end = min(bounds) if bounds else yesterday

        past_days = 0
        if win_end >= win_start:
            cur = win_start
            while cur <= win_end:
                if cur not in paused_dates:
                    past_days += 1
                cur += timedelta(days=1)

        expected = num_tasks * past_days
        today_in_window = (
            today >= win_start
            and (end_date is None or today <= end_date)
            and (today not in paused_dates)
        )
        if today_in_window:
            today_answered = sum(1 for c in checkins if c.date == today)
            if today_answered > 0:
                expected += today_answered
        expected = max(expected, answered_count)
    else:
        expected = answered_count

    not_answered_count = max(0, expected - answered_count)
    completion_rate = min(1.0, round((done_count + 0.5 * partly_count) / expected, 4)) if expected > 0 else 0.0
    answered_rate = min(1.0, round(answered_count / expected, 4)) if expected > 0 else 0.0

    day_statuses: Dict[date, set[str]] = {}
    obstacles: Counter[str] = Counter()
    by_task: Dict[int, List[Checkin]] = {}
    for c in checkins:
        d = c.date
        day_statuses.setdefault(d, set()).add(str(c.status))  # type: ignore[arg-type]
        by_task.setdefault(int(c.task_id), []).append(c)  # type: ignore[arg-type]
        if c.status in ("missed", "partly") and c.obstacle:
            obstacles[str(c.obstacle)] += 1

    sorted_days = sorted(day_statuses.keys(), reverse=True)
    current_streak = 0
    expected_day: Optional[date] = None
    for d in sorted_days:
        if expected_day is not None:
            while expected_day > d and expected_day in paused_dates:
                expected_day -= timedelta(days=1)
            if d != expected_day:
                break
        statuses = day_statuses[d]
        if "done" in statuses or "partly" in statuses:
            current_streak += 1
            expected_day = d - timedelta(days=1)
        else:
            break

    consecutive_missed = 0
    expected_miss_day: Optional[date] = None
    for d in sorted_days:
        if expected_miss_day is not None:
            while expected_miss_day > d and expected_miss_day in paused_dates:
                expected_miss_day -= timedelta(days=1)
            if d != expected_miss_day:
                break
        if day_statuses[d] == {"missed"}:
            consecutive_missed += 1
            expected_miss_day = d - timedelta(days=1)
        else:
            break

    task_missed_streaks: Dict[int, int] = {
        int(t.id): _task_consecutive_missed(by_task.get(int(t.id), []), paused_dates)  # type: ignore[arg-type]
        for t in tasks
    }

    return {
        "plan_id": plan.id,
        "total_checkins": total,
        "done_count": done_count,
        "partly_count": partly_count,
        "missed_count": missed_count,
        "not_answered_count": not_answered_count,
        "expected_count": expected,
        "answered_days": len(day_statuses),
        "completion_rate": completion_rate,
        "answered_rate": answered_rate,
        "current_streak_days": current_streak,
        "consecutive_missed_days": consecutive_missed,
        "task_consecutive_missed": task_missed_streaks,
        "obstacles": dict(obstacles),
    }


def get_progress_blocks(
    db: Session,
    *,
    user_id: int,
    plan_id: int,
    as_of_date: Optional[date] = None,
) -> List[Dict[str, Any]]:
    """Splits a plan into 7-day blocks counted from plan.start_date."""
    plan = get_plan_for_user(db, user_id, plan_id)
    today = _last_counted_day(plan, as_of_date or student_today_for_user(db, user_id))
    if plan.start_date is None:
        adh = evaluate_adherence(db, user_id=user_id, plan_id=plan_id, as_of_date=today)
        return [{"week": 1, "start_date": None, "end_date": None, **adh}]

    last_day = today
    checkins_max = (
        db.query(Checkin.date)
        .join(PlanTask, PlanTask.id == Checkin.task_id)
        .filter(PlanTask.plan_id == plan.id, Checkin.user_id == user_id)
        .order_by(Checkin.date.desc())
        .first()
    )
    if checkins_max is not None and checkins_max[0] > last_day:
        last_day = checkins_max[0]

    blocks: List[Dict[str, Any]] = []
    cur_start: date = plan.start_date  # type: ignore[assignment]
    week_num = 1
    while cur_start <= last_day or week_num == 1:
        cur_end = cur_start + timedelta(days=6)
        adh = evaluate_adherence(
            db,
            user_id=user_id,
            plan_id=plan_id,
            start_date=cur_start,
            end_date=cur_end,
            as_of_date=today,
        )
        blocks.append(
            {
                "week": week_num,
                "start_date": cur_start.isoformat(),
                "end_date": cur_end.isoformat(),
                **adh,
            }
        )
        cur_start = cur_end + timedelta(days=1)
        week_num += 1
        if cur_start > last_day:
            break
    return blocks
