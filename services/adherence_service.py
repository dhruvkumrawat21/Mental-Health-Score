from collections import Counter
from datetime import date, timedelta
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from models.db_models import Checkin, PlanTask
from services.plan_service import get_plan_for_user


def evaluate_adherence(
    db: Session,
    *,
    user_id: int,
    plan_id: int,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Calculates completion rate, streaks, and obstacle patterns in pure Python."""
    plan = get_plan_for_user(db, user_id, plan_id)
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
    if total == 0:
        return {
            "plan_id": plan.id,
            "total_checkins": 0,
            "done_count": 0,
            "partly_count": 0,
            "missed_count": 0,
            "completion_rate": 0.0,
            "current_streak_days": 0,
            "consecutive_missed_days": 0,
            "obstacles": {},
        }

    done_count = sum(1 for c in checkins if c.status == "done")
    partly_count = sum(1 for c in checkins if c.status == "partly")
    missed_count = sum(1 for c in checkins if c.status == "missed")
    completion_rate = round((done_count + 0.5 * partly_count) / total, 4)

    # Aggregate by date for streak calculations
    day_statuses: Dict[date, set[str]] = {}
    obstacles: Counter[str] = Counter()
    for c in checkins:
        d = c.date
        day_statuses.setdefault(d, set()).add(str(c.status))  # type: ignore[arg-type]
        if c.status in ("missed", "partly") and c.obstacle:
            obstacles[str(c.obstacle)] += 1

    sorted_days = sorted(day_statuses.keys(), reverse=True)
    current_streak = 0
    expected_day: Optional[date] = None
    for d in sorted_days:
        if expected_day is not None and d != expected_day:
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
        if expected_miss_day is not None and d != expected_miss_day:
            break
        if day_statuses[d] == {"missed"}:
            consecutive_missed += 1
            expected_miss_day = d - timedelta(days=1)
        else:
            break

    return {
        "plan_id": plan.id,
        "total_checkins": total,
        "done_count": done_count,
        "partly_count": partly_count,
        "missed_count": missed_count,
        "completion_rate": completion_rate,
        "current_streak_days": current_streak,
        "consecutive_missed_days": consecutive_missed,
        "obstacles": dict(obstacles),
    }
