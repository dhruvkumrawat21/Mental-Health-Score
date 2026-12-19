import json
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from models.db_models import Plan, PlanTask


class NotFoundError(Exception):
    """Raised when a record does not exist or belongs to another student."""


def create_plan_draft(
    db: Session,
    *,
    user_id: int,
    goal: Dict[str, Any],
    tasks: List[Dict[str, Any]],
    status: str = "pending_approval",
    parent_plan_id: Optional[int] = None,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    reason: Optional[str] = None,
    idempotency_key: Optional[str] = None,
) -> Tuple[Plan, List[PlanTask]]:
    if idempotency_key:
        existing = (
            db.query(Plan)
            .filter(Plan.user_id == user_id, Plan.idempotency_key == idempotency_key)
            .first()
        )
        if existing is not None:
            existing_tasks = (
                db.query(PlanTask).filter(PlanTask.plan_id == existing.id).order_by(PlanTask.id.asc()).all()
            )
            return existing, existing_tasks

    if status == "active":
        raise ValueError("Plans cannot be created directly as active; approval is required.")

    version = 1
    if parent_plan_id is not None:
        parent = db.query(Plan).filter(Plan.id == parent_plan_id, Plan.user_id == user_id).first()
        if parent is None:
            raise NotFoundError("Parent plan not found.")
        latest_version = (
            db.query(Plan)
            .filter(Plan.user_id == user_id)
            .order_by(Plan.version.desc())
            .first()
        )
        version = int(latest_version.version) + 1 if latest_version is not None else int(parent.version) + 1
    else:
        latest_plan = (
            db.query(Plan)
            .filter(Plan.user_id == user_id)
            .order_by(Plan.version.desc())
            .first()
        )
        if latest_plan is not None:
            version = int(latest_plan.version) + 1

    plan = Plan(
        user_id=user_id,
        parent_plan_id=parent_plan_id,
        version=version,
        goal_json=json.dumps(goal),
        status=status,
        start_date=start_date,
        end_date=end_date,
        reason=reason,
        idempotency_key=idempotency_key,
    )
    db.add(plan)
    db.flush()

    created_tasks: List[PlanTask] = []
    for t in tasks:
        task = PlanTask(
            plan_id=plan.id,
            title=str(t["title"]),
            description=t.get("description"),
            habit=str(t["habit"]),
            amount=t.get("amount"),
            cadence=str(t.get("cadence", "daily")),
            preferred_time=t.get("preferred_time"),
            source_ids=json.dumps(t.get("source_ids", [])),
            status="active",
        )
        db.add(task)
        created_tasks.append(task)

    db.commit()
    db.refresh(plan)
    for task in created_tasks:
        db.refresh(task)
    return plan, created_tasks


def get_plan_for_user(db: Session, user_id: int, plan_id: int) -> Plan:
    plan = db.query(Plan).filter(Plan.id == plan_id, Plan.user_id == user_id).first()
    if plan is None:
        raise NotFoundError("Plan not found.")
    return plan


def get_active_plan(db: Session, user_id: int) -> Optional[Tuple[Plan, List[PlanTask]]]:
    plan = db.query(Plan).filter(Plan.user_id == user_id, Plan.status == "active").first()
    if plan is None:
        return None
    tasks = db.query(PlanTask).filter(PlanTask.plan_id == plan.id).order_by(PlanTask.id.asc()).all()
    return plan, tasks


def list_user_plans(db: Session, user_id: int) -> List[Plan]:
    return (
        db.query(Plan)
        .filter(Plan.user_id == user_id)
        .order_by(Plan.version.desc(), Plan.id.desc())
        .all()
    )


def get_tasks_for_plan(db: Session, user_id: int, plan_id: int) -> List[PlanTask]:
    plan = get_plan_for_user(db, user_id, plan_id)
    return db.query(PlanTask).filter(PlanTask.plan_id == plan.id).order_by(PlanTask.id.asc()).all()


def pause_or_resume_plan(db: Session, user_id: int, plan_id: int, pause: bool) -> Plan:
    plan = get_plan_for_user(db, user_id, plan_id)
    if pause:
        if plan.status != "active":
            raise ValueError("Only an active plan can be paused.")
        plan.status = "paused"  # type: ignore[assignment]
    else:
        if plan.status != "paused":
            raise ValueError("Only a paused plan can be resumed.")
        existing_active = (
            db.query(Plan)
            .filter(Plan.user_id == user_id, Plan.status == "active", Plan.id != plan.id)
            .first()
        )
        if existing_active is not None:
            existing_active.status = "superseded"  # type: ignore[assignment]
        plan.status = "active"  # type: ignore[assignment]

    db.commit()
    db.refresh(plan)
    return plan
