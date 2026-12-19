import json
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session

from models.db_models import Approval, Plan, PlanTask
from services.plan_service import NotFoundError, get_plan_for_user


class StalePlanVersionError(Exception):
    """Raised when an approval/rejection targets an outdated plan version."""


def decide_plan(
    db: Session,
    *,
    user_id: int,
    plan_id: int,
    plan_version: int,
    decision: str,
    edited_tasks: Optional[List[Dict[str, Any]]] = None,
    idempotency_key: Optional[str] = None,
) -> Tuple[Plan, Approval]:
    if decision not in ("approved", "rejected", "edited"):
        raise ValueError("Decision must be 'approved', 'rejected', or 'edited'.")

    if idempotency_key:
        existing_approval = (
            db.query(Approval)
            .filter(Approval.user_id == user_id, Approval.idempotency_key == idempotency_key)
            .first()
        )
        if existing_approval is not None:
            plan = get_plan_for_user(db, user_id, int(existing_approval.plan_id))  # type: ignore[arg-type]
            return plan, existing_approval

    plan = get_plan_for_user(db, user_id, plan_id)
    if int(plan.version) != int(plan_version):
        raise StalePlanVersionError(
            f"Stale plan version {plan_version}; current version is {plan.version}."
        )

    if plan.status not in ("draft", "pending_approval"):
        raise ValueError(f"Plan in status '{plan.status}' cannot be decided.")

    if decision in ("approved", "edited"):
        # Supersede any currently active or paused plan for this student before activating the new one
        current_active = (
            db.query(Plan)
            .filter(Plan.user_id == user_id, Plan.status.in_(["active", "paused"]), Plan.id != plan.id)
            .all()
        )
        for active_plan in current_active:
            active_plan.status = "superseded"  # type: ignore[assignment]
        db.flush()

        if decision == "edited" and edited_tasks is not None:
            db.query(PlanTask).filter(PlanTask.plan_id == plan.id).delete(synchronize_session=False)
            for t in edited_tasks:
                db.add(
                    PlanTask(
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
                )

        plan.status = "active"  # type: ignore[assignment]
    else:
        plan.status = "rejected"  # type: ignore[assignment]

    approval = Approval(
        user_id=user_id,
        plan_id=plan.id,
        plan_version=plan_version,
        decision=decision,
        idempotency_key=idempotency_key,
    )
    db.add(approval)
    db.commit()
    db.refresh(plan)
    db.refresh(approval)
    return plan, approval


def get_task_for_user(db: Session, user_id: int, task_id: int) -> PlanTask:
    task = (
        db.query(PlanTask)
        .join(Plan, Plan.id == PlanTask.plan_id)
        .filter(PlanTask.id == task_id, Plan.user_id == user_id)
        .first()
    )
    if task is None:
        raise NotFoundError("Task not found.")
    return task
