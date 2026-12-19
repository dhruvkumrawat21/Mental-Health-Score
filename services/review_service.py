"""Weekly review and missed-days adaptation rules in pure Python (with optional Gemini wording)."""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import json
import logging
import re
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from sqlalchemy.orm import Session

from core.clock import student_today_for_user, utc_now
from core.planner_config import FIRST_WEEK_LIMITS, MIN_STEP
from models.db_models import Plan, PlanTask, ScheduledJob, WeeklyReview
from services.adherence_service import evaluate_adherence
from services.checkin_service import VALID_OBSTACLES
from services.goal_planner import PLANNABLE_HABITS, _moved, simulate_changes
from services.llm_client import get_default_llm_client
from services.plan_drafting import _check_time, build_tasks
from services.plan_service import NotFoundError, create_plan_draft, get_plan_for_user

logger = logging.getLogger(__name__)

MAX_MANUAL_REVIEWS_PER_DAY = 3
GEMINI_WORDING_TIMEOUT_SECONDS = 15

_TIPS_PLACE_SLEEP = "Try earplugs or an eye mask, and agree on quiet hours with your roommates."
_TIPS_FORGOT_SLEEP = "Set a daily phone alarm for winding down."
_TIPS_PLACE_SCREEN = "Keep your phone in your bag or another room when people around you are on theirs."
_TIPS_FORGOT_SCREEN = "Put a note on your lock screen to remind you."

_DATE_OR_PROMISE_RE = re.compile(
    r"\b(tomorrow|yesterday|next\s+week|brand-new\s+week|monday|tuesday|wednesday|thursday|friday|saturday|sunday|guarantee|promise|cure)\b",
    re.I,
)


class ReviewLimitError(Exception):
    """Raised when a student exceeds the daily manual review limit."""


def _extract_numbers(text: str) -> Set[str]:
    return {m.rstrip(".") for m in re.findall(r"\d+(?:\.\d+)?", text)}


def _default_gemini_wording(prompt: str) -> str:
    client = get_default_llm_client()
    if client is None:
        return ""
    # Not a "with" block: that would wait for a slow call to finish and ignore the time limit
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        fut = pool.submit(client.generate_text, prompt, temperature=0.2, max_output_tokens=120)
        return fut.result(timeout=GEMINI_WORDING_TIMEOUT_SECONDS) or ""
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _word_review_explanation(
    *,
    fallback: str,
    reason: str,
    wording_llm: Optional[Callable[[str], str]] = None,
) -> str:
    llm_fn = wording_llm if wording_llm is not None else _default_gemini_wording
    allowed_nums = _extract_numbers(reason)
    prompt = (
        "Rewrite the message below in at most 2 short, supportive sentences for a student.\n"
        "Say ONLY what is in the message. Do NOT add any numbers, dates, days of the week, promises, or extra facts.\n"
        f"Message: {json.dumps(reason)}"
    )
    try:
        candidate = " ".join(str(llm_fn(prompt)).split())
        if not candidate or len(candidate) > 320:
            return fallback
        if not _extract_numbers(candidate).issubset(allowed_nums):
            return fallback
        if _DATE_OR_PROMISE_RE.search(candidate) and not _DATE_OR_PROMISE_RE.search(reason):
            return fallback
        return candidate
    except (FuturesTimeoutError, Exception) as exc:
        logger.warning("Review wording failed: %s", type(exc).__name__)
        return fallback


def _existing_task_meta(db: Session, plan_id: int) -> Tuple[Dict[str, str], Dict[str, Optional[str]]]:
    tasks = db.query(PlanTask).filter(PlanTask.plan_id == plan_id).all()
    tips = {str(t.habit): str(t.description) for t in tasks if t.description}
    times = {str(t.habit): str(t.preferred_time) if t.preferred_time else None for t in tasks}
    return tips, times


def _plan_matches_running(
    db: Session,
    running_plan: Plan,
    candidate_changes: List[Dict[str, Any]],
    candidate_tips: Dict[str, str],
) -> bool:
    """Shared guard: returns True if the proposed tasks/times/tips are identical to the running plan."""
    goal = json.loads(str(running_plan.goal_json))
    running_changes = goal.get("changes", [])
    existing_tips, existing_times = _existing_task_meta(db, int(running_plan.id))  # type: ignore[arg-type]

    def _sig(changes: List[Dict[str, Any]], tips: Dict[str, str], times: Dict[str, Optional[str]]) -> List[Tuple[Any, ...]]:
        items = []
        for c in changes:
            h = str(c["habit"])
            items.append((h, float(c["to"]), c.get("preferred_time") or times.get(h), tips.get(h, "")))
        return sorted(items)

    return _sig(running_changes, existing_tips, existing_times) == _sig(candidate_changes, candidate_tips, existing_times)


def _create_revised_draft(
    db: Session,
    *,
    user_id: int,
    parent_plan: Plan,
    new_changes: List[Dict[str, Any]],
    reason: str,
    tip_overrides: Optional[Dict[str, str]] = None,
) -> Optional[Plan]:
    existing_tips, existing_times = _existing_task_meta(db, int(parent_plan.id))  # type: ignore[arg-type]
    merged_tips = {**existing_tips, **(tip_overrides or {})}
    merged_changes = []
    for c in new_changes:
        h = str(c["habit"])
        pt = c["preferred_time"] if "preferred_time" in c else existing_times.get(h)
        merged_changes.append({**c, "preferred_time": pt})

    if _plan_matches_running(db, parent_plan, merged_changes, merged_tips):
        return None

    goal = json.loads(str(parent_plan.goal_json))
    base_habits = dict(goal.get("base_habits", {}))
    sim_targets = {c["habit"]: c["to"] for c in merged_changes}
    simulated = simulate_changes(base_habits, [sim_targets])[0]
    new_goal = {
        **goal,
        "changes": merged_changes,
        "estimated_score": simulated["estimated_score"],
        "estimated_change": simulated["estimated_change"],
    }
    draft, _tasks = create_plan_draft(
        db,
        user_id=user_id,
        goal=new_goal,
        tasks=build_tasks(merged_changes, merged_tips),
        status="pending_approval",
        parent_plan_id=int(parent_plan.id),  # type: ignore[arg-type]
        reason=reason,
    )
    db.query(Plan).filter(
        Plan.user_id == user_id,
        Plan.status.in_(["draft", "pending_approval"]),
        Plan.id != draft.id,
    ).update({Plan.status: "superseded"}, synchronize_session=False)
    db.commit()
    db.refresh(draft)
    return draft


def close_open_questions_for_plan(db: Session, plan_id: int, *, commit: bool = False) -> int:
    count = (
        db.query(WeeklyReview)
        .filter(WeeklyReview.plan_id == plan_id, WeeklyReview.status == "awaiting_answer")
        .update({WeeklyReview.status: "closed"}, synchronize_session=False)
    )
    db.query(ScheduledJob).filter(
        ScheduledJob.plan_id == plan_id,
        ScheduledJob.type == "email_missed_days",
        ScheduledJob.status == "pending",
    ).update({ScheduledJob.status: "cancelled"}, synchronize_session=False)
    if commit:
        db.commit()
    return int(count)


def _task_on_cooldown(db: Session, user_id: int, task_id: int, today: Any) -> bool:
    answered_reviews = (
        db.query(WeeklyReview)
        .filter(WeeklyReview.user_id == user_id, WeeklyReview.obstacle_answer.isnot(None))
        .order_by(WeeklyReview.id.desc())
        .limit(20)
        .all()
    )
    for rv in answered_reviews:
        q = json.loads(str(rv.question_json or "{}"))
        if q.get("task_id") == task_id:
            ref_date = rv.review_date
            if rv.answered_at is not None:
                ref_date = rv.answered_at.date()
            if ref_date is not None and (today - ref_date).days < 7:
                return True
    return False


def ensure_missed_days_question(
    db: Session,
    *,
    user_id: int,
    plan_id: int,
) -> Optional[WeeklyReview]:
    """
    Creates (or returns existing) 'What got in the way?' question when an active task
    has 3 missed days in a row, respecting the 7-day cooldown per task. Never calls Gemini.
    """
    plan = get_plan_for_user(db, user_id, plan_id)
    if plan.status != "active":
        return None

    existing_open = (
        db.query(WeeklyReview)
        .filter(WeeklyReview.user_id == user_id, WeeklyReview.plan_id == plan.id, WeeklyReview.status == "awaiting_answer")
        .order_by(WeeklyReview.id.desc())
        .first()
    )
    if existing_open is not None:
        return existing_open

    today = student_today_for_user(db, user_id)
    win_start: date = (
        max(plan.start_date, today - timedelta(days=6))  # type: ignore[type-var,assignment]
        if plan.start_date is not None
        else today - timedelta(days=6)
    )
    adherence = evaluate_adherence(db, user_id=user_id, plan_id=plan_id, start_date=win_start, end_date=today, as_of_date=today)
    tasks = (
        db.query(PlanTask)
        .filter(PlanTask.plan_id == plan.id, PlanTask.status == "active")
        .order_by(PlanTask.id.asc())
        .all()
    )
    missed_task = next(
        (
            t
            for t in tasks
            if adherence["task_consecutive_missed"].get(int(t.id), 0) >= 3  # type: ignore[arg-type]
            and not _task_on_cooldown(db, user_id, int(t.id), today)  # type: ignore[arg-type]
        ),
        None,
    )
    if missed_task is None:
        return None

    numbers = {
        "done_count": adherence["done_count"],
        "partly_count": adherence["partly_count"],
        "missed_count": adherence["missed_count"],
        "not_answered_count": adherence["not_answered_count"],
        "expected_count": adherence["expected_count"],
        "answered_days": adherence["answered_days"],
        "completion_rate": adherence["completion_rate"],
        "answered_rate": adherence["answered_rate"],
    }
    question = {
        "question": "What got in the way?",
        "task_id": missed_task.id,
        "habit": missed_task.habit,
        "choices": list(VALID_OBSTACLES),
    }
    reason = "You missed this task three days in a row. Tell us what got in the way before we change anything."
    review = WeeklyReview(
        user_id=user_id,
        plan_id=plan.id,
        review_date=today,
        numbers_json=json.dumps(numbers),
        finding="three_missed_days",
        question_json=json.dumps(question),
        obstacle_answer=None,
        proposed_plan_id=None,
        proposal_type="ask_obstacle",
        reason=reason,
        explanation=reason,
        status="awaiting_answer",
        created_at=utc_now(),
    )
    db.add(review)
    db.commit()
    db.refresh(review)

    from services.job_service import schedule_email_job_if_eligible

    schedule_email_job_if_eligible(db, user_id=user_id, kind="missed_days", plan_id=int(plan.id))  # type: ignore[arg-type]
    return review


def _apply_obstacle_adaptation(
    db: Session,
    *,
    user_id: int,
    plan: Plan,
    target_habit: str,
    obstacle: str,
    preferred_time: Optional[str] = None,
) -> Tuple[str, Optional[int], str]:
    goal = json.loads(str(plan.goal_json))
    changes: List[Dict[str, Any]] = [dict(c) for c in goal.get("changes", [])]
    base_habits: Dict[str, Any] = dict(goal.get("base_habits", {}))

    if obstacle == "unwell":
        return (
            "offer_pause",
            None,
            "Take time to rest while you are unwell. You can pause your plan with no penalty.",
        )

    target_change = next((c for c in changes if c["habit"] == target_habit), changes[0] if changes else None)
    if target_change is None:
        return ("keep_plan", None, "Keep your current plan as it is for now.")

    if obstacle in ("no_time", "too_hard"):
        start = float(target_change["from"])
        old_to = float(target_change["to"])
        half_delta = abs(old_to - start) * 0.5
        new_to = _moved(target_habit, start, half_delta)
        can_shrink = (
            abs(new_to - start) >= MIN_STEP[target_habit]
            and abs(new_to - old_to) >= 1e-6
            and not (target_habit == "sleep_hours_per_night" and new_to < start)
        )
        if not can_shrink:
            if len(changes) > 1:
                new_changes = [c for c in changes if c["habit"] != target_habit]
                reason = "This step is already as small as it can be, so we suggest removing it for now."
                draft = _create_revised_draft(db, user_id=user_id, parent_plan=plan, new_changes=new_changes, reason=reason)
                if draft is not None:
                    return ("remove_task", int(draft.id), reason)  # type: ignore[arg-type]
            return (
                "offer_pause",
                None,
                "This step is already as small as it can be. You can pause your plan with no penalty.",
            )

        new_changes = [{**c, "to": new_to} if c["habit"] == target_habit else c for c in changes]
        reason = (
            "You said there was no time, so we made this step smaller."
            if obstacle == "no_time"
            else "You said this felt too hard, so we made this step smaller."
        )
        draft = _create_revised_draft(db, user_id=user_id, parent_plan=plan, new_changes=new_changes, reason=reason)
        if draft is None:
            return ("keep_plan", None, "Your current plan already matches this step.")
        return ("smaller_step", int(draft.id), reason)  # type: ignore[arg-type]

    if obstacle in ("forgot", "place_or_people"):
        clean_pt = _check_time(preferred_time)
        if target_habit not in ("sleep_hours_per_night", "physical_activity_hours"):
            clean_pt = None  # a clock time makes no sense for screen time or unlocks
        tip_overrides: Dict[str, str] = {}
        new_changes = [dict(c) for c in changes]
        if clean_pt is not None:
            for c in new_changes:
                if c["habit"] == target_habit:
                    c["preferred_time"] = clean_pt
            reason = (
                "You said it was easy to forget, so we moved this task to the time you chose."
                if obstacle == "forgot"
                else "You said the place or people got in the way, so we moved this task to the time you chose."
            )
            draft = _create_revised_draft(db, user_id=user_id, parent_plan=plan, new_changes=new_changes, reason=reason)
            if draft is None:
                return ("keep_plan", None, "Your current plan already uses that time.")
            return ("new_time", int(draft.id), reason)  # type: ignore[arg-type]

        if target_habit == "physical_activity_hours":
            cur_time = target_change.get("preferred_time")
            new_time = "07:30" if cur_time == "18:00" else "18:00"
            for c in new_changes:
                if c["habit"] == target_habit:
                    c["preferred_time"] = new_time
            reason = (
                "You said it was easy to forget, so we moved your movement task to a new time."
                if obstacle == "forgot"
                else "You said the place or people got in the way, so we moved your movement task to a different time."
            )
            draft = _create_revised_draft(db, user_id=user_id, parent_plan=plan, new_changes=new_changes, reason=reason)
            if draft is None:
                return ("keep_plan", None, "Your current plan already uses that time.")
            return ("new_time", int(draft.id), reason)  # type: ignore[arg-type]

        if target_habit == "sleep_hours_per_night":
            tip_overrides[target_habit] = _TIPS_FORGOT_SLEEP if obstacle == "forgot" else _TIPS_PLACE_SLEEP
        else:
            # Screen time and phone unlocks never get a preferred_time
            for c in new_changes:
                if c["habit"] == target_habit:
                    c["preferred_time"] = None
            tip_overrides[target_habit] = _TIPS_FORGOT_SCREEN if obstacle == "forgot" else _TIPS_PLACE_SCREEN

        reason = (
            "You said it was easy to forget, so we updated the tip for this task."
            if obstacle == "forgot"
            else "You said the place or people got in the way, so we updated the tip for this task."
        )
        draft = _create_revised_draft(
            db, user_id=user_id, parent_plan=plan, new_changes=new_changes, reason=reason, tip_overrides=tip_overrides
        )
        if draft is None:
            return ("keep_plan", None, "Your current plan already uses this tip.")
        return ("update_tip", int(draft.id), reason)  # type: ignore[arg-type]

    # obstacle == "not_motivated"
    existing_habits = {c["habit"] for c in changes}
    candidates = [h for h in PLANNABLE_HABITS if h not in existing_habits]
    for alt_habit in candidates:
        alt_start = float(base_habits.get(alt_habit, 1.0))
        alt_to = _moved(alt_habit, alt_start, FIRST_WEEK_LIMITS[alt_habit] * 0.5)
        if abs(alt_to - alt_start) >= MIN_STEP[alt_habit]:
            new_changes = [c for c in changes if c["habit"] != target_habit]
            new_changes.append({"habit": alt_habit, "from": alt_start, "to": alt_to, "preferred_time": None})
            reason = "Does this goal still matter to you? Here is a different habit to try instead."
            draft = _create_revised_draft(db, user_id=user_id, parent_plan=plan, new_changes=new_changes, reason=reason)
            if draft is not None:
                return ("change_habit", int(draft.id), reason)  # type: ignore[arg-type]

    if len(changes) > 1:
        new_changes = [c for c in changes if c["habit"] != target_habit]
        reason = "Does this goal still matter to you? We suggest removing this task for now."
        draft = _create_revised_draft(db, user_id=user_id, parent_plan=plan, new_changes=new_changes, reason=reason)
        if draft is not None:
            return ("remove_task", int(draft.id), reason)  # type: ignore[arg-type]
    return ("keep_plan", None, "No other safe habit step fits right now, so keep your current plan.")


def _propose_next_step(db: Session, *, user_id: int, plan: Plan) -> Tuple[str, Optional[int], str]:
    from services.exam_service import is_in_exam_window

    if is_in_exam_window(db, user_id):
        return ("keep_plan", None, "You have exams soon, so keep your current plan steady.")

    goal = json.loads(str(plan.goal_json))
    changes: List[Dict[str, Any]] = [dict(c) for c in goal.get("changes", [])]
    for idx, c in enumerate(changes):
        habit = str(c["habit"])
        cur_to = float(c["to"])
        next_to = _moved(habit, cur_to, FIRST_WEEK_LIMITS[habit] * 0.5)
        if abs(next_to - cur_to) >= MIN_STEP[habit] and not (habit == "sleep_hours_per_night" and next_to < cur_to):
            new_changes = list(changes)
            new_changes[idx] = {**c, "from": c["to"], "to": next_to}
            reason = "You had a strong week, so here is a small next step."
            draft = _create_revised_draft(db, user_id=user_id, parent_plan=plan, new_changes=new_changes, reason=reason)
            if draft is not None:
                return ("next_step", int(draft.id), reason)  # type: ignore[arg-type]
    return ("keep_plan", None, "Your habits are already at safe targets, so keep your current plan.")


def run_weekly_review(
    db: Session,
    *,
    user_id: int,
    plan_id: int,
    trigger: str = "manual",
    obstacle_answer: Optional[str] = None,
    job_id: Optional[int] = None,
    use_gemini_wording: bool = True,
    wording_llm: Optional[Callable[[str], str]] = None,
) -> WeeklyReview:
    if job_id is not None:
        existing_by_job = db.query(WeeklyReview).filter(WeeklyReview.job_id == job_id).first()
        if existing_by_job is not None:
            return existing_by_job

    plan = get_plan_for_user(db, user_id, plan_id)
    if plan.status != "active":
        raise ValueError("Reviews are only allowed for an active plan.")

    today = student_today_for_user(db, user_id)
    if trigger == "manual":
        today_count = (
            db.query(WeeklyReview)
            .filter(WeeklyReview.user_id == user_id, WeeklyReview.review_date == today)
            .count()
        )
        if today_count >= MAX_MANUAL_REVIEWS_PER_DAY:
            raise ReviewLimitError(f"At most {MAX_MANUAL_REVIEWS_PER_DAY} reviews per day are allowed.")

    win_start: date = (
        max(plan.start_date, today - timedelta(days=6))  # type: ignore[type-var,assignment]
        if plan.start_date is not None
        else today - timedelta(days=6)
    )
    adherence = evaluate_adherence(
        db, user_id=user_id, plan_id=plan_id, start_date=win_start, end_date=today, as_of_date=today
    )
    tasks = (
        db.query(PlanTask)
        .filter(PlanTask.plan_id == plan.id, PlanTask.status == "active")
        .order_by(PlanTask.id.asc())
        .all()
    )
    missed_task = next(
        (
            t
            for t in tasks
            if adherence["task_consecutive_missed"].get(int(t.id), 0) >= 3  # type: ignore[arg-type]
            and not _task_on_cooldown(db, user_id, int(t.id), today)  # type: ignore[arg-type]
        ),
        None,
    )

    numbers = {
        "done_count": adherence["done_count"],
        "partly_count": adherence["partly_count"],
        "missed_count": adherence["missed_count"],
        "not_answered_count": adherence["not_answered_count"],
        "expected_count": adherence["expected_count"],
        "answered_days": adherence["answered_days"],
        "completion_rate": adherence["completion_rate"],
        "answered_rate": adherence["answered_rate"],
    }

    if missed_task is not None and obstacle_answer is None:
        existing_open = (
            db.query(WeeklyReview)
            .filter(
                WeeklyReview.user_id == user_id,
                WeeklyReview.plan_id == plan.id,
                WeeklyReview.status == "awaiting_answer",
            )
            .order_by(WeeklyReview.id.desc())
            .first()
        )
        if existing_open is not None:
            return existing_open
        question = {
            "question": "What got in the way?",
            "task_id": missed_task.id,
            "habit": missed_task.habit,
            "choices": list(VALID_OBSTACLES),
        }
        reason = "You missed this task three days in a row. Tell us what got in the way before we change anything."
        review = WeeklyReview(
            user_id=user_id,
            plan_id=plan.id,
            job_id=job_id,
            review_date=today,
            numbers_json=json.dumps(numbers),
            finding="three_missed_days",
            question_json=json.dumps(question),
            obstacle_answer=None,
            proposed_plan_id=None,
            proposal_type="ask_obstacle",
            reason=reason,
            explanation=reason,
            status="awaiting_answer",
            created_at=utc_now(),
        )
        db.add(review)
        db.commit()
        db.refresh(review)
        if use_gemini_wording:
            review.explanation = _word_review_explanation(fallback=reason, reason=reason, wording_llm=wording_llm)  # type: ignore[assignment]
            db.commit()
            db.refresh(review)
        return review

    if obstacle_answer is not None:
        if obstacle_answer not in VALID_OBSTACLES:
            raise ValueError(f"Invalid obstacle '{obstacle_answer}'.")
        target_habit = str(missed_task.habit) if missed_task is not None else (str(tasks[0].habit) if tasks else "sleep_hours_per_night")
        proposal_type, proposed_id, reason = _apply_obstacle_adaptation(
            db, user_id=user_id, plan=plan, target_habit=target_habit, obstacle=obstacle_answer
        )
        finding = f"obstacle_{obstacle_answer}"
    elif adherence["answered_days"] < 3:
        proposal_type = "not_enough_data"
        proposed_id = None
        finding = "not_enough_data"
        reason = "There are not enough check-ins yet to change your plan. Keep going when you can."
    elif adherence["completion_rate"] >= 0.80 and adherence["answered_days"] >= 5:
        proposal_type, proposed_id, reason = _propose_next_step(db, user_id=user_id, plan=plan)
        finding = "strong_progress"
    else:
        proposal_type = "keep_plan"
        proposed_id = None
        finding = "steady"
        reason = "Your current plan looks steady. Keep going as it is."

    # Save before calling Gemini so a slow or failed LLM never loses a review.
    review = WeeklyReview(
        user_id=user_id,
        plan_id=plan.id,
        job_id=job_id,
        review_date=today,
        numbers_json=json.dumps(numbers),
        finding=finding,
        question_json=None,
        obstacle_answer=obstacle_answer,
        answered_at=utc_now() if obstacle_answer else None,
        proposed_plan_id=proposed_id,
        proposal_type=proposal_type,
        reason=reason,
        explanation=reason,
        status="completed",
        created_at=utc_now(),
    )
    db.add(review)
    db.commit()
    db.refresh(review)

    if use_gemini_wording:
        review.explanation = _word_review_explanation(fallback=reason, reason=reason, wording_llm=wording_llm)  # type: ignore[assignment]
        db.commit()
        db.refresh(review)
    return review


def answer_review_question(
    db: Session,
    *,
    user_id: int,
    review_id: int,
    obstacle: str,
    preferred_time: Optional[str] = None,
    use_gemini_wording: bool = True,
    wording_llm: Optional[Callable[[str], str]] = None,
) -> WeeklyReview:
    if obstacle not in VALID_OBSTACLES:
        raise ValueError(f"Invalid obstacle '{obstacle}'.")
    review = (
        db.query(WeeklyReview)
        .filter(WeeklyReview.id == review_id, WeeklyReview.user_id == user_id)
        .first()
    )
    if review is None:
        raise NotFoundError("Review not found.")
    if review.status != "awaiting_answer":
        raise ValueError("This review question has already been answered or closed.")

    plan = get_plan_for_user(db, user_id, int(review.plan_id))  # type: ignore[arg-type]
    if plan.status != "active":
        raise ValueError("Cannot answer a question for a plan that is no longer active.")

    qdata = json.loads(str(review.question_json or "{}"))
    target_habit = str(qdata.get("habit") or "sleep_hours_per_night")

    proposal_type, proposed_id, reason = _apply_obstacle_adaptation(
        db, user_id=user_id, plan=plan, target_habit=target_habit, obstacle=obstacle, preferred_time=preferred_time
    )

    # Save answer and proposal before calling Gemini
    review.obstacle_answer = obstacle  # type: ignore[assignment]
    review.answered_at = utc_now()  # type: ignore[assignment]
    review.proposed_plan_id = proposed_id  # type: ignore[assignment]
    review.proposal_type = proposal_type  # type: ignore[assignment]
    review.reason = reason  # type: ignore[assignment]
    review.explanation = reason  # type: ignore[assignment]
    review.status = "completed"  # type: ignore[assignment]
    db.query(ScheduledJob).filter(
        ScheduledJob.plan_id == plan.id,
        ScheduledJob.type == "email_missed_days",
        ScheduledJob.status == "pending",
    ).update({ScheduledJob.status: "cancelled"}, synchronize_session=False)
    db.commit()
    db.refresh(review)

    if use_gemini_wording:
        review.explanation = _word_review_explanation(fallback=reason, reason=reason, wording_llm=wording_llm)  # type: ignore[assignment]
        db.commit()
        db.refresh(review)
    return review


def review_to_dict(review: WeeklyReview) -> Dict[str, Any]:
    return {
        "id": review.id,
        "plan_id": review.plan_id,
        "review_date": review.review_date.isoformat() if review.review_date else None,
        "numbers": json.loads(str(review.numbers_json or "{}")),
        "finding": review.finding,
        "question": json.loads(str(review.question_json)) if review.question_json else None,
        "obstacle_answer": review.obstacle_answer,
        "proposed_plan_id": review.proposed_plan_id,
        "proposal_type": review.proposal_type,
        "reason": review.reason,
        "explanation": review.explanation,
        "status": review.status,
        "created_at": review.created_at.isoformat() if review.created_at else None,
    }
