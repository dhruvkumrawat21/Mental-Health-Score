"""
Goal planner. Plain Python, no LLM.

It tries every allowed combination of small habit changes on the simulation model and returns up to three
options. The displayed score always comes from the main model; the simulation model only supplies the
difference between two days.
"""

import itertools
from typing import Any, Dict, List, Mapping, Optional, Sequence

import joblib
import pandas as pd
from sqlalchemy.orm import Session

from core.config import SIMULATION_MODEL_PATH
from core.planner_config import (
    ABOUT_EQUAL_POINTS,
    ADULT_MIN_SLEEP_HOURS,
    CHANGE_DIRECTION,
    FIRST_WEEK_LIMITS,
    HABIT_CEILING,
    HABIT_FLOOR,
    MIN_STEP,
    SEARCH_STEPS,
)
from models.db_models import AssessmentRecord
from models.schemas import StudentData

PLANNABLE_HABITS = tuple(FIRST_WEEK_LIMITS)
HABIT_FIELDS = tuple(StudentData.model_fields)

_simulation_model: Any = None


class PlannerError(ValueError):
    """The request cannot be planned. The message is safe to show to the student."""


def _get_simulation_model() -> Any:
    global _simulation_model
    if _simulation_model is None:
        model = joblib.load(SIMULATION_MODEL_PATH)
        model.named_steps["rf"].n_jobs = 1  # small batches are faster without extra threads
        _simulation_model = model
    return _simulation_model


def _to_frame(days: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    from services.agent_tools_read import _build_model_df

    return pd.concat([_build_model_df(dict(day)) for day in days[:1]] * len(days), ignore_index=True).assign(
        Avg_Daily_Usage_Hours=[float(d["avg_daily_usage_hours"]) for d in days],
        Daily_Unlocks=[float(d["daily_unlocks"]) for d in days],
        Physical_Activity_Hours=[float(d["physical_activity_hours"]) for d in days],
        Sleep_Hours_Per_Night=[float(d["sleep_hours_per_night"]) for d in days],
    )


def current_estimate(base: Mapping[str, Any]) -> float:
    """The displayed score, always from the main model."""
    from services.agent_tools_read import predict_wellness

    result = predict_wellness(dict(base))
    if result["status"] != "success":
        raise PlannerError("I could not work out your current estimate from these details.")
    return float(result["data"]["predicted_score"])


def latest_saved_day(db: Session, user_id: int) -> Optional[Dict[str, Any]]:
    """The student's own latest saved habits."""
    row = (
        db.query(AssessmentRecord)
        .filter(AssessmentRecord.user_id == user_id)
        .order_by(AssessmentRecord.created_at.desc(), AssessmentRecord.id.desc())
        .first()
    )
    return {field: getattr(row, field) for field in HABIT_FIELDS} if row is not None else None


def _limits(tighter: Optional[Mapping[str, float]]) -> Dict[str, float]:
    """A student may ask for smaller limits. Nobody may ask for bigger ones."""
    limits = dict(FIRST_WEEK_LIMITS)
    for habit, value in (tighter or {}).items():
        if habit in limits and value is not None:
            limits[habit] = max(0.0, min(limits[habit], float(value)))
    return limits


def _round(habit: str, value: float) -> float:
    return int(round(value)) if habit == "daily_unlocks" else round(value, 2)


def _moved(habit: str, start: float, size: float) -> float:
    """The new value after moving a habit by `size` in its helpful direction, kept inside safe values."""
    target = start + CHANGE_DIRECTION[habit] * size
    if habit in HABIT_FLOOR:
        target = min(start, max(target, HABIT_FLOOR[habit]))
    if habit in HABIT_CEILING:
        target = max(start, min(target, HABIT_CEILING[habit]))
    return _round(habit, target)


def _day_hours(day: Mapping[str, Any]) -> float:
    return sum(
        float(day[k])
        for k in ("sleep_hours_per_night", "study_hours", "physical_activity_hours", "avg_daily_usage_hours")
    )


def _fits_in_a_day(base: Mapping[str, Any], day: Mapping[str, Any]) -> bool:
    # A student can study on a screen, so a saved day may already add up to more than 24 hours.
    # In that case only allow changes that do not make the day longer.
    return _day_hours(day) <= max(24.0, _day_hours(base)) + 1e-9


def list_changes(base: Mapping[str, Any], day: Mapping[str, Any]) -> List[Dict[str, Any]]:
    return [
        {"habit": h, "from": _round(h, float(base[h])), "to": day[h]}
        for h in PLANNABLE_HABITS
        if abs(float(day[h]) - float(base[h])) > 1e-6
    ]


def _effort(changes: List[Dict[str, Any]]) -> float:
    """Simple effort score: share of each first-week limit used, plus a little for every extra habit."""
    return round(
        sum(abs(c["to"] - c["from"]) / FIRST_WEEK_LIMITS[c["habit"]] + 0.25 for c in changes), 4
    )


def simulate_changes(base: Mapping[str, Any], options: Sequence[Mapping[str, float]]) -> List[Dict[str, Any]]:
    """Predicted difference for each set of new habit values. Saves nothing."""
    days = []
    for option in options:
        unknown = set(option) - set(PLANNABLE_HABITS)
        if unknown:
            raise PlannerError("I can only test sleep, screen time, phone unlocks and movement.")
        days.append({**base, **{h: _round(h, float(v)) for h, v in option.items()}})
    predictions = _get_simulation_model().predict(_to_frame([base, *days]))
    score = current_estimate(base)
    results = []
    for day, predicted in zip(days, predictions[1:], strict=True):
        changes = list_changes(base, day)
        gain = float(predicted - predictions[0])
        results.append(
            {
                "changes": changes,
                "estimated_change": round(gain, 2),
                "estimated_score": round(max(1.0, min(10.0, score + gain)), 2),
                "within_first_week_limits": _fits_in_a_day(base, day)
                and all(_is_allowed(c["habit"], c["from"], c["to"]) for c in changes),
            }
        )
    return results


def _is_allowed(habit: str, start: float, target: float, limit: Optional[float] = None) -> bool:
    size = (target - start) * CHANGE_DIRECTION[habit]
    if size < -1e-6 or size > (FIRST_WEEK_LIMITS[habit] if limit is None else limit) + 0.011:
        return False
    return abs(_moved(habit, start, size) - _round(habit, target)) < 0.011


def _pick_different(ranked: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    """Keeps the best-ranked options that change a different set of habits."""
    picked: List[Dict[str, Any]] = []
    for option in ranked:
        habits = {c["habit"] for c in option["changes"]}
        if all(habits != {c["habit"] for c in p["changes"]} for p in picked):
            picked.append(option)
        if len(picked) == count:
            break
    return picked


def find_goal_options(
    base: Mapping[str, Any],
    target_score: float,
    *,
    locked_habits: Sequence[str] = (),
    tighter_limits: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """
    Tries every allowed combination for the first week.

    Returns status "reachable", "not_reachable" (with the nearest result and what blocked it),
    "already_there" or "nothing_to_change".
    """
    target = round(max(1.0, min(10.0, float(target_score))), 1)
    base = StudentData(**{f: base[f] for f in HABIT_FIELDS}).model_dump()
    locked = [h for h in PLANNABLE_HABITS if h in set(locked_habits)]
    limits = _limits(tighter_limits)
    score = current_estimate(base)

    choices: List[List[float]] = []
    for habit in PLANNABLE_HABITS:
        start = float(base[habit])
        values = [_round(habit, start)]
        if habit not in locked:
            for share in SEARCH_STEPS[habit][1:]:
                value = _moved(habit, start, share * limits[habit])
                # A habit already near its safe end leaves a step too small to matter, such as 6 minutes
                if abs(value - start) < MIN_STEP[habit] - 1e-6:
                    continue
                if value not in values:
                    values.append(value)
        choices.append(values)

    short_sleep = float(base["sleep_hours_per_night"]) < ADULT_MIN_SLEEP_HOURS
    add_sleep = short_sleep and len(choices[0]) > 1

    days = []
    for combo in itertools.product(*choices):
        day = {**base, **dict(zip(PLANNABLE_HABITS, combo, strict=True))}
        if not list_changes(base, day) or not _fits_in_a_day(base, day):
            continue
        # Short sleep is below public-health guidance, so every option includes more of it,
        # even when the model gives it little credit.
        if add_sleep and day["sleep_hours_per_night"] <= base["sleep_hours_per_night"]:
            continue
        days.append(day)

    result: Dict[str, Any] = {
        "target_score": target,
        "current_score": score,
        "base_habits": base,
        "locked_habits": locked,
        "combinations_tried": len(days),
        "options": [],
        "best_possible_score": score,
        "blocked_by": None,
        "sleep_note": short_sleep,
    }
    if not days:
        result["status"] = "already_there" if score >= target else "nothing_to_change"
        return result

    predictions = _get_simulation_model().predict(_to_frame([base, *days]))
    tried: List[Dict[str, Any]] = []
    for day, predicted in zip(days, predictions[1:], strict=True):
        changes = list_changes(base, day)
        gain = float(predicted - predictions[0])
        tried.append(
            {
                "changes": changes,
                "effort": _effort(changes),
                "estimated_change": round(gain, 2),
                "estimated_score": round(max(1.0, min(10.0, score + gain)), 2),
            }
        )

    best_score = max(o["estimated_score"] for o in tried)
    result["best_possible_score"] = best_score

    if score >= target:
        result["status"] = "already_there"
    else:
        result["status"] = "reachable" if best_score >= target else "not_reachable"

    if result["status"] == "reachable":
        enough = [o for o in tried if o["estimated_score"] >= target]
        ranked = sorted(enough, key=lambda o: (o["effort"], -o["estimated_change"]))
        options = _pick_different(ranked, 3)
    else:
        # Biggest step first, but among options the model cannot tell apart prefer the easier one
        near_best = [o for o in tried if o["estimated_score"] >= best_score - ABOUT_EQUAL_POINTS / 2]
        strongest = min(near_best, key=lambda o: o["effort"])
        by_value = sorted(tried, key=lambda o: (-(o["estimated_change"] / o["effort"]), o["effort"]))
        easiest = sorted(tried, key=lambda o: (o["effort"], -o["estimated_change"]))
        options = _pick_different([strongest, *by_value[:1], *easiest], 3)
        # When few habits can change, still offer a clearly easier version of the same ones
        if len(options) < 3 and all(
            easiest[0]["effort"] < o["effort"]
            and o["estimated_change"] - easiest[0]["estimated_change"] >= ABOUT_EQUAL_POINTS
            for o in options
        ):
            options.append(easiest[0])

    if result["status"] == "not_reachable":
        result["blocked_by"] = "locked_habits" if _locks_matter(base, target, locked, tighter_limits) else "first_week_limits"

    # Do not offer a change that does nothing, unless it fixes short sleep
    options = [o for o in options if o["estimated_change"] >= 0.05 or add_sleep]
    options.sort(key=lambda o: -o["estimated_change"])
    for letter, option in zip("ABC", options, strict=False):
        option["option_id"] = letter
    for option in options:
        option["about_equal_to"] = [
            o["option_id"]
            for o in options
            if o is not option and abs(o["estimated_change"] - option["estimated_change"]) < ABOUT_EQUAL_POINTS
        ]
        option["is_easiest"] = option["effort"] == min(o["effort"] for o in options)
    result["options"] = options
    return result


def _locks_matter(
    base: Mapping[str, Any], target: float, locked: List[str], tighter: Optional[Mapping[str, float]]
) -> bool:
    """True when the goal would be reachable without the student's own locks or smaller limits."""
    if not locked and not tighter:
        return False
    return find_goal_options(base, target)["status"] == "reachable"


def describe_result(result: Mapping[str, Any]) -> str:
    """A plain summary in fixed words, used without Gemini and when Gemini fails."""
    target, score, options = result["target_score"], result["current_score"], result["options"]
    if result["status"] == "already_there":
        return f"Your estimate is already {score:.1f}, so you are at {target:g} now. Keep the habits that are working."
    if result["status"] == "nothing_to_change":
        return "Everything is set to stay the same, so there is nothing to try. Free at least one habit."
    if not options:
        return (
            f"Your habits are already in a good range. Small changes in one week would not clearly move "
            f"your estimate from {score:.1f}."
        )
    if result["status"] == "reachable":
        text = f"{target:g} looks possible. Students with days like these tend to have an estimate of {target:g} or more."
    else:
        text = (
            f"{target:g} is too far for one week. The nearest I found is about {options[0]['estimated_score']:.1f}, "
            f"up from {score:.1f}. Start with one week, then we look again."
        )
        if result["blocked_by"] == "locked_habits":
            text += " Freeing one of the habits you kept would get you there."
    if result["sleep_note"] and "sleep_hours_per_night" not in result["locked_habits"]:
        text += " Every option adds some sleep, because adults need at least 7 hours."
    elif result["sleep_note"]:
        text += " You asked to keep your sleep the same, but adults need at least 7 hours."
    return text
