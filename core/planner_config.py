"""Limits for the goal planner. Change the numbers here, not in the planner code."""

from typing import Dict, Tuple

# Most a student may be asked to change in the first week
FIRST_WEEK_LIMITS: Dict[str, float] = {
    "sleep_hours_per_night": 1.0,  # hours more
    "avg_daily_usage_hours": 2.0,  # hours less
    "daily_unlocks": 25,  # times less
    "physical_activity_hours": 20 / 60,  # 20 minutes more
}

# Which way each habit may move
CHANGE_DIRECTION: Dict[str, int] = {
    "sleep_hours_per_night": 1,
    "avg_daily_usage_hours": -1,
    "daily_unlocks": -1,
    "physical_activity_hours": 1,
}

# Share of the first-week limit tried for each habit (the search tries every combination)
SEARCH_STEPS: Dict[str, Tuple[float, ...]] = {
    "sleep_hours_per_night": (0, 0.5, 1.0),
    "avg_daily_usage_hours": (0, 0.25, 0.5, 0.75, 1.0),
    "daily_unlocks": (0, 0.4, 1.0),
    "physical_activity_hours": (0, 0.5, 1.0),
}

# Never suggest a habit beyond these values
HABIT_FLOOR: Dict[str, float] = {"avg_daily_usage_hours": 1.0, "daily_unlocks": 62}
HABIT_CEILING: Dict[str, float] = {"sleep_hours_per_night": 9.0, "physical_activity_hours": 2.0}

# Smaller steps than these are not worth a task in a plan
MIN_STEP: Dict[str, float] = {
    "sleep_hours_per_night": 0.25,
    "avg_daily_usage_hours": 0.25,
    "daily_unlocks": 8,
    "physical_activity_hours": 10 / 60,
}

# Public-health guidance for adults (guideline SLEEP_01). It outranks the score.
ADULT_MIN_SLEEP_HOURS = 7.0

# Two options closer than this are "about equal": the model cannot tell them apart
ABOUT_EQUAL_POINTS = 0.1

PLAN_LENGTH_DAYS = 7
