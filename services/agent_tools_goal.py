"""Goal tools for the agent. They test changes and prepare a draft. None of them can approve a plan."""

from typing import Any, Callable, Dict, List, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from core.planner_config import FIRST_WEEK_LIMITS
from services.agent_tools_read import _tool_result
from services.goal_planner import PLANNABLE_HABITS, PlannerError, find_goal_options, simulate_changes

HABIT_LIST = ", ".join(PLANNABLE_HABITS)
NO_DAY = "There is no saved day to plan from. Ask the student to describe an ordinary day first."

BaseHabits = Callable[[], Optional[Dict[str, Any]]]


class _Change(BaseModel):
    sleep_hours_per_night: Optional[float] = Field(default=None, description="New hours of sleep a night.")
    avg_daily_usage_hours: Optional[float] = Field(default=None, description="New hours of screen time a day.")
    daily_unlocks: Optional[int] = Field(default=None, description="New phone unlocks a day.")
    physical_activity_hours: Optional[float] = Field(default=None, description="New hours of movement a day.")


class _SimulateInput(BaseModel):
    options: List[_Change] = Field(..., min_length=1, max_length=5, description="Up to 5 sets of new habit values.")
    reason: str = Field(default="Test a change to the student's habits.")


class _FindInput(BaseModel):
    target_score: float = Field(..., ge=1, le=10, description="The score the student wants.")
    locked_habits: List[str] = Field(
        default_factory=list,
        description=f"Habits the student does not want to change, from: {HABIT_LIST}. Study time never changes.",
    )
    max_sleep_increase_hours: Optional[float] = Field(default=None, ge=0, description="Only if the student set a smaller limit.")
    max_screen_cut_hours: Optional[float] = Field(default=None, ge=0, description="Only if the student set a smaller limit.")
    max_unlock_cut: Optional[float] = Field(default=None, ge=0, description="Only if the student set a smaller limit.")
    max_activity_increase_minutes: Optional[float] = Field(
        default=None, ge=0, description="Only if the student set a smaller limit."
    )
    reason: str = Field(default="Look for small changes that move towards the goal.")


class _DraftInput(BaseModel):
    option_id: str = Field(..., description="A, B or C, exactly as returned by find_goal_options.")
    reason: str = Field(default="Prepare the option the student chose.")


def build_goal_tools(get_base: BaseHabits) -> List[StructuredTool]:
    def _simulate(options: List[_Change], reason: str = "") -> Dict[str, Any]:
        base = get_base()
        if base is None:
            return _tool_result("not_found", message=NO_DAY)
        try:
            values = [(o if isinstance(o, _Change) else _Change(**o)).model_dump(exclude_none=True) for o in options]
            return _tool_result(
                "success",
                data={"options": simulate_changes(base, values)},
                message="These are patterns in the data, not promises. Nothing was saved.",
            )
        except PlannerError as exc:
            return _tool_result("validation_error", message=str(exc))

    def _find(
        target_score: float,
        locked_habits: Optional[List[str]] = None,
        max_sleep_increase_hours: Optional[float] = None,
        max_screen_cut_hours: Optional[float] = None,
        max_unlock_cut: Optional[float] = None,
        max_activity_increase_minutes: Optional[float] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        base = get_base()
        if base is None:
            return _tool_result("not_found", message=NO_DAY)
        asked: Dict[str, Optional[float]] = {
            "sleep_hours_per_night": max_sleep_increase_hours,
            "avg_daily_usage_hours": max_screen_cut_hours,
            "daily_unlocks": max_unlock_cut,
            "physical_activity_hours": None
            if max_activity_increase_minutes is None
            else max_activity_increase_minutes / 60,
        }
        tighter = {h: v for h, v in asked.items() if v is not None and v < FIRST_WEEK_LIMITS[h]}
        try:
            result = find_goal_options(
                base, target_score, locked_habits=locked_habits or [], tighter_limits=tighter or None
            )
            return _tool_result("success", data=result, message="Nothing was saved. The student chooses an option.")
        except PlannerError as exc:
            return _tool_result("validation_error", message=str(exc))

    def _draft(option_id: str, reason: str = "") -> Dict[str, Any]:
        # The graph handles this call itself, because it needs the options already shown in this chat.
        return _tool_result("validation_error", message="Call find_goal_options first.")

    return [
        StructuredTool.from_function(
            func=_simulate,
            name="simulate_habit_change",
            description="Test what-if values for sleep, screen time, unlocks or movement. Saves nothing.",
            args_schema=_SimulateInput,
        ),
        StructuredTool.from_function(
            func=_find,
            name="find_goal_options",
            description="Search all safe first-week changes for a target score. Returns up to 3 options, or the nearest result.",
            args_schema=_FindInput,
        ),
        StructuredTool.from_function(
            func=_draft,
            name="create_plan_draft",
            description=(
                "Prepare a plan from an option the student has chosen. The draft is not active: "
                "only the student can approve it, with a button."
            ),
            args_schema=_DraftInput,
        ),
    ]
