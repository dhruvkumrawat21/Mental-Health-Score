"""Structured habit & intent extraction (Gemini structured output with validated regex fallback)."""

import logging
import re
from typing import Any, Callable, Dict, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from core.config import GEMINI_API_KEY, GEMINI_MODEL

logger = logging.getLogger(__name__)

IntentType = Literal["question", "explain", "review", "goal", "assessment", "checkin", "other"]

ALLOWED_GENDERS = {"Male", "Female"}
ALLOWED_LEVELS = {"Undergraduate", "Graduate", "High School"}
ALLOWED_PLATFORMS = {
    "Facebook", "LinkedIn", "Instagram", "Snapchat", "Twitter", "YouTube",
    "TikTok", "LINE", "KakaoTalk", "VKontakte", "WhatsApp", "WeChat",
}
ALLOWED_PURPOSES = {"Networking", "Education", "Entertainment", "News"}
ALLOWED_STRESS = {"Low", "Medium", "High", "Very High"}

PLAIN_FIELD_LABELS = {
    "age": "age",
    "gender": "gender",
    "country": "country",
    "academic_level": "academic level",
    "most_used_platform": "most-used app",
    "purpose_of_use": "main purpose",
    "avg_daily_usage_hours": "daily screen time",
    "daily_unlocks": "daily phone unlocks",
    "study_hours": "study time",
    "physical_activity_hours": "physical activity",
    "sleep_hours_per_night": "sleep hours",
    "stress_level": "stress level",
}


class HabitIntakeSchema(BaseModel):
    intent: IntentType = Field(
        default="other",
        description=(
            "Use 'question' for general health questions (including 'Should I sleep 8 hours?' or "
            "'Is my sleep goal of 8 hours healthy?'), 'explain' for asking why a saved score is low/high, "
            "'review' for comparing progress or adherence, 'goal' only when asking to build/reach a plan or target score, "
            "'checkin' when the student clearly reports completing, partly doing, or missing a plan task, "
            "'assessment' when sharing personal daily habits, otherwise 'other'."
        ),
    )
    age: Optional[int] = None
    gender: Optional[str] = None
    country: Optional[str] = None
    academic_level: Optional[str] = None
    most_used_platform: Optional[str] = None
    purpose_of_use: Optional[str] = None
    avg_daily_usage_hours: Optional[float] = None
    daily_unlocks: Optional[int] = None
    study_hours: Optional[float] = None
    physical_activity_hours: Optional[float] = None
    sleep_hours_per_night: Optional[float] = None
    stress_level: Optional[str] = None


def validate_habit_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Validates and filters habit values against StudentData bounds and allowed options."""
    clean: Dict[str, Any] = {}

    if raw.get("age") is not None:
        try:
            age = int(raw["age"])
            if 10 <= age <= 100:
                clean["age"] = age
        except (TypeError, ValueError):
            pass

    if raw.get("gender") in ALLOWED_GENDERS:
        clean["gender"] = raw["gender"]

    if isinstance(raw.get("country"), str) and 2 <= len(raw["country"].strip()) <= 60:
        clean["country"] = raw["country"].strip()

    if raw.get("academic_level") in ALLOWED_LEVELS:
        clean["academic_level"] = raw["academic_level"]

    if raw.get("most_used_platform") in ALLOWED_PLATFORMS:
        clean["most_used_platform"] = raw["most_used_platform"]

    if raw.get("purpose_of_use") in ALLOWED_PURPOSES:
        clean["purpose_of_use"] = raw["purpose_of_use"]

    for float_field in (
        "avg_daily_usage_hours",
        "study_hours",
        "physical_activity_hours",
        "sleep_hours_per_night",
    ):
        if raw.get(float_field) is not None:
            try:
                val = float(raw[float_field])
                if 0.0 <= val <= 24.0:
                    clean[float_field] = round(val, 2)
            except (TypeError, ValueError):
                pass

    if raw.get("daily_unlocks") is not None:
        try:
            unlocks = int(raw["daily_unlocks"])
            if 0 <= unlocks <= 500:
                clean["daily_unlocks"] = unlocks
        except (TypeError, ValueError):
            pass

    if raw.get("stress_level") in ALLOWED_STRESS:
        clean["stress_level"] = raw["stress_level"]

    return clean


def _is_question_text(text: str) -> bool:
    stripped = text.strip().lower()
    if stripped.endswith("?"):
        return True
    return bool(re.match(r"^(?:should\s+i|is\s+my|is\s+it|can\s+i|do\s+i\s+need|what\s+if|why|how)\b", stripped))


def classify_intent_regex(text: str) -> IntentType:
    lowered = text.lower().strip()
    if re.search(r"\b(my\s+score|why\s+is\s+my\s+score|explain\s+my)\b", lowered):
        return "explain"
    if re.search(
        r"\b(i\s+(?:did|finished|completed|missed|skipped)\s+(?:my|today'?s)\b|check[\s-]?in\b|partly\s+did\b)",
        lowered,
    ):
        return "checkin"
    if re.search(r"\b(better|progress|improv|compar|adherence|streak|missed)\b", lowered):
        return "review"
    if re.search(r"\bis\s+my\s+.*\bgoal\b.*\b(healthy|good|ok|okay|safe)\b", lowered):
        return "question"
    if re.search(r"\b(how\s+do\s+i\s+get\s+to|(?:reach|hit|score\s+of|get\s+(?:me\s+)?to)\s+(?:a\s+)?(?:score\s+of\s+)?\d|make\s+(?:me\s+)?a\s+plan|create\s+a\s+plan|set\s+a\s+goal)\b", lowered):
        return "goal"
    if not _is_question_text(text) and re.search(
        r"\b(sleep|get\s+\d|sota|screen|unlock|study|hours|ghante|instagram|tiktok|youtube)\b",
        lowered,
    ) and re.search(r"\d", lowered):
        return "assessment"
    if _is_question_text(text):
        return "question"
    return "other"


def find_goal_score(text: str) -> Optional[float]:
    """The target score in a goal message, when it is written as a number from 1 to 10."""
    match = re.search(r"\b(?:to|of|reach|hit|score)\s+(10(?:\.0)?|[1-9](?:\.\d)?)\b(?!\s*(?:hours?|hrs?|ghante|am|pm|%))", text.lower())
    return float(match.group(1)) if match else None


def extract_habits_regex(text: str) -> Dict[str, Any]:
    """Regex fallback that ignores questions and validates extracted numbers."""
    if _is_question_text(text):
        return {}

    raw: Dict[str, Any] = {}
    lowered = text.lower()

    sleep_match = re.search(
        r"(?:sleep(?:ing)?|get)\s*(?:about|around|for)?\s*(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)(?:\s+of\s+sleep)?|"
        r"(\d+(?:\.\d+)?)\s*(?:ghante|hrs?|hours?)\s*(?:sleep|sota|soti)",
        lowered,
    )
    if sleep_match:
        val = sleep_match.group(1) or sleep_match.group(2)
        raw["sleep_hours_per_night"] = float(val)

    screen_match = re.search(
        r"(?:screen(?:\s*time)?|phone)\s*(?:about|around|for|is)?\s*(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)",
        lowered,
    )
    if screen_match:
        raw["avg_daily_usage_hours"] = float(screen_match.group(1))

    unlocks_match = re.search(r"(\d+)\s*(?:phone\s*)?unlocks", lowered)
    if unlocks_match:
        raw["daily_unlocks"] = int(unlocks_match.group(1))

    study_match = re.search(r"study(?:ing)?\s*(?:about|around|for)?\s*(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)", lowered)
    if study_match:
        raw["study_hours"] = float(study_match.group(1))

    act_match = re.search(r"(?:exercise|walk|activity|workout)\s*(?:about|around|for)?\s*(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)", lowered)
    if act_match:
        raw["physical_activity_hours"] = float(act_match.group(1))

    age_match = re.search(r"\b(?:i am|age|aged)\s*(\d{2})\b", lowered)
    if age_match:
        raw["age"] = int(age_match.group(1))

    for plat in ALLOWED_PLATFORMS:
        if re.search(rf"\b{re.escape(plat.lower())}\b", lowered):
            raw["most_used_platform"] = plat
            break

    for stress in ("Very High", "Medium", "High", "Low"):
        if re.search(
            rf"\b{re.escape(stress.lower())}\s+stress\b|\bstress\s*(?:is|=|:)?\s*{re.escape(stress.lower())}\b",
            lowered,
        ):
            raw["stress_level"] = stress
            break

    return validate_habit_dict(raw)


def asks_for_estimate(text: str) -> bool:
    """True when the student asks for a score, so the habit form is the right next step."""
    return bool(re.search(r"\b(estimate|score|predict\w*|assess\w*|check|rate)\b", text.lower()))


def extract_intent_and_habits(
    text: str,
    *,
    structured_extractor: Optional[Callable[[str], HabitIntakeSchema]] = None,
) -> Tuple[IntentType, Dict[str, Any]]:
    """
    Uses Gemini structured output (or an injected extractor in tests) to classify intent
    and extract only habits the student states about themselves. Falls back to regex.
    """
    if structured_extractor is not None:
        try:
            parsed = structured_extractor(text)
            return parsed.intent, validate_habit_dict(parsed.model_dump())
        except Exception:
            logger.warning("Structured habit extractor failed; using regex fallback.")

    if GEMINI_API_KEY and len(GEMINI_API_KEY.strip()) > 10:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                google_api_key=GEMINI_API_KEY,
                temperature=0.0,
                timeout=15,
            ).with_structured_output(HabitIntakeSchema)
            prompt = (
                "Extract the student's intent and ONLY the habits they explicitly state about themselves.\n"
                "Rules:\n"
                "- If the message is a question like 'Should I sleep 8 hours?' or 'Is my sleep goal of 8 hours healthy?', "
                "set intent='question' and leave ALL habit fields null.\n"
                "- Never guess unknown fields; leave them null.\n"
                "- Understand English and Hinglish (e.g. '5 ghante sota hu' -> sleep_hours_per_night=5.0).\n"
                f"Message: {text[:1500]}"
            )
            res = llm.invoke(prompt)
            if isinstance(res, HabitIntakeSchema):
                return res.intent, validate_habit_dict(res.model_dump())
        except Exception:
            logger.warning("Gemini structured intake failed; using regex fallback.")

    return classify_intent_regex(text), extract_habits_regex(text)
