from typing import Any, Dict, List, Mapping, Tuple

# Single source of truth for wellness estimate risk bands (1.0 - 10.0)
RISK_THRESHOLDS: Tuple[Tuple[float, str], ...] = (
    (4.5, "Severe"),
    (6.0, "High"),
    (7.5, "Moderate"),
)
DEFAULT_RISK_LABEL = "Thriving"

# 75th percentile of Daily_Unlocks in Student Social Media And Mental Health Impact.csv (min=62, max=273, mean=171.45)
HIGH_UNLOCKS_THRESHOLD = 204

# Training dataset numeric ranges (Student Social Media And Mental Health Impact.csv, cleaned)
TRAINING_RANGES: Dict[str, Tuple[float, float, str]] = {
    "age": (18, 24, "Age"),
    "avg_daily_usage_hours": (1.0, 8.8, "Daily screen time (hrs)"),
    "daily_unlocks": (62, 273, "Daily phone unlocks"),
    "study_hours": (0.3, 8.3, "Study hours (hrs/day)"),
    "physical_activity_hours": (0.0, 4.1, "Physical activity (hrs/day)"),
    "sleep_hours_per_night": (3.6, 9.9, "Sleep hours per night"),
}


def classify_risk_level(score: float) -> str:
    """Maps a bounded wellness estimate (1.0 - 10.0) to a risk band."""
    for upper_bound, label in RISK_THRESHOLDS:
        if score < upper_bound:
            return label
    return DEFAULT_RISK_LABEL


def check_training_range_warnings(student_data: Mapping[str, Any]) -> List[str]:
    """Returns warnings for inputs outside the dataset range the model learned from."""
    warnings: List[str] = []
    for key, (low, high, label) in TRAINING_RANGES.items():
        val = student_data.get(key)
        if val is None:
            continue
        num = float(val)
        if num < low or num > high:
            warnings.append(
                f"{label} ({val}) is outside the data this model learned from ({low} to {high})."
            )
    return warnings
