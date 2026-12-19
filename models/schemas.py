from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from datetime import datetime, timezone

class StudentData(BaseModel):
    age                     : int   = Field(..., ge=10, le=100, description="Student age between 10 and 100")
    gender                  : Literal['Male', 'Female']
    country                 : str   = Field(..., min_length=2, max_length=60)
    academic_level          : Literal['Undergraduate', 'Graduate', 'High School']
    most_used_platform      : Literal['Facebook', 'LinkedIn', 'Instagram', 'Snapchat', 'Twitter', 'YouTube', 'TikTok', 'LINE', 'KakaoTalk', 'VKontakte', 'WhatsApp', 'WeChat']
    purpose_of_use          : Literal['Networking', 'Education', 'Entertainment', 'News']
    avg_daily_usage_hours   : float = Field(..., ge=0.0, le=24.0)
    daily_unlocks           : int   = Field(..., ge=0, le=500)
    study_hours             : float = Field(..., ge=0.0, le=24.0)
    physical_activity_hours : float = Field(..., ge=0.0, le=24.0)
    sleep_hours_per_night   : float = Field(..., ge=0.0, le=24.0)
    stress_level            : Literal['Low', 'Medium', 'High', 'Very High']


class FeatureContribution(BaseModel):
    feature         : str
    impact_points   : float
    direction       : Literal['positive', 'negative', 'neutral']
    insight         : str


class ActionItem(BaseModel):
    step_number     : int
    title           : str
    recommendation  : str
    target_metric   : str


class WellnessActionPlan(BaseModel):
    risk_level          : str
    clinical_summary    : str
    grounded_guidelines : List[str]
    cited_source_ids    : List[str] = Field(default_factory=list)
    action_items        : List[ActionItem]
    advisor_type        : str
    retrieval_method    : str = "SHAP-Ranked Hybrid Vector RAG"


class PredictionResponse(BaseModel):
    predicted_mental_health_score: float
    risk_level                  : str
    assessment_id               : Optional[int] = None
    range_warnings              : List[str] = Field(default_factory=list)
    feature_contributions       : List[FeatureContribution]
    wellness_action_plan        : WellnessActionPlan
    model_version               : str = "2.0.0-regularized"


class HealthResponse(BaseModel):
    status              : str
    service             : str
    version             : str
    environment         : str
    database_connected  : bool
    model_loaded        : bool
    timestamp           : datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RegisterRequest(BaseModel):
    email      : str  = Field(..., min_length=5, max_length=255)
    password   : str  = Field(..., min_length=8, max_length=128)
    timezone   : str  = Field(default="Asia/Kolkata", min_length=2, max_length=64)
    is_18_plus : bool


class LoginRequest(BaseModel):
    email    : str = Field(..., min_length=5, max_length=255)
    password : str = Field(..., min_length=1, max_length=128)


class UserResponse(BaseModel):
    id         : int
    email      : str
    timezone   : str
    is_18_plus : bool
    is_demo    : bool
    created_at : datetime


class ConsentUpdateRequest(BaseModel):
    type    : Literal["ai_processing", "reminders", "email_reminders"]
    granted : bool
    version : str = Field(default="1.0", min_length=1, max_length=20)


class ConsentResponse(BaseModel):
    type         : str
    version      : str
    active       : bool
    granted_at   : Optional[datetime] = None
    withdrawn_at : Optional[datetime] = None


class DeleteAccountRequest(BaseModel):
    password: str = Field(..., min_length=1, max_length=128)
