"""Email reminder preferences and signed one-click unsubscribe endpoints."""

import logging
from datetime import date
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.database import get_db
from core.security import get_current_user, limiter, verify_same_origin
from models.db_models import User
from services.email_service import (
    EmailDeliveryError,
    EmailTimeoutError,
    get_or_create_preferences,
    preferences_to_dict,
    send_test_email,
    unsubscribe_with_token,
    update_email_preferences,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Email Reminders"])


class PreferencesUpdateRequest(BaseModel):
    enabled: Optional[bool] = None
    preferred_time: Optional[str] = Field(default=None, max_length=5)
    quiet_start: Optional[str] = Field(default=None, max_length=5)
    quiet_end: Optional[str] = Field(default=None, max_length=5)
    paused_until: Optional[date] = None
    clear_pause: bool = False


def _user_id(user: User) -> int:
    return int(user.id)  # type: ignore[arg-type]


@router.get("/api/reminders/preferences")
def get_reminder_preferences(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    pref = get_or_create_preferences(db, _user_id(user))
    return preferences_to_dict(pref)


@router.put("/api/reminders/preferences")
def put_reminder_preferences(
    request: Request,
    payload: PreferencesUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Dict[str, Any]:
    try:
        pref = update_email_preferences(
            db,
            user_id=_user_id(user),
            enabled=payload.enabled,
            preferred_time=payload.preferred_time,
            quiet_start=payload.quiet_start,
            quiet_end=payload.quiet_end,
            paused_until=payload.paused_until,
            clear_pause=payload.clear_pause,
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return preferences_to_dict(pref)


@router.post("/api/reminders/test-email")
@limiter.limit("3/hour")
def post_test_email(
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
) -> Dict[str, Any]:
    if not get_or_create_preferences(db, _user_id(user)).enabled:
        raise HTTPException(status.HTTP_409_CONFLICT, "Turn on email updates first.")
    try:
        send_test_email(_user_id(user), str(user.email))
    except (EmailDeliveryError, EmailTimeoutError) as exc:
        logger.warning("Test email failed: %s", exc)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "The test email could not be sent. Please try again later."
        ) from exc
    return {"status": "sent"}


@router.get("/api/reminders/unsubscribe", response_class=HTMLResponse)
def unsubscribe_email_reminders(
    token: str = Query(..., min_length=5),
    db: Session = Depends(get_db),
) -> HTMLResponse:
    try:
        unsubscribe_with_token(db, token)
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    return HTMLResponse(
        content=(
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<title>Unsubscribed</title></head>"
            "<body style='font-family:sans-serif;max-width:480px;margin:48px auto;padding:0 16px;'>"
            "<h1>Email reminders turned off</h1>"
            "<p>You have been unsubscribed from wellness app email reminders.</p>"
            "</body></html>"
        ),
        status_code=200,
    )
