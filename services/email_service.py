"""Private-by-design email reminders with signed unsubscribe tokens and Resend HTTPS support."""

import base64
import hashlib
import hmac
import json
import logging
import re
from datetime import date, time, timedelta
from typing import Any, Dict, Optional, Protocol, Tuple
from uuid import uuid4

import httpx
from sqlalchemy import and_, or_
from sqlalchemy.orm import Session

from core.clock import local_dt_to_utc, student_now, student_timezone_for_user, student_today_for_user, utc_now
from core.config import (
    API_KEY,
    APP_BASE_URL,
    EMAIL_FROM,
    EMAIL_PROVIDER,
    GMAIL_SCRIPT_SECRET,
    GMAIL_SCRIPT_URL,
    RESEND_API_KEY,
    UNSUBSCRIBE_SECRET,
)
from models.db_models import EmailLog, EmailPreference, ScheduledJob, User
from services.account_service import has_active_consent, update_user_consent

logger = logging.getLogger(__name__)

VALID_EMAIL_KINDS = ("missed_days", "weekly_review", "well_done")
PRIVATE_EMAIL_SUBJECT = "You have an update in your wellness app"
RESEND_EMAILS_URL = "https://api.resend.com/emails"
_TIME_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class EmailTimeoutError(Exception):
    """Raised when the email provider request times out (unknown delivery outcome)."""


class EmailDeliveryError(Exception):
    """Raised when the email provider rejects or fails to confirm delivery."""


class EmailSender(Protocol):
    provider_name: str

    def send(self, *, recipient: str, subject: str, text: str, unsubscribe_url: str) -> str:
        """Sends an email and returns the provider's confirmed message ID."""
        ...


def mask_email(email: str) -> str:
    """Masks an email address before writing any log line."""
    if "@" not in email:
        return "***"
    local, domain = email.split("@", 1)
    prefix = local[0] if local else "*"
    return f"{prefix}***@{domain}"


class LocalLogEmailSender:
    """Default local sender that logs a redacted notice without sending any external email."""

    provider_name = "local"

    def send(self, *, recipient: str, subject: str, text: str, unsubscribe_url: str) -> str:
        msg_id = f"local-{uuid4().hex[:12]}"
        logger.info(
            "Local email reminder logged to=%s subject=%r id=%s",
            mask_email(recipient),
            subject,
            msg_id,
        )
        return msg_id


class ResendEmailSender:
    """HTTPS-only sender using Resend's POST /emails REST API (no SMTP)."""

    provider_name = "resend"

    def __init__(
        self,
        api_key: str = RESEND_API_KEY,
        from_address: str = EMAIL_FROM,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.api_key = api_key
        self.from_address = from_address
        self.timeout_seconds = timeout_seconds

    def send(self, *, recipient: str, subject: str, text: str, unsubscribe_url: str) -> str:
        if not self.api_key:
            raise EmailDeliveryError("RESEND_API_KEY is not configured.")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "student-wellness-agent/1.0",
        }
        payload = {
            "from": self.from_address,
            "to": [recipient],
            "subject": subject,
            "text": text,
            "headers": {"List-Unsubscribe": f"<{unsubscribe_url}>"},
        }
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(RESEND_EMAILS_URL, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise EmailTimeoutError("Email provider timed out.") from exc
        except httpx.HTTPError as exc:
            raise EmailDeliveryError(f"Email HTTP error: {type(exc).__name__}") from exc

        if resp.status_code not in (200, 201):
            raise EmailDeliveryError(f"Email provider returned HTTP {resp.status_code}.")

        try:
            data = resp.json()
        except ValueError as exc:
            raise EmailDeliveryError("Email provider returned invalid JSON.") from exc

        msg_id = data.get("id")
        if not msg_id:
            raise EmailDeliveryError("Email provider did not return a message id.")
        return str(msg_id)


class GmailScriptSender:
    """Sends from the owner's Gmail through a Google Apps Script web app. HTTPS only, no domain needed."""

    provider_name = "gmail"

    def __init__(
        self, url: str = GMAIL_SCRIPT_URL, secret: str = GMAIL_SCRIPT_SECRET, timeout_seconds: float = 25.0
    ) -> None:
        self.url = url
        self.secret = secret
        self.timeout_seconds = timeout_seconds

    def send(self, *, recipient: str, subject: str, text: str, unsubscribe_url: str) -> str:
        if not self.url.startswith("https://script.google.com/") or not self.secret:
            raise EmailDeliveryError("GMAIL_SCRIPT_URL or GMAIL_SCRIPT_SECRET is not configured.")
        payload = {"secret": self.secret, "to": recipient, "subject": subject, "text": text}
        try:
            # Apps Script answers with a redirect to the result
            with httpx.Client(timeout=self.timeout_seconds, follow_redirects=True) as client:
                resp = client.post(self.url, json=payload)
        except httpx.TimeoutException as exc:
            raise EmailTimeoutError("Email provider timed out.") from exc
        except httpx.HTTPError as exc:
            raise EmailDeliveryError(f"Email HTTP error: {type(exc).__name__}") from exc
        try:
            data = resp.json()
        except ValueError as exc:
            raise EmailDeliveryError(f"Email provider returned HTTP {resp.status_code} without JSON.") from exc
        if resp.status_code != 200 or not data.get("ok") or not data.get("id"):
            raise EmailDeliveryError(f"Gmail script did not send: {str(data.get('error', 'unknown'))[:60]}")
        return str(data["id"])


def send_test_email(user_id: int, recipient: str, sender: Optional[EmailSender] = None) -> None:
    """One email to the student's own login address, only when they press the button."""
    subject, _, unsubscribe_url = build_private_email_content(user_id)
    active = sender or get_default_email_sender()
    if active.provider_name == "local":
        raise EmailDeliveryError("Email is not set up.")
    active.send(
        recipient=recipient,
        subject=subject,
        text=(
            "This is the test email you asked for. Reminders from your wellness app will look like this, "
            f"and never show your score or habits.\n\nTurn off emails: {unsubscribe_url}"
        ),
        unsubscribe_url=unsubscribe_url,
    )


def get_default_email_sender() -> EmailSender:
    if EMAIL_PROVIDER == "gmail":
        return GmailScriptSender()
    if EMAIL_PROVIDER == "resend":
        return ResendEmailSender()
    return LocalLogEmailSender()


def _unsubscribe_key() -> bytes:
    secret = UNSUBSCRIBE_SECRET or API_KEY or "dev-unsubscribe-secret-change-in-prod"
    return secret.encode("utf-8")


def create_unsubscribe_token(user_id: int) -> str:
    payload = base64.urlsafe_b64encode(json.dumps({"uid": int(user_id)}).encode("utf-8")).decode("ascii")
    sig = hmac.new(_unsubscribe_key(), payload.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def verify_unsubscribe_token(token: str) -> int:
    if not token or "." not in token:
        raise ValueError("Invalid unsubscribe token.")
    payload, sig = token.split(".", 1)
    expected_sig = hmac.new(_unsubscribe_key(), payload.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        raise ValueError("Invalid unsubscribe token signature.")
    try:
        data = json.loads(base64.urlsafe_b64decode(payload.encode("ascii")).decode("utf-8"))
        return int(data["uid"])
    except Exception as exc:
        raise ValueError("Malformed unsubscribe token.") from exc


def _parse_hhmm(value: str) -> time:
    if not _TIME_RE.fullmatch(value):
        raise ValueError(f"Invalid time '{value}'. Use HH:MM (00:00 to 23:59).")
    hh, mm = value.split(":")
    return time(int(hh), int(mm))


def is_quiet_hours(now_local: time, quiet_start: str, quiet_end: str) -> bool:
    start = _parse_hhmm(quiet_start)
    end = _parse_hhmm(quiet_end)
    if start == end:
        return False
    if start < end:
        return start <= now_local < end
    # Overnight window such as 22:00 to 08:00
    return now_local >= start or now_local < end


def get_or_create_preferences(db: Session, user_id: int) -> EmailPreference:
    pref = db.query(EmailPreference).filter(EmailPreference.user_id == user_id).first()
    if pref is None:
        pref = EmailPreference(
            user_id=user_id,
            enabled=False,
            preferred_time="09:00",
            quiet_start="22:00",
            quiet_end="08:00",
            paused_until=None,
            updated_at=utc_now(),
        )
        db.add(pref)
        db.commit()
        db.refresh(pref)
    return pref


def cancel_pending_email_jobs(db: Session, user_id: int) -> int:
    updated = (
        db.query(ScheduledJob)
        .filter(
            ScheduledJob.user_id == user_id,
            ScheduledJob.type.like("email_%"),
            ScheduledJob.status == "pending",
        )
        .update({ScheduledJob.status: "cancelled"}, synchronize_session=False)
    )
    db.commit()
    return int(updated)


def update_email_preferences(
    db: Session,
    *,
    user_id: int,
    enabled: Optional[bool] = None,
    preferred_time: Optional[str] = None,
    quiet_start: Optional[str] = None,
    quiet_end: Optional[str] = None,
    paused_until: Optional[date] = None,
    clear_pause: bool = False,
) -> EmailPreference:
    pref = get_or_create_preferences(db, user_id)
    if preferred_time is not None:
        _parse_hhmm(preferred_time)
        pref.preferred_time = preferred_time  # type: ignore[assignment]
    if quiet_start is not None:
        _parse_hhmm(quiet_start)
        pref.quiet_start = quiet_start  # type: ignore[assignment]
    if quiet_end is not None:
        _parse_hhmm(quiet_end)
        pref.quiet_end = quiet_end  # type: ignore[assignment]
    if clear_pause:
        pref.paused_until = None  # type: ignore[assignment]
    elif paused_until is not None:
        pref.paused_until = paused_until  # type: ignore[assignment]
    if enabled is not None:
        if enabled and not has_active_consent(db, user_id, "email_reminders"):
            raise ValueError("Allow email_reminders consent first before enabling email reminders.")
        pref.enabled = bool(enabled)  # type: ignore[assignment]
        if not enabled:
            cancel_pending_email_jobs(db, user_id)

    pref.updated_at = utc_now()  # type: ignore[assignment]
    db.commit()
    db.refresh(pref)
    return pref


def preferences_to_dict(pref: EmailPreference) -> Dict[str, Any]:
    return {
        "enabled": bool(pref.enabled),
        "preferred_time": str(pref.preferred_time),
        "quiet_start": str(pref.quiet_start),
        "quiet_end": str(pref.quiet_end),
        "paused_until": pref.paused_until.isoformat() if pref.paused_until else None,
        "updated_at": pref.updated_at.isoformat() if pref.updated_at else None,
    }


def build_private_email_content(user_id: int) -> Tuple[str, str, str]:
    token = create_unsubscribe_token(user_id)
    unsubscribe_url = f"{APP_BASE_URL}/api/reminders/unsubscribe?token={token}"
    body = (
        f"You have an update in your wellness app.\n"
        f"Open the app to see it: {APP_BASE_URL}\n\n"
        f"To unsubscribe: {unsubscribe_url}"
    )
    return PRIVATE_EMAIL_SUBJECT, body, unsubscribe_url


def can_send_email_now(db: Session, user_id: int) -> Tuple[bool, Optional[str]]:
    if not has_active_consent(db, user_id, "email_reminders"):
        return False, "no_consent"

    pref = get_or_create_preferences(db, user_id)
    if not pref.enabled:
        return False, "disabled"

    tz_str = student_timezone_for_user(db, user_id)
    now_local = student_now(tz_str)
    today_local = now_local.date()

    if pref.paused_until is not None and today_local <= pref.paused_until:
        return False, "paused"

    if is_quiet_hours(now_local.time(), str(pref.quiet_start), str(pref.quiet_end)):
        return False, "quiet_hours"

    already_sent_today = (
        db.query(EmailLog)
        .filter(
            EmailLog.user_id == user_id,
            EmailLog.sent_date == today_local,
            or_(
                EmailLog.status == "sent",
                and_(EmailLog.status == "failed", EmailLog.error_code == "timeout_no_retry"),
            ),
        )
        .first()
    )
    if already_sent_today is not None:
        return False, "daily_limit"

    return True, None


def next_allowed_email_utc(db: Session, user_id: int) -> Optional[Any]:
    """Computes the next allowed send timestamp in UTC based on preferred_time, quiet hours, pause, and daily limit."""
    if not has_active_consent(db, user_id, "email_reminders"):
        return None
    pref = get_or_create_preferences(db, user_id)
    if not pref.enabled:
        return None

    tz_str = student_timezone_for_user(db, user_id)
    now_local = student_now(tz_str)
    today_local = now_local.date()

    pref_t = _parse_hhmm(str(pref.preferred_time))
    target_date = today_local
    if now_local.time() >= pref_t:
        target_date = today_local + timedelta(days=1)

    if pref.paused_until is not None and target_date <= pref.paused_until:
        paused_end: date = pref.paused_until  # type: ignore[assignment]
        target_date = paused_end + timedelta(days=1)

    already_today = (
        db.query(EmailLog)
        .filter(
            EmailLog.user_id == user_id,
            EmailLog.sent_date == target_date,
            or_(
                EmailLog.status == "sent",
                and_(EmailLog.status == "failed", EmailLog.error_code == "timeout_no_retry"),
            ),
        )
        .first()
    )
    if already_today is not None:
        target_date = target_date + timedelta(days=1)

    target_time = pref_t
    if is_quiet_hours(target_time, str(pref.quiet_start), str(pref.quiet_end)):
        q_end = _parse_hhmm(str(pref.quiet_end))
        if target_time >= _parse_hhmm(str(pref.quiet_start)) and q_end < _parse_hhmm(str(pref.quiet_start)):
            target_date = target_date + timedelta(days=1)
        target_time = q_end

    return local_dt_to_utc(target_date, target_time, tz_str)


def send_reminder_email(
    db: Session,
    *,
    user_id: int,
    kind: str,
    job_id: Optional[int] = None,
    sender: Optional[EmailSender] = None,
) -> EmailLog:
    if kind not in VALID_EMAIL_KINDS:
        raise ValueError(f"Invalid email reminder kind '{kind}'.")

    active_sender = sender or get_default_email_sender()
    now = utc_now()
    log = EmailLog(
        user_id=user_id,
        job_id=job_id,
        kind=kind,
        status="pending",
        provider=active_sender.provider_name,
        created_at=now,
        updated_at=now,
    )
    db.add(log)
    db.commit()
    db.refresh(log)

    allowed, reason = can_send_email_now(db, user_id)
    if not allowed:
        log.status = "cancelled"  # type: ignore[assignment]
        log.error_code = reason  # type: ignore[assignment]
        log.updated_at = utc_now()  # type: ignore[assignment]
        db.commit()
        db.refresh(log)
        return log

    user = db.get(User, user_id)
    if user is None:
        log.status = "cancelled"  # type: ignore[assignment]
        log.error_code = "user_not_found"  # type: ignore[assignment]
        log.updated_at = utc_now()  # type: ignore[assignment]
        db.commit()
        db.refresh(log)
        return log

    subject, body, unsubscribe_url = build_private_email_content(user_id)
    try:
        provider_id = active_sender.send(
            recipient=str(user.email),
            subject=subject,
            text=body,
            unsubscribe_url=unsubscribe_url,
        )
    except EmailTimeoutError:
        # Unknown delivery outcome: mark failed, count towards daily limit, and never retry.
        log.status = "failed"  # type: ignore[assignment]
        log.error_code = "timeout_no_retry"  # type: ignore[assignment]
        log.sent_date = student_today_for_user(db, user_id)  # type: ignore[assignment]
        log.updated_at = utc_now()  # type: ignore[assignment]
        db.commit()
        db.refresh(log)
        return log
    except Exception as exc:
        log.status = "failed"  # type: ignore[assignment]
        log.error_code = type(exc).__name__[:100]  # type: ignore[assignment]
        log.updated_at = utc_now()  # type: ignore[assignment]
        db.commit()
        db.refresh(log)
        return log

    log.status = "sent"  # type: ignore[assignment]
    log.provider_message_id = provider_id[:150]  # type: ignore[assignment]
    log.sent_date = student_today_for_user(db, user_id)  # type: ignore[assignment]
    log.updated_at = utc_now()  # type: ignore[assignment]
    db.commit()
    db.refresh(log)
    return log


def unsubscribe_with_token(db: Session, token: str) -> int:
    user_id = verify_unsubscribe_token(token)
    user = db.get(User, user_id)
    if user is None:
        raise ValueError("User not found.")
    update_user_consent(db, user_id=user_id, consent_type="email_reminders", granted=False)
    pref = get_or_create_preferences(db, user_id)
    pref.enabled = False  # type: ignore[assignment]
    pref.updated_at = utc_now()  # type: ignore[assignment]
    db.commit()
    cancel_pending_email_jobs(db, user_id)
    return user_id
