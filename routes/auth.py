from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session

from core.config import APP_ENV, DEMO_MODE, SESSION_COOKIE_NAME, SESSION_TTL_DAYS
from core.database import get_db
from core.security import get_current_user, limiter, verify_same_origin
from models.db_models import User
from models.schemas import (
    ConsentResponse,
    ConsentUpdateRequest,
    DeleteAccountRequest,
    LoginRequest,
    RegisterRequest,
    UserResponse,
)
from services.account_service import (
    delete_user_account,
    export_user_data,
    get_user_consents,
    update_user_consent,
)
from services.auth_service import (
    authenticate_user,
    create_user_session,
    register_user,
    revoke_session_token,
)

router = APIRouter(tags=["Accounts & Privacy"])


def _set_session_cookie(response: Response, raw_token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=(APP_ENV == "production"),
        max_age=SESSION_TTL_DAYS * 24 * 60 * 60,
        path="/",
    )


def _user_to_response(user: User) -> UserResponse:
    return UserResponse(
        id=int(user.id),  # type: ignore[arg-type]
        email=str(user.email),
        timezone=str(user.timezone),
        is_18_plus=bool(user.is_18_plus),
        is_demo=bool(user.is_demo),
        created_at=user.created_at,  # type: ignore[arg-type]
    )


@router.post("/api/auth/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
@limiter.limit("5/minute")
def register(
    request: Request,
    response: Response,
    payload: RegisterRequest,
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    try:
        user = register_user(
            db,
            email=payload.email,
            password=payload.password,
            timezone_str=payload.timezone,
            is_18_plus=payload.is_18_plus,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    _session, raw_token = create_user_session(db, int(user.id))  # type: ignore[arg-type]
    _set_session_cookie(response, raw_token)
    try:
        from services.job_service import run_due_jobs

        run_due_jobs(db, user_id=int(user.id), allow_emails=False, use_gemini_wording=False)  # type: ignore[arg-type]
    except Exception:
        pass
    return _user_to_response(user)


@router.post("/api/auth/login", response_model=UserResponse)
@limiter.limit("5/minute")
def login(
    request: Request,
    response: Response,
    payload: LoginRequest,
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    user = authenticate_user(db, payload.email, payload.password)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    _session, raw_token = create_user_session(db, int(user.id))  # type: ignore[arg-type]
    _set_session_cookie(response, raw_token)
    try:
        from services.job_service import run_due_jobs

        run_due_jobs(db, user_id=int(user.id), allow_emails=False, use_gemini_wording=False)  # type: ignore[arg-type]
    except Exception:
        pass
    return _user_to_response(user)


@router.post("/api/auth/logout")
def logout(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    revoke_session_token(db, raw_token)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"status": "logged_out"}


@router.get("/api/me")
def get_me(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    consents = get_user_consents(db, int(user.id))  # type: ignore[arg-type]
    return {
        "user": _user_to_response(user),
        "consents": [
            ConsentResponse(
                type=str(c.type),
                version=str(c.version),
                active=(c.granted_at is not None and c.withdrawn_at is None),
                granted_at=c.granted_at,  # type: ignore[arg-type]
                withdrawn_at=c.withdrawn_at,  # type: ignore[arg-type]
            )
            for c in consents
        ],
        "demo_mode": DEMO_MODE,
    }


@router.put("/api/me/consents", response_model=ConsentResponse)
def update_consents(
    request: Request,
    payload: ConsentUpdateRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    consent = update_user_consent(
        db,
        user_id=int(user.id),  # type: ignore[arg-type]
        consent_type=payload.type,
        granted=payload.granted,
        version=payload.version,
    )
    if payload.type == "email_reminders" and not payload.granted:
        from services.email_service import cancel_pending_email_jobs, get_or_create_preferences

        pref = get_or_create_preferences(db, int(user.id))  # type: ignore[arg-type]
        pref.enabled = False  # type: ignore[assignment]
        db.commit()
        cancel_pending_email_jobs(db, int(user.id))  # type: ignore[arg-type]
    return ConsentResponse(
        type=str(consent.type),
        version=str(consent.version),
        active=(consent.granted_at is not None and consent.withdrawn_at is None),
        granted_at=consent.granted_at,  # type: ignore[arg-type]
        withdrawn_at=consent.withdrawn_at,  # type: ignore[arg-type]
    )


@router.get("/api/me/export")
def export_my_data(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return export_user_data(db, user)


@router.delete("/api/me")
def delete_my_account(
    request: Request,
    response: Response,
    payload: DeleteAccountRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(verify_same_origin),
):
    try:
        delete_user_account(db, user, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc))

    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"status": "deleted"}
