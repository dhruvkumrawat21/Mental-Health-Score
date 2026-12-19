import secrets
from urllib.parse import urlparse

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.orm import Session

from core.config import ALLOWED_ORIGINS, API_KEY, APP_ENV, RATE_LIMIT_STRING, SESSION_COOKIE_NAME
from core.database import get_db
from models.db_models import User
from services.auth_service import get_user_by_session_token

# Rate limiter setup
limiter = Limiter(key_func=get_remote_address, default_limits=[RATE_LIMIT_STRING])

api_key_header = APIKeyHeader(name="X-API-KEY", auto_error=False)


def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    """
    Validates API key for protected administration or benchmark routes.
    Implements token authentication without leaking the expected key in errors.
    """
    if not API_KEY or not api_key or not secrets.compare_digest(api_key, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API Key.",
        )
    return api_key


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    """Resolves the logged-in student from the httpOnly session cookie."""
    raw_token = request.cookies.get(SESSION_COOKIE_NAME)
    user = get_user_by_session_token(db, raw_token)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    return user


def verify_same_origin(request: Request) -> None:
    """Checks Origin (or Referer) on state-changing requests to prevent CSRF."""
    host = request.headers.get("host", "")
    self_origins = {f"http://{host}", f"https://{host}"} if host else set()
    allowed = set(ALLOWED_ORIGINS) | self_origins

    origin = request.headers.get("origin")
    if origin:
        if origin.rstrip("/") not in {o.rstrip("/") for o in allowed}:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cross-origin request blocked.",
            )
        return

    referer = request.headers.get("referer")
    if referer:
        parsed = urlparse(referer)
        ref_origin = f"{parsed.scheme}://{parsed.netloc}"
        if ref_origin.rstrip("/") not in {o.rstrip("/") for o in allowed}:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cross-origin request blocked.",
            )
        return

    if APP_ENV == "production":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Origin header required.",
        )
