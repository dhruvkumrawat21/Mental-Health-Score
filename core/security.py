import secrets
from fastapi import Security, HTTPException, status
from fastapi.security import APIKeyHeader
from slowapi import Limiter
from slowapi.util import get_remote_address
from core.config import API_KEY, RATE_LIMIT_STRING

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
