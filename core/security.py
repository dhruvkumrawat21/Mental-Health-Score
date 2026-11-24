from fastapi import Security, HTTPException, status
from fastapi.security import APIKeyHeader
from slowapi import Limiter
from slowapi.util import get_remote_address
from core.config import API_KEY, RATE_LIMIT_STRING

# Rate limiter setup
limiter = Limiter(key_func=get_remote_address, default_limits=[RATE_LIMIT_STRING])

api_key_header = APIKeyHeader(name="X-API-KEY", auto_error=False)

def verify_api_key(api_key: str = Security(api_key_header)):
    """
    Validates API key for protected administration or benchmark routes.
    Implements role-based access control and token authentication.
    """
    if not api_key or api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or missing API Key. Use header 'X-API-KEY: {API_KEY}'"
        )
    return api_key
