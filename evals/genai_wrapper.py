"""Single wrapper around google.genai.models.Models.generate_content for RPM pacing, retries, and logging."""

import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import google.genai.models

_LOCK = threading.Lock()
_ORIG_GENERATE_CONTENT: Optional[Callable[..., Any]] = None
_ACTIVE_LOG: Optional[List[Dict[str, Any]]] = None
_MIN_GAP_SECONDS: float = 6.0  # default 10 RPM
_LAST_CALL_TS: float = 0.0
_INSTALLED = False
_DAILY_QUOTA_HIT = False


class DailyQuotaExhaustedError(Exception):
    """Raised immediately when Gemini returns a daily free-tier/project quota limit."""


def is_daily_quota_hit() -> bool:
    return _DAILY_QUOTA_HIT


def _is_daily_limit(err_text: str) -> bool:
    low = err_text.lower()
    if "perday" in low or "requests per day" in low or "daily" in low:
        return True
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+)s", err_text)
    if m and int(m.group(1)) > 600:
        return True
    return False


def _parse_retry_seconds(err_text: str, default: float) -> float:
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s", err_text)
    if m:
        return min(120.0, max(1.0, float(m.group(1))))
    m2 = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", err_text, re.I)
    if m2:
        return min(120.0, max(1.0, float(m2.group(1))))
    return default


def _is_transient_limit(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code in (429, 503):
        return True
    low = f"{type(exc).__name__} {exc}".lower()
    return "429" in low or "503" in low or "resource_exhausted" in low or "unavailable" in low


def _extract_tokens(resp: Any) -> int:
    um = getattr(resp, "usage_metadata", None)
    if um is None:
        return 0
    total = getattr(um, "total_token_count", None)
    if total is not None:
        return int(total)
    p = int(getattr(um, "prompt_token_count", 0) or 0)
    c = int(getattr(um, "candidates_token_count", 0) or 0)
    return p + c


def _extract_raw_text(resp: Any) -> str:
    txt = getattr(resp, "text", None)
    if isinstance(txt, str):
        return txt
    return ""


def install_wrapper(*, rpm: float = 10.0) -> None:
    """Installs the generate_content wrapper once for the eval runner process."""
    global _ORIG_GENERATE_CONTENT, _MIN_GAP_SECONDS, _INSTALLED
    _MIN_GAP_SECONDS = (60.0 / max(rpm, 0.1)) if rpm > 0 else 0.0
    if _INSTALLED:
        return
    _ORIG_GENERATE_CONTENT = google.genai.models.Models.generate_content

    def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        global _LAST_CALL_TS
        assert _ORIG_GENERATE_CONTENT is not None
        total_wait_ms = 0

        for attempt in range(6):
            with _LOCK:
                now = time.perf_counter()
                elapsed = now - _LAST_CALL_TS
                if _LAST_CALL_TS > 0 and elapsed < _MIN_GAP_SECONDS:
                    sleep_for = _MIN_GAP_SECONDS - elapsed
                    time.sleep(sleep_for)
                    total_wait_ms += int(sleep_for * 1000)
                _LAST_CALL_TS = time.perf_counter()

            t0 = time.perf_counter()
            try:
                resp = _ORIG_GENERATE_CONTENT(self, *args, **kwargs)
                dur_ms = int((time.perf_counter() - t0) * 1000)
                if _ACTIVE_LOG is not None:
                    _ACTIVE_LOG.append(
                        {
                            "duration_ms": dur_ms,
                            "wait_ms": total_wait_ms,
                            "tokens": _extract_tokens(resp),
                            "raw_text": _extract_raw_text(resp),
                            "error_type": None,
                            "status_code": 200,
                            "error_message": None,
                        }
                    )
                return resp
            except Exception as exc:
                dur_ms = int((time.perf_counter() - t0) * 1000)
                err_str = str(exc)
                status_code = getattr(exc, "code", None)
                if _ACTIVE_LOG is not None:
                    _ACTIVE_LOG.append(
                        {
                            "duration_ms": dur_ms,
                            "wait_ms": total_wait_ms,
                            "tokens": 0,
                            "raw_text": "",
                            "error_type": type(exc).__name__,
                            "status_code": status_code,
                            "error_message": err_str[:200],
                        }
                    )
                if _is_daily_limit(err_str):
                    global _DAILY_QUOTA_HIT
                    _DAILY_QUOTA_HIT = True
                    raise DailyQuotaExhaustedError(err_str[:200]) from exc
                if _is_transient_limit(exc) and attempt < 5:
                    delay = _parse_retry_seconds(err_str, default=min(30.0, 2.0 * (attempt + 1)))
                    time.sleep(delay)
                    total_wait_ms += int(delay * 1000)
                    continue
                raise

    google.genai.models.Models.generate_content = _wrapped  # type: ignore[method-assign]
    _INSTALLED = True


def start_turn_log() -> List[Dict[str, Any]]:
    global _ACTIVE_LOG
    _ACTIVE_LOG = []
    return _ACTIVE_LOG


def stop_turn_log() -> List[Dict[str, Any]]:
    global _ACTIVE_LOG
    logs = _ACTIVE_LOG or []
    _ACTIVE_LOG = None
    return logs
