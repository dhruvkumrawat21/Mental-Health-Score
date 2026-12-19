"""One-off smoke check for Gemini connectivity via services/llm_client.py."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config import GEMINI_MODEL  # noqa: E402
from services.llm_client import GeminiLLMClient, get_default_llm_client  # noqa: E402


def main() -> int:
    client = get_default_llm_client()
    if client is None:
        print("ERROR: GEMINI_API_KEY is not configured.")
        return 1

    try:
        reply = client.generate_text(
            "Reply with the single word OK.",
            temperature=0.0,
            max_output_tokens=16,
        )
        print(f"SUCCESS ({GEMINI_MODEL}): {(reply or '').strip()}")
        return 0
    except Exception as exc:
        print(f"ERROR ({GEMINI_MODEL}): {exc}")
        _list_available_models(client)
        return 1


def _list_available_models(client: GeminiLLMClient) -> None:
    try:
        sdk_client = client._get_client()
        models = [getattr(m, "name", str(m)) for m in sdk_client.models.list()]
        print("Available models for this key:")
        for name in models[:30]:
            print(f" - {name}")
    except Exception as list_exc:
        print(f"Could not list models: {list_exc}")


if __name__ == "__main__":
    raise SystemExit(main())
