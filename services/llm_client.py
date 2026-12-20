from typing import Any, Callable, List, Optional, Protocol

from core.config import GEMINI_API_KEY, GEMINI_MODEL


# Without a limit one stuck request can keep a student waiting for ten minutes
REQUEST_TIMEOUT_MS = 15_000


class LLMClient(Protocol):
    """Minimal interface for text/JSON generation so tests can swap in a fake client."""

    def generate_text(
        self,
        prompt: str,
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 450,
        response_mime_type: Optional[str] = None,
    ) -> Optional[str]: ...


class GeminiLLMClient:
    """Wrapper around the google-genai SDK."""

    def __init__(self, api_key: str = GEMINI_API_KEY, model_name: str = GEMINI_MODEL):
        self.api_key = api_key
        self.model_name = model_name
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self.api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS)
            )
        return self._client

    def generate_text(
        self,
        prompt: str,
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 450,
        response_mime_type: Optional[str] = None,
    ) -> Optional[str]:
        if not self.api_key or len(self.api_key.strip()) <= 10:
            return None

        from google.genai import types

        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
        }
        if response_mime_type:
            config_kwargs["response_mime_type"] = response_mime_type

        client = self._get_client()
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return getattr(response, "text", None)


class FakeLLMClient:
    """Scripted LLM client for deterministic offline tests."""

    def __init__(
        self,
        responses: Optional[List[str]] = None,
        responder: Optional[Callable[[str], Optional[str]]] = None,
    ):
        self._responses = list(responses or [])
        self._responder = responder
        self.calls: List[dict[str, Any]] = []

    def generate_text(
        self,
        prompt: str,
        *,
        temperature: float = 0.2,
        max_output_tokens: int = 450,
        response_mime_type: Optional[str] = None,
    ) -> Optional[str]:
        self.calls.append(
            {
                "prompt": prompt,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
                "response_mime_type": response_mime_type,
            }
        )
        if self._responder is not None:
            return self._responder(prompt)
        if self._responses:
            return self._responses.pop(0)
        return None


def get_default_llm_client() -> Optional[GeminiLLMClient]:
    """Returns a configured GeminiLLMClient when an API key is present."""
    if GEMINI_API_KEY and len(GEMINI_API_KEY.strip()) > 10:
        return GeminiLLMClient(api_key=GEMINI_API_KEY, model_name=GEMINI_MODEL)
    return None
