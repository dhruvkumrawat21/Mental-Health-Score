"""
Gemini embeddings for the guideline search.

The guideline vectors are made once (`python -m evals.rag_compare`) and kept in data/guideline_embeddings.npz.
At run time only the question is embedded. If anything fails, the caller falls back to the TF-IDF search.
"""

import hashlib
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from core.config import BASE_DIR
from services import llm_client

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "gemini-embedding-2"
EMBEDDING_DIMENSIONS = 768
EMBEDDINGS_PATH = BASE_DIR / "data" / "guideline_embeddings.npz"
QUERY_TIMEOUT_MS = 6000


def document_text(doc: Dict[str, Any]) -> str:
    return f"title: {doc['title']} | text: {doc['guideline_text']} {doc['recommendation']}"


def query_text(question: str) -> str:
    return f"task: search result | query: {question}"


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def embed_texts(texts: Sequence[str], *, timeout_ms: int = QUERY_TIMEOUT_MS) -> np.ndarray:
    """One unit-length row per text. Raises when Gemini does not answer."""
    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=llm_client.GEMINI_API_KEY, http_options=types.HttpOptions(timeout=timeout_ms)
    )
    # Each text needs its own Content. Plain strings in one list would be merged into a single vector.
    contents: List[Any] = [types.Content(parts=[types.Part(text=t)]) for t in texts]
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=contents,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSIONS),
    )
    rows = [e.values for e in (response.embeddings or [])]
    if len(rows) != len(texts) or any(not r for r in rows):
        raise ValueError(f"Expected {len(texts)} vectors, got {len(rows)}.")
    matrix = np.asarray(rows, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


@lru_cache(maxsize=512)
def _cached_question(question: str) -> np.ndarray:
    return embed_texts([query_text(question)])[0]


def embed_question(question: str) -> Optional[np.ndarray]:
    """The question's vector, or None when Gemini is off or fails. Never logs the question."""
    if len((llm_client.GEMINI_API_KEY or "").strip()) <= 10:
        return None
    try:
        return _cached_question(question.strip()[:500])
    except Exception as exc:
        logger.warning("Question embedding failed (%s); using the word search.", type(exc).__name__)
        return None


@dataclass(frozen=True)
class GuidelineVectors:
    ids: List[str]
    matrix: np.ndarray
    min_similarity: float
    mode: str  # "hybrid" or "embedding"


def save_vectors(
    docs: Sequence[Dict[str, Any]], matrix: np.ndarray, min_similarity: float, mode: str, path: Path = EMBEDDINGS_PATH
) -> None:
    np.savez_compressed(
        path,
        ids=np.array([str(d["id"]) for d in docs]),
        hashes=np.array([text_hash(document_text(d)) for d in docs]),
        matrix=matrix.astype(np.float32),
        min_similarity=np.array(min_similarity),
        mode=np.array(mode),
        model=np.array(EMBEDDING_MODEL),
    )


def load_vectors(docs: Sequence[Dict[str, Any]], path: Path = EMBEDDINGS_PATH) -> Optional[GuidelineVectors]:
    """None when the file is missing, or when a guideline changed after the vectors were made."""
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            saved = dict(zip(data["ids"].tolist(), data["hashes"].tolist(), strict=True))
            current = {str(d["id"]): text_hash(document_text(d)) for d in docs}
            if saved != current or str(data["model"]) != EMBEDDING_MODEL:
                logger.warning("Guideline vectors are out of date. Run: python -m evals.rag_compare")
                return None
            return GuidelineVectors(
                ids=data["ids"].tolist(),
                matrix=data["matrix"],
                min_similarity=float(data["min_similarity"]),
                mode=str(data["mode"]),
            )
    except Exception as exc:
        logger.warning("Guideline vectors could not be read (%s).", type(exc).__name__)
        return None
