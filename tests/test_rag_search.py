"""Guideline search by words and by meaning, without Gemini."""

import json

import numpy as np
import pytest

from core.config import BASE_DIR
from services import embeddings, rag_advisor
from services.embeddings import GuidelineVectors, load_vectors, save_vectors
from services.rag_advisor import RagAdvisorService


@pytest.fixture()
def service():
    svc = RagAdvisorService()
    svc.guideline_vectors = None
    return svc


def _vectors(svc, target, mode="embedding", limit=0.5):
    """Every guideline gets its own direction. The question will point at `target`."""
    ids = [str(d["id"]) for d in svc.guidelines]
    matrix = np.eye(len(ids), dtype=np.float32)
    return GuidelineVectors(ids=ids, matrix=matrix, min_similarity=limit, mode=mode), matrix[ids.index(target)]


def test_every_guideline_has_a_source_and_a_valid_id(service):
    ids = [g["id"] for g in service.guidelines]
    assert len(ids) == len(set(ids)) >= 40
    for g in service.guidelines:
        assert g["url"].startswith("https://") and g["publisher"] and g["recommendation"]
        assert g["id"].split("_")[0] in {"SLEEP", "SCREEN", "SOCIAL", "PHYS", "STRESS", "STUDY", "RESILIENCE", "SUPPORT"}


def test_hinglish_question_is_found_by_meaning(service, monkeypatch):
    assert service.search_by_query("neend nahi aati raat ko") == []
    service.guideline_vectors, question = _vectors(service, "SLEEP_06")
    monkeypatch.setattr(rag_advisor, "embed_question", lambda _q: question)
    found = service.search_by_query("neend nahi aati raat ko")
    assert [f["source_id"] for f in found] == ["SLEEP_06"]
    assert found[0]["url"].startswith("https://")


def test_nothing_is_returned_when_no_guideline_is_close(service, monkeypatch):
    service.guideline_vectors, question = _vectors(service, "SLEEP_06")
    monkeypatch.setattr(rag_advisor, "embed_question", lambda _q: question * 0.3)
    assert service.search_by_query("sleep") == []


def test_word_search_is_used_when_gemini_fails(service, monkeypatch):
    service.guideline_vectors, _ = _vectors(service, "SLEEP_06")
    monkeypatch.setattr(rag_advisor, "embed_question", lambda _q: None)
    assert "SLEEP_05" in [f["source_id"] for f in service.search_by_query("caffeine late at night")]


def test_topic_filter_also_holds_for_meaning(service, monkeypatch):
    service.guideline_vectors, question = _vectors(service, "SLEEP_06")
    monkeypatch.setattr(rag_advisor, "embed_question", lambda _q: question)
    assert service.search_by_query("lying awake", topic="activity") == []


def test_embedding_failure_returns_none_and_keeps_the_question_out_of_the_log(monkeypatch, caplog):
    monkeypatch.setattr(embeddings.llm_client, "GEMINI_API_KEY", "x" * 30)

    def fail(*_a, **_k):
        raise RuntimeError("limit reached")

    monkeypatch.setattr(embeddings, "embed_texts", fail)
    embeddings._cached_question.cache_clear()
    assert embeddings.embed_question("a very private question") is None
    assert "private" not in caplog.text


def test_changed_guideline_makes_saved_vectors_unusable(service, tmp_path):
    path = tmp_path / "v.npz"
    docs = service.guidelines
    save_vectors(docs, np.eye(len(docs), 8), 0.5, "hybrid", path)
    assert load_vectors(docs, path) is not None
    changed = [{**docs[0], "guideline_text": "Different words."}, *docs[1:]]
    assert load_vectors(changed, path) is None


def test_hybrid_rewards_shared_words_but_keeps_the_limit():
    meaning = {"A": 0.80, "B": 0.79, "C": 0.10}
    words = {"B": 0.5, "C": 0.9}
    rank = RagAdvisorService.rank_by_meaning
    assert rank(meaning, words, min_similarity=0.5, mode="embedding") == ["A", "B"]
    assert rank(meaning, words, min_similarity=0.5, mode="hybrid") == ["B", "A"]


def test_question_set_uses_real_guideline_ids(service):
    ids = {g["id"] for g in service.guidelines}
    data = json.loads((BASE_DIR / "evals" / "search_questions_hard.json").read_text(encoding="utf-8"))
    for q in data["questions"] + data["new_topics"]:
        assert set(q["accepted_ids"]) <= ids


def test_gemini_client_has_a_time_limit():
    from services.llm_client import REQUEST_TIMEOUT_MS, GeminiLLMClient

    client = GeminiLLMClient(api_key="x" * 30)._get_client()
    assert client._api_client._http_options.timeout == REQUEST_TIMEOUT_MS <= 20_000
