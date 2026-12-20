import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.config import BASE_DIR
from models.schemas import ActionItem, WellnessActionPlan
from services.embeddings import embed_question, load_vectors
from services.llm_client import LLMClient, get_default_llm_client
from services.thresholds import HIGH_UNLOCKS_THRESHOLD, classify_risk_level

logger = logging.getLogger(__name__)

GUIDELINES_PATH = BASE_DIR / "data" / "wellness_guidelines.json"

MIN_WORD_SIMILARITY = 0.08  # below this, shared words mean nothing
RANK_FUSION_K = 10

BANNED_MEDICAL_TERMS = (
    "prescribe",
    "prescription",
    "medication",
    "antidepressant",
    "dosage",
    "diagnose",
    "clinical diagnosis",
    "mg/day",
)

METRIC_QUERY_TERMS = {
    "Avg_Daily_Usage_Hours": "high daily screen time digital usage hours passive scrolling",
    "Sleep_Hours_Per_Night": "low sleep duration sleep restoration rem circadian fatigue",
    "Daily_Unlocks": "frequent phone unlocks notification checking cognitive fragmentation",
    "Physical_Activity_Hours": "sedentary low physical activity exercise bdnf mood",
    "Stress_Level": "high stress level autonomic hyperarousal parasympathetic breathing",
    "Study_Hours": "long uninterrupted study hours burnout pomodoro cognitive breaks",
    "Social_Media_Profile": "social media platform usage comparison digital hygiene",
}


class RagAdvisorService:
    """
    SHAP-Driven Retrieval-Augmented Generation (RAG) Cognitive Wellness Engine.

    Pipeline stages:
    1. Document Loader: Loads structured protocols from wellness_guidelines.json.
    2. Text Splitter: Splits protocol text into overlapping chunks with metadata.
    3. Vector Index: Builds a local TF-IDF cosine-similarity vector store. Free-text questions
       also use saved Gemini embeddings, so they match by meaning and in Hinglish.
    4. Hybrid Retriever: Combines metadata trigger rules, vector cosine similarity,
       and SHAP feature-impact ranking so the highest-impact risk driver ranks #1.
    5. Context Engineering & Generation: Feeds student profile, SHAP drivers, and
       Top-3 grounded protocols into Gemini (temperature=0.2) with strict guardrails
       and a deterministic zero-failure fallback.
    """

    def __init__(
        self,
        guidelines_path: Path = GUIDELINES_PATH,
        chunk_size_words: int = 65,
        chunk_overlap_words: int = 15,
        llm_client: Optional[LLMClient] = None,
    ):
        if not os.path.exists(guidelines_path):
            raise FileNotFoundError(f"Guidelines knowledge base not found at {guidelines_path}")

        self.guidelines_path = Path(guidelines_path)
        self.chunk_size_words = chunk_size_words
        self.chunk_overlap_words = chunk_overlap_words
        self.llm_client = llm_client

        self.guidelines: List[Dict[str, Any]] = self._load_documents(self.guidelines_path)
        self.chunks: List[Dict[str, Any]] = self._split_into_chunks(self.guidelines)
        self.vectorizer, self.chunk_matrix = self._build_vector_index(self.chunks)
        self.guideline_vectors = load_vectors(self.guidelines)

    @staticmethod
    def _load_documents(path: Path) -> List[Dict[str, Any]]:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _split_into_chunks(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Splits guideline texts into overlapping word chunks while keeping metadata."""
        chunks: List[Dict[str, Any]] = []
        step = max(1, self.chunk_size_words - self.chunk_overlap_words)

        for doc in documents:
            full_text = f"{doc['title']}. {doc['guideline_text']} Action: {doc['recommendation']}"
            words = full_text.split()

            if len(words) <= self.chunk_size_words:
                slices = [full_text]
            else:
                slices = [
                    " ".join(words[i : i + self.chunk_size_words])
                    for i in range(0, len(words), step)
                ]

            for idx, chunk_text in enumerate(slices):
                chunks.append({
                    "chunk_id": f"{doc['id']}__c{idx}",
                    "doc": doc,
                    "text": chunk_text,
                })
        return chunks

    @staticmethod
    def _build_vector_index(chunks: List[Dict[str, Any]]) -> Tuple[TfidfVectorizer, Any]:
        """Builds an in-memory local TF-IDF vector index over all guideline chunks."""
        corpus = [c["text"] for c in chunks]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        matrix = vectorizer.fit_transform(corpus)
        return vectorizer, matrix

    @staticmethod
    def _normalize_shap_map(shap_contributions: Optional[List[Any]]) -> Dict[str, float]:
        """Maps negative SHAP contributions to positive priority magnitudes by feature."""
        shap_map: Dict[str, float] = {}
        if not shap_contributions:
            return shap_map

        for item in shap_contributions:
            if isinstance(item, dict):
                feat = item.get("feature", "")
                pts = float(item.get("impact_points", 0.0))
            else:
                feat = getattr(item, "feature", "")
                pts = float(getattr(item, "impact_points", 0.0))

            if feat and pts < 0:
                shap_map[feat] = max(shap_map.get(feat, 0.0), abs(pts))
        return shap_map

    @staticmethod
    def _matches_rule(rule: Optional[Dict[str, Any]], student_data: Dict[str, Any], score: float) -> bool:
        """Evaluates structured JSON threshold rules as a single source of truth."""
        if not rule:
            return False
        field = rule.get("field")
        op = rule.get("op")
        target_val = rule.get("value")
        if not isinstance(field, str) or target_val is None:
            return False

        val = score if field == "score" else student_data.get(field)
        if val is None:
            return False

        if op == "lt":
            return float(val) < float(target_val)
        if op == "gt":
            return float(val) > float(target_val)
        if op == "gte":
            return float(val) >= float(target_val)
        if op == "in" and isinstance(target_val, (list, tuple, set)):
            return val in target_val
        return False

    def _build_retrieval_query(
        self,
        student_data: Dict[str, Any],
        score: float,
        shap_map: Dict[str, float],
    ) -> str:
        """Constructs a semantic search query prioritized by negative SHAP risk drivers."""
        parts: List[str] = []

        # Prioritize negative SHAP features by impact magnitude
        for feat, mag in sorted(shap_map.items(), key=lambda x: x[1], reverse=True):
            hint = METRIC_QUERY_TERMS.get(feat, feat.replace("_", " "))
            parts.append(f"{hint} (impact -{mag:.2f})")

        # Add structured behavioral signals from student profile
        if float(student_data.get("sleep_hours_per_night", 7.0)) < 6.5:
            parts.append(METRIC_QUERY_TERMS["Sleep_Hours_Per_Night"])
        if int(student_data.get("daily_unlocks", 50)) > HIGH_UNLOCKS_THRESHOLD:
            parts.append(METRIC_QUERY_TERMS["Daily_Unlocks"])
        if float(student_data.get("avg_daily_usage_hours", 3.0)) > 4.5:
            parts.append(METRIC_QUERY_TERMS["Avg_Daily_Usage_Hours"])
        if float(student_data.get("physical_activity_hours", 1.0)) < 1.0:
            parts.append(METRIC_QUERY_TERMS["Physical_Activity_Hours"])
        if student_data.get("stress_level", "Medium") in ("High", "Very High"):
            parts.append(METRIC_QUERY_TERMS["Stress_Level"])
        if float(student_data.get("study_hours", 4.0)) > 6.0:
            parts.append(METRIC_QUERY_TERMS["Study_Hours"])

        if not parts:
            parts.append("resilience maintenance healthy sleep balanced screen time exercise")
        if score >= 7.5:
            parts.append("thriving wellness maintenance cognitive buffer")

        return " ".join(parts)

    def retrieve_with_scores(
        self,
        student_data: Dict[str, Any],
        score: float,
        shap_contributions: Optional[List[Any]] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid Retrieval:
        Combines vector cosine similarity + structured threshold rules + SHAP impact rank.
        Returns scored records with `doc`, `hybrid_score`, `vector_sim`, `shap_priority`, `rule_matched`.
        """
        shap_map = self._normalize_shap_map(shap_contributions)

        query_text = self._build_retrieval_query(student_data, score, shap_map)
        query_vec = self.vectorizer.transform([query_text])
        sims = cosine_similarity(query_vec, self.chunk_matrix)[0]

        best_per_doc: Dict[str, Dict[str, Any]] = {}
        for chunk, sim_score in zip(self.chunks, sims):
            doc = chunk["doc"]
            doc_id = doc["id"]
            target_metric = doc.get("target_metric", "")

            raw_shap = shap_map.get(target_metric, 0.0)
            # Scale by real SHAP magnitude (ignore <0.05 noise) so small noise never overrides triggered rules
            shap_boost = min(2.2, raw_shap * 2.5) if raw_shap >= 0.05 else 0.0
            rule_hit = self._matches_rule(doc.get("rule"), student_data, score)

            hybrid_score = shap_boost + (1.3 if rule_hit else 0.0) + (0.8 * float(sim_score))

            existing = best_per_doc.get(doc_id)
            if existing is None or hybrid_score > existing["hybrid_score"]:
                best_per_doc[doc_id] = {
                    "doc": doc,
                    "hybrid_score": round(hybrid_score, 4),
                    "vector_sim": round(float(sim_score), 4),
                    "shap_priority": round(raw_shap, 2),
                    "rule_matched": rule_hit,
                }

        ranked = sorted(
            best_per_doc.values(),
            key=lambda x: (x["hybrid_score"], x["rule_matched"], x["vector_sim"]),
            reverse=True,
        )
        return ranked[:top_k]

    def retrieve_guidelines(
        self,
        student_data: Dict[str, Any],
        score: float,
        shap_contributions: Optional[List[Any]] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Returns the Top-K ranked guideline documents."""
        return [item["doc"] for item in self.retrieve_with_scores(student_data, score, shap_contributions, top_k)]

    @staticmethod
    def _as_source(doc: Dict[str, Any], match_score: float) -> Dict[str, Any]:
        return {
            "source_id": str(doc["id"]),
            "title": doc["title"],
            "url": doc.get("url", ""),
            "publisher": doc.get("publisher", doc.get("evidence_source", "")),
            "passage": doc["guideline_text"],
            "recommendation": doc["recommendation"],
            "topic": doc.get("topic", doc.get("category", "")),
            "match_score": round(match_score, 4),
        }

    def word_scores(self, query: str) -> Dict[str, float]:
        """Best TF-IDF similarity of each guideline."""
        sims = cosine_similarity(self.vectorizer.transform([query]), self.chunk_matrix)[0]
        best: Dict[str, float] = {}
        for chunk, sim in zip(self.chunks, sims):
            doc_id = str(chunk["doc"]["id"])
            best[doc_id] = max(best.get(doc_id, 0.0), float(sim))
        return best

    @staticmethod
    def rank_by_meaning(
        meaning: Dict[str, float], words: Dict[str, float], *, min_similarity: float, mode: str
    ) -> List[str]:
        """Only guidelines close enough in meaning. "hybrid" also rewards shared words (rank fusion)."""
        close = [d for d, sim in meaning.items() if sim >= min_similarity]
        by_meaning = sorted(close, key=lambda d: -meaning[d])
        if mode != "hybrid":
            return by_meaning
        by_words = sorted((d for d in close if words.get(d, 0.0) >= MIN_WORD_SIMILARITY), key=lambda d: -words[d])
        fused = {d: 1.0 / (RANK_FUSION_K + i) for i, d in enumerate(by_meaning)}
        for i, d in enumerate(by_words):
            fused[d] += 0.5 / (RANK_FUSION_K + i)
        return sorted(close, key=lambda d: (-fused[d], -meaning[d]))

    def search_by_query(
        self,
        query: str,
        *,
        topic: Optional[str] = None,
        top_k: int = 3,
        min_sim: float = MIN_WORD_SIMILARITY,
    ) -> List[Dict[str, Any]]:
        """
        Searches guidelines by free-text query and optional topic.
        Uses meaning (Gemini embeddings) and words together, or words alone when embeddings are not available.
        Returns an empty list when no passage is relevant.
        """
        cleaned = (query or "").strip()
        if not cleaned:
            return []

        wanted = topic.strip().lower() if topic else None
        docs = {
            str(d["id"]): d
            for d in self.guidelines
            if not wanted or wanted in (str(d.get("topic", "")).lower(), str(d.get("category", "")).lower())
        }
        words = {d: sim for d, sim in self.word_scores(cleaned).items() if d in docs}

        vectors = self.guideline_vectors
        question = embed_question(cleaned) if vectors is not None else None
        if vectors is not None and question is not None:
            sims = vectors.matrix @ question
            meaning = {d: float(sim) for d, sim in zip(vectors.ids, sims, strict=True) if d in docs}
            ranked = self.rank_by_meaning(
                meaning, words, min_similarity=vectors.min_similarity, mode=vectors.mode
            )
            return [self._as_source(docs[d], meaning[d]) for d in ranked[:top_k]]

        ranked = sorted((d for d, sim in words.items() if sim >= min_sim), key=lambda d: -words[d])
        return [self._as_source(docs[d], words[d]) for d in ranked[:top_k]]

    @staticmethod
    def _format_shap_context(shap_contributions: Optional[List[Any]]) -> str:
        if not shap_contributions:
            return "- Not provided (use lifestyle metrics below)."
        lines = []
        for item in shap_contributions[:4]:
            if isinstance(item, dict):
                feat = item.get("feature", "")
                pts = float(item.get("impact_points", 0.0))
            else:
                feat = getattr(item, "feature", "")
                pts = float(getattr(item, "impact_points", 0.0))
            lines.append(f"- {feat}: {pts:+.2f} pts")
        return "\n".join(lines)

    @staticmethod
    def _build_prompt(
        student_data: Dict[str, Any],
        score: float,
        risk_level: str,
        retrieved: List[Dict[str, Any]],
        shap_contributions: Optional[List[Any]],
    ) -> str:
        context_text = "\n".join(
            [
                f"Protocol {idx} [{g['evidence_source']}] {g['title']}: {g['guideline_text']} | Baseline Action: {g['recommendation']}"
                for idx, g in enumerate(retrieved, start=1)
            ]
        )
        shap_context = RagAdvisorService._format_shap_context(shap_contributions)

        return f"""
You are an empathetic, evidence-based Student Wellness AI Advisor.

Student Profile:
- Predicted Wellness Score: {score:.2f}/10 (Risk Level: {risk_level})
- Sleep: {student_data.get('sleep_hours_per_night')} hrs/night
- Daily Screen Time: {student_data.get('avg_daily_usage_hours')} hrs
- Daily Unlocks: {student_data.get('daily_unlocks')} times
- Physical Activity: {student_data.get('physical_activity_hours', 'N/A')} hrs/day
- Study Hours: {student_data.get('study_hours', 'N/A')} hrs/day
- Stress Level: {student_data.get('stress_level')}

Top ML Explainability Drivers (SHAP):
{shap_context}

Ground-truth wellness guidelines context (ranked 1 to 3 by priority):
{context_text}

Task:
Return ONLY a valid JSON object with two keys:
1. "clinical_summary": A concise, supportive 2-sentence synthesis explaining how this student's top SHAP drivers and daily habits shape their {score:.2f}/10 score and why these 3 protocols help.
2. "step_recommendations": A JSON array of exactly 3 tailored 1-2 sentence action steps corresponding 1-to-1 with Protocol 1, Protocol 2, and Protocol 3 above. Adapt each recommendation specifically to this student's actual numbers (e.g., their exact sleep, usage, unlocks, exercise, or study hours) while staying strictly faithful to that protocol's baseline action.

Rules: Use ONLY facts grounded in the 3 protocols above. Do NOT invent medical diagnoses, supplements, or prescriptions.
""".strip()

    @staticmethod
    def _parse_gemini_json(raw_text: str, expected_steps: int = 3) -> Optional[Tuple[str, List[str]]]:
        """Parses structured JSON output from Gemini safely, stripping optional markdown fences."""
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            return None

        summary = str(payload.get("clinical_summary", "")).strip()
        steps = payload.get("step_recommendations")
        if not summary or not isinstance(steps, list) or len(steps) != expected_steps:
            return None

        clean_steps = [str(s).strip() for s in steps]
        if any(not s for s in clean_steps):
            return None
        return summary, clean_steps

    @staticmethod
    def _passes_safety_guardrails(summary: str) -> bool:
        lowered = summary.lower()
        if not lowered.strip():
            return False
        return not any(term in lowered for term in BANNED_MEDICAL_TERMS)

    def generate_plan(
        self,
        student_data: Dict[str, Any],
        score: float,
        shap_contributions: Optional[List[Any]] = None,
    ) -> WellnessActionPlan:
        """
        Augmentation & Generation Step:
        Retrieves SHAP-prioritized protocols and synthesizes an empathetic 2-sentence
        summary grounded strictly in the retrieved context, with a zero-failure fallback.
        """
        risk_level = classify_risk_level(score)

        retrieved = self.retrieve_guidelines(student_data, score, shap_contributions=shap_contributions)
        sources = [f"{g['title']} ({g['evidence_source']})" for g in retrieved]
        cited_source_ids = [g["id"] for g in retrieved]
        action_items = [
            ActionItem(
                step_number=idx,
                title=g["title"],
                recommendation=g["recommendation"],
                target_metric=g["target_metric"],
            )
            for idx, g in enumerate(retrieved, start=1)
        ]

        # 1. Try Gemini GenAI synthesis via services/llm_client.py
        client = self.llm_client if self.llm_client is not None else get_default_llm_client()
        if client is not None:
            try:
                prompt = self._build_prompt(student_data, score, risk_level, retrieved, shap_contributions)
                raw_text = client.generate_text(
                    prompt,
                    temperature=0.2,
                    max_output_tokens=450,
                    response_mime_type="application/json",
                )
                parsed = self._parse_gemini_json(raw_text, expected_steps=len(retrieved)) if raw_text else None
                if parsed is not None:
                    raw_summary, tailored_steps = parsed
                    clean_summary = raw_summary[:800].rsplit(" ", 1)[0] + "..." if len(raw_summary) > 800 else raw_summary

                    all_safe = self._passes_safety_guardrails(clean_summary) and all(
                        self._passes_safety_guardrails(step) for step in tailored_steps
                    )
                    if all_safe:
                        personalized_items = [
                            ActionItem(
                                step_number=idx,
                                title=g["title"],
                                recommendation=step_text[:400].rsplit(" ", 1)[0] + "..." if len(step_text) > 400 else step_text,
                                target_metric=g["target_metric"],
                            )
                            for idx, (g, step_text) in enumerate(zip(retrieved, tailored_steps), start=1)
                        ]
                        return WellnessActionPlan(
                            risk_level=risk_level,
                            clinical_summary=clean_summary,
                            grounded_guidelines=sources,
                            cited_source_ids=cited_source_ids,
                            action_items=personalized_items,
                            advisor_type="Google Gemini LLM + SHAP-RAG (Live)",
                            retrieval_method="SHAP-Ranked Hybrid Vector RAG (TF-IDF + Metadata)",
                        )
                logger.warning("Gemini output failed JSON/safety checks; switching to grounded fallback.")
            except Exception as exc:
                logger.warning("Gemini generation failed (%s); switching to grounded fallback.", exc)

        # 2. Deterministic Grounded RAG Fallback
        primary_topic = retrieved[0]["title"]
        summary = (
            f"Student exhibits a wellness estimate of {score:.2f}/10 (Risk Category: {risk_level}), "
            f"with SHAP-prioritized focus on {primary_topic} and daily behavioral balance. "
            f"Following the top three evidence-based protocols below directly targets your highest-impact habits."
        )

        return WellnessActionPlan(
            risk_level=risk_level,
            clinical_summary=summary,
            grounded_guidelines=sources,
            cited_source_ids=cited_source_ids,
            action_items=action_items,
            advisor_type="SHAP-RAG Wellness Protocol Engine (Ground-Truth)",
            retrieval_method="SHAP-Ranked Hybrid Vector RAG (TF-IDF + Metadata)",
        )
