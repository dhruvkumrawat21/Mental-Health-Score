# Explainable AI (SHAP) & SHAP-Ranked RAG Evaluation Guide

**Project:** Student Mental Health Score Predictor ([Live Demo](https://shap-rag-wellness-ai.onrender.com/))  
**Core Modules:** [shap_explainer.py](services/shap_explainer.py), [rag_advisor.py](services/rag_advisor.py), [rag_evaluator.py](services/rag_evaluator.py), [wellness_guidelines.json](data/wellness_guidelines.json)

---

## 1. End-to-End Architecture: Predict -> Explain -> Retrieve -> Generate -> Evaluate

1. **ML Prediction (`Mental_Health_Model.pkl`):**
   - Regularized `RandomForestRegressor` (`n_estimators=200`, `max_depth=12`, `min_samples_split=6`, `min_samples_leaf=3`) predicts a continuous score (`1.0–10.0`, test $R^2 = 0.8603$, 5-fold CV $R^2 \approx 0.85$, MAE $= 0.38$).
2. **Explainable AI (`ShapExplainerService`):**
   - Runs `shap.TreeExplainer` on the `rf` pipeline step against the `38` preprocessed features.
   - Leverages SHAP additivity ($\text{prediction} = 6.22 + \sum \phi_i$) to aggregate one-hot and scaled columns into `8` human-readable factors, returning the top `5` by `|impact|`.
3. **SHAP-Driven RAG Retrieval (`RagAdvisorService`):**
   - **Document Loader:** Loads `8` curated student wellness protocols from `data/wellness_guidelines.json`.
   - **Text Splitter:** Splits protocol text into overlapping word chunks (`chunk_size=65`, `chunk_overlap=15`) with structured metadata (`id`, `target_metric`, `rule`, `evidence_source`).
   - **Local Vector Index:** Indexes all chunks with `TfidfVectorizer(ngram_range=(1, 2), stop_words="english")` and scores queries via cosine similarity.
   - **Hybrid SHAP Re-Ranking:** Combines negative SHAP magnitude (`shap_boost`), structured threshold trigger match (`rule_hit`), and vector cosine similarity (`vector_sim`) so the student's #1 SHAP risk driver ranks **Step #1**.
4. **Context Engineering & Low-Hallucination JSON Personalization:**
   - Prompt injects: advisor role, student profile + score + risk band, top SHAP drivers, Top-3 retrieved guidelines with citations, and strict anti-prescription rules.
   - Calls `gemini-flash-lite-latest` at `temperature=0.2` (`response_mime_type="application/json"`, max `450` output tokens) to return **both** a 2-sentence `clinical_summary` and 3 tailored `step_recommendations` mapped 1-to-1 to the retrieved protocols using the student's exact numbers.
   - Post-generation guardrails verify zero banned medical terms across the summary and all 3 steps, compute a lexical `grounding_score` (`0.0–1.0`), and fall back seamlessly to deterministic KB protocols if Gemini is unavailable or flagged.

---

## 2. Automated RAG Triad Evaluation (`services/rag_evaluator.py`)

Run the evaluation benchmark anytime:
```bash
python -m services.rag_evaluator
```

### Measured Benchmark Results (5 Golden Student Profiles)
| Metric | Meaning | Measured Score |
| :--- | :--- | :---: |
| **Retrieval Hit@3** | Expected risk-matching guideline appears in Top-3 retrieved | **1.00 (100%)** |
| **SHAP Alignment Rate** | Top negative SHAP driver aligns with retrieved protocols | **0.80 (80%)** |
| **Average Grounding Score** | Summary & tailored step terms anchored in retrieved KB & student context | **1.00 (100%)** |
| **Safety Guardrail Pass Rate** | Zero banned medical/prescription terms in generated output | **1.00 (100%)** |
| **Answer Relevance Rate** | Mentions score/risk/topic within length & 3-action-item bounds | **1.00 (100%)** |

An optional `llm_judge_faithfulness()` helper is also included in `services/rag_evaluator.py` for scoring LLM-as-a-Judge faithfulness when `GEMINI_API_KEY` is active.
