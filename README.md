# 🧠 Student Mental Health Score Predictor & Cognitive Wellness AI

> **An end-to-end Machine Learning web application with Explainable AI (SHAP), Grounded RAG Wellness Recommendations (Google Gemini LLM), and SQLite B-Tree Indexed Architecture.**

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Random%20Forest%2086%25%20R%C2%B2-F7931E.svg)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP%20TreeExplainer-red.svg)](https://shap.readthedocs.io/)
[![Google Gemini](https://img.shields.io/badge/GenAI%20RAG-Gemini%20LLM-4285F4.svg)](https://aistudio.google.com/)
[![Pytest](https://img.shields.io/badge/Tests-22%20Passed%20%28100%25%29-brightgreen.svg)](https://docs.pytest.org/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render%20App-6366F1.svg)](https://shap-rag-wellness-ai.onrender.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Live Web App:** [https://shap-rag-wellness-ai.onrender.com/](https://shap-rag-wellness-ai.onrender.com/) | **Interactive API Docs:** [Swagger UI](https://shap-rag-wellness-ai.onrender.com/docs)

---

## 📖 Table of Contents
1. [Project Overview](#-project-overview)
2. [What Problem Does This Project Solve?](#-what-problem-does-this-project-solve)
3. [System Architecture](#-system-architecture)
   - [High-Level Architecture (HLA)](#1-high-level-architecture-hla)
   - [Low-Level Architecture & Execution Flow (LLA)](#2-low-level-architecture--data-flow-lla)
4. [Project Directory & File Structure](#-project-directory--file-structure)
5. [Core Components Explained](#-core-components-explained)
   - [A. Machine Learning Pipeline](#a-machine-learning-pipeline-scikit-learn)
   - [B. Explainable AI (SHAP TreeExplainer)](#b-explainable-ai-shap-treeexplainer)
   - [C. SHAP-Ranked Hybrid Vector RAG Advisor (Dual-Engine)](#c-shap-ranked-hybrid-vector-rag-advisor-dual-engine)
   - [D. Database & SQL Performance Tuning](#d-database--sql-performance-tuning-sqlite3--sqlalchemy)
   - [E. FastAPI Security & API Gateway](#e-fastapi-security--api-gateway)
   - [F. Interactive 24-Hour Builder UI (Daylight & Night Theme)](#f-interactive-24-hour-builder-ui-daylight--night-theme)
6. [Tools & Technologies Used](#-tools--technologies-used)
7. [Benchmark Performance & Model Metrics](#-benchmark-performance--model-metrics)
8. [Step-by-Step Installation & Run Guide](#-step-by-step-installation--run-guide)
9. [Automated Testing with Pytest](#-automated-testing-with-pytest)
10. [API Reference & Endpoints](#-api-reference--endpoints)

---

## 📌 Project Overview

The **Student Mental Health Score Predictor** is a student wellness intelligence application designed to assess student lifestyle patterns (screen time, phone unlocks, sleep duration, study load, and stress level) to predict a continuous **Wellness Estimate (1.0 to 10.0)** based on self-reported survey data.

Unlike traditional "black-box" models, this system provides:
1. **Mathematical Interpretability:** Uses **SHAP (SHapley Additive exPlanations)** to break down exactly how much each habit contributed to the final score in points.
2. **SHAP-Ranked Hybrid Vector RAG Remediation:** Uses a local TF-IDF cosine vector index over **8 curated wellness protocols** (*National Sleep Foundation*, *WHO*, *Stanford Neurobiology*, *ACSM*, *APA*, *Harvard Health*) prioritized by SHAP impact, with **Google Gemini (`gemini-3.5-flash-lite`, `temperature=0.2`)** personalizing both the wellness summary and 3 action steps in JSON mode.
3. **Database Performance Tuning:** Uses composite **B-Tree indexes** on SQLite to achieve a **74%+ query execution speedup**.
4. **Interactive 24-Hour Builder Web Interface:** Includes a 3-step habit builder, live 24-hour canvas ring, example profiles, and a Night/Daylight theme toggle.

---

## 🎯 What Problem Does This Project Solve?

Many students struggle with academic stress, irregular sleep schedules, and excessive social media consumption. However, existing mental health tools either:
- Rely on long, subjective questionnaires without machine learning predictions.
- Act as "black boxes" that give a score without explaining *why* the score occurred.
- Provide generic, ungrounded AI advice that can hallucinate unsafe suggestions.

**Our Solution:**
- Analyzes daily behavioral rhythms (screen time, phone unlocks, sleep, physical activity).
- Predicts a wellness estimate with **86% $R^2$ accuracy** on the 20% test split (not a clinical diagnosis).
- Tells the student: *"Screen time cost you -1.02 points, but your 8 hours of sleep added +0.29 points."*
- Delivers a safe, evidence-grounded action plan synthesized live by **Google Gemini LLM** (with zero-failure local fallback).

---

## 🏗️ System Architecture

### 1. High-Level Architecture (HLA)

The system consists of a client layer, an API security gateway, three independent core intelligence services, and an indexed relational database.

```mermaid
flowchart TD
    subgraph ClientLayer ["🖥️ Client Layer (Frontend)"]
        UI["Web Dashboard\n(HTML5 / CSS3 / Vanilla JS)"]
        Presets["Example Profiles\n(Balanced / Burnout / Screen)"]
        Theme["Theme Controller\n(Dark / Light Mode)"]
        Presets --> UI
        Theme --> UI
    end

    subgraph Gateway ["🛡️ API Gateway (FastAPI)"]
        CORS["CORS Middleware"]
        Limiter["SlowAPI Rate Limiter\n(30/min on /predict, 20/min default)"]
        Auth["X-API-KEY Security\n(Role-Based Token)"]
        Audit["Security Audit Logger"]
        CORS --> Limiter --> Auth --> Audit
    end

    subgraph ServiceLayer ["⚙️ Core Intelligence Services"]
        ML["Predictive ML Engine\nRegularized Random Forest\n(R² = 86.0%, MAE = 0.38)"]
        SHAP["Explainable AI (XAI)\nSHAP TreeExplainer\n(Feature Attributions)"]
        RAG["SHAP-Ranked Hybrid Vector RAG\nChunking + TF-IDF Cosine Index\n+ Google Gemini (temp=0.2)"]
    end

    subgraph DataLayer ["💾 Relational Storage Layer"]
        DB[("SQLite Database\nwellness_intelligence.db")]
        BTree["Composite B-Tree Indexes\nidx_score_stress\nidx_created_risk"]
        DB --- BTree
    end

    UI -->|"HTTP POST /predict\nJSON Payload"| Gateway
    Gateway -->|"Validated Data"| ML
    ML -->|"Inference & Tree Structure"| SHAP
    SHAP -->|"Top Negative Risk Drivers"| RAG
    ML -->|"Score & Risk Category"| RAG
    ML & SHAP & RAG -->|"Assessment & Audit Data"| DB
    Gateway -->|"Consolidated Response"| UI
```

---

### 2. Low-Level Architecture & Data Flow (LLA)

Here is the exact step-by-step sequence that happens when a user clicks **"Compute ML Signal & RAG Insights"**:

```mermaid
sequenceDiagram
    autonumber
    actor User as 👤 Student / User
    participant Browser as 🌐 Browser (js/main.js)
    participant FastAPI as ⚡ FastAPI (main.py)
    participant Model as 🌲 Random Forest Pipeline
    participant TreeExplainer as 🧠 SHAP Engine
    participant KnowledgeBase as 📚 Guidelines JSON KB
    participant Gemini as 🤖 Google Gemini LLM
    participant Database as 💾 SQLite B-Tree DB

    User->>Browser: Selects Preset or Fills Form Inputs
    Browser->>Browser: Client-Side Validation (Range & Types)
    Browser->>FastAPI: POST /predict (JSON Payload)
    
    FastAPI->>FastAPI: SlowAPI Rate Check & Pydantic Schema Validation
    
    FastAPI->>Model: Run Pipeline (Log-Transform + Scaler + RF Regressor)
    Model-->>FastAPI: Predicted Score (e.g., 5.11 / 10.0 High Risk)
    
    FastAPI->>TreeExplainer: Compute Shapley Values for Student Vector
    TreeExplainer-->>FastAPI: Feature Points (-1.02 screen, -0.12 sleep, etc.)
    
    FastAPI->>KnowledgeBase: SHAP-Ranked Hybrid Vector Retrieval (TF-IDF Cosine + Metadata Rules)
    KnowledgeBase-->>FastAPI: Top 3 SHAP-Prioritized Protocols
    
    alt Gemini API Key Available & Passes Safety Guardrails
        FastAPI->>Gemini: Low-Temp (0.2) JSON Prompt with Profile + SHAP Drivers + Grounded Guidelines
        Gemini-->>FastAPI: 2-Sentence Synthesis + 3 Tailored Steps + Cited Source IDs
    else Quota Exceeded, Guardrail Flagged, or Offline
        FastAPI->>FastAPI: Deterministic Grounded RAG Fallback Engine
    end
    
    FastAPI->>Database: INSERT into wellness_assessments & security_audit_logs
    Database-->>FastAPI: Record ID & Indexed Commit
    
    FastAPI-->>Browser: JSON Response (Score, SHAP Bars, Action Plan, Latency)
    Browser->>User: Render Estimate, Factor Bars & Three Steps
```

---

## 📂 Project Directory & File Structure

```text
Mental-Health-Score-main-dhruv/
│
├── core/                               # Application Core & Configurations
│   ├── config.py                       # Global settings, paths, and environment config
│   ├── database.py                     # SQLAlchemy engine, session maker, and DB init
│   └── security.py                     # SlowAPI rate limiting & API Key verification
│
├── data/                               # Wellness Guidelines & Knowledge Bases
│   └── wellness_guidelines.json        # 8 evidence-based student lifestyle protocols (NSF, WHO, Stanford, APA, Harvard)
│
├── models/                             # Data Models & Schemas
│   ├── db_models.py                    # SQLAlchemy ORM models (AssessmentRecord, SecurityAuditLog)
│   └── schemas.py                      # Pydantic v2 validation models & response schemas
│
├── services/                           # Business Logic & AI Engines
│   ├── shap_explainer.py               # SHAP TreeExplainer feature attribution service
│   ├── rag_advisor.py                  # SHAP-Ranked Hybrid Vector RAG advisor (TF-IDF + Gemini + Fallback)
│   ├── rag_evaluator.py                # Automated RAG evaluation suite (Hit@3, Source IDs, Safety)
│   └── sql_benchmark.py                # EXPLAIN QUERY PLAN performance benchmark runner
│
├── tests/                              # Automated Unit Testing Suite
│   ├── __init__.py
│   ├── test_api.py                     # API endpoints, validation, and security tests
│   └── test_model.py                   # Model inference bounds, SHAP integrity, RAG & evaluation tests
│
├── static frontend files/
│   ├── index.html                      # 3-step habit builder, auth dialogs, and result view
│   ├── style.css                       # Night/Daylight theme variables and responsive layout
│   └── js/                             # Modular ES modules (main.js, api.js, auth.js, results.js, scene.js)
│
├── ML Artifacts & Guides
│   ├── Mental_Health_Model.pkl         # Trained regularized Random Forest pipeline
│   ├── ML_Project.ipynb                # Exploratory data analysis & model experimentation notebook
│   ├── Student Social Media And Mental Health Impact.csv # 5,000-record dataset
│   ├── MODEL_TRAINING_AND_EVALUATION_GUIDE.md # Detailed ML training, CV, and residual analysis
│   └── RAG_AND_XAI_EVALUATION_GUIDE.md # SHAP-to-RAG pipeline, guardrails, and RAG Triad metrics
│
├── .gitignore                          # Git exclusions (ignores .env, *.db, __pycache__, local notes)
├── pytest.ini                          # Pytest configuration with pythonpath set
├── requirements.txt                    # Project dependencies
└── main.py                             # FastAPI application entry point & route definitions
```

---

## 🔬 Core Components Explained

### A. Machine Learning Pipeline (`Scikit-Learn`)
- **Algorithm:** `RandomForestRegressor` regularized with:
  - `n_estimators = 200` (ensemble forest size)
  - `max_depth = 12` (prevents excessive tree branching)
  - `min_samples_split = 6` & `min_samples_leaf = 3` (stops single-sample memorization)
- **Feature Engineering:**
  - `OrdinalEncoder` for `Stress_Level` (`Low < Medium < High < Very High`)
  - One-Hot Encoding (`handle_unknown="ignore"`) for categorical features (`Gender`, `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`, `Grouped_country`)
  - Log Transformation `np.log1p` on the skewed `Study_Hours` column (`Skewed_Pipeline`)
  - `StandardScaler` on numerical features
- **Result:** Balanced performance eliminating train-test overfitting:
  - Training $R^2 = 92.5\%$
  - Testing $R^2 = 86.03\%$
  - 5-Fold Cross-Validation $R^2 = 85.21\% \pm 1.51\%$
  - Mean Absolute Error (MAE) $= 0.38$ points

### B. Explainable AI (`SHAP TreeExplainer`)
- Eliminates the black-box nature of ensemble trees by computing Shapley additive values from cooperative game theory.
- Calculates exact marginal point contributions for every student feature:
  - Positive impact (+pts) indicates habits supporting wellness (e.g., adequate sleep, low unlocks).
  - Negative impact (-pts) flags behavioral risk vectors (e.g., screen fatigue, sedentary hours).

### C. SHAP-Ranked Hybrid Vector RAG Advisor (Dual-Engine)
- **End-to-End 7-Stage RAG Pipeline:**
  1. **Document Loader & Splitter:** Loads 8 curated lifestyle protocols from `data/wellness_guidelines.json` and chunks them into overlapping word windows with metadata (`target_metric`, `evidence_source`, `rule`).
  2. **Local Vector Store:** Indexes protocol chunks using `TfidfVectorizer` (1–2 n-grams) and cosine similarity for fast, deterministic offline & production retrieval.
  3. **SHAP-Driven Hybrid Retrieval:** Combines **SHAP negative impact magnitude**, **structured metadata threshold rules**, and **vector cosine similarity** so the student's biggest SHAP risk driver always ranks Step #1.
  4. **Context Engineering & Grounded JSON Generation:** Sends student metrics, top SHAP drivers, and Top-3 retrieved protocols to Google Gemini (`gemini-3.5-flash-lite`, `temperature=0.2`, `response_mime_type="application/json"`) to generate a tailored 2-sentence synthesis AND 3 student-specific action steps anchored strictly to the retrieved guidelines.
  5. **Guardrails & Deterministic Fallback:** Validates both the summary and all 3 tailored steps against banned medical terms, records `cited_source_ids`, caps length, and automatically falls back to deterministic KB protocols if Gemini is unavailable or flagged.
- **Automated RAG Evaluation (`python -m services.rag_evaluator`):**
  - Evaluated across 5 golden student profiles: **Retrieval Hit@3 = 1.00**, **SHAP Alignment = 0.80**, **Source IDs Present Rate = 1.00**, **Safety Pass Rate = 1.00**, **Relevance Pass Rate = 1.00**.

### D. Database & SQL Performance Tuning (`SQLite3` / `SQLAlchemy`)
- Stores student assessments in `wellness_assessments` and security events in `security_audit_logs`.
- **Composite B-Tree Indexes:**
  - `idx_score_stress` on `(predicted_score, stress_level)`
  - `idx_created_risk` on `(created_at, risk_level)`
- **Benchmark:** Tested on **10,000 synthetic records** using `EXPLAIN QUERY PLAN`:
  - Full Table Scan: `3.01 ms`
  - Indexed B-Tree Search: `0.76 ms`
  - **Speedup: 74.57% query latency reduction!**

### E. FastAPI Security & API Gateway
- **SlowAPI Rate Limiting:** Restricts `/predict` to `30 requests/minute` (default `20 requests/minute`) to mitigate denial-of-service attempts.
- **Role-Based Token Authentication:** Protects administrative endpoints via `X-API-KEY`.
- **Automated Audit Logging:** Logs request IPs, routes, and status codes for production compliance.
- **Enterprise `/health` Check:** Verifies database connectivity and model readiness.

### F. Interactive 24-Hour Builder UI (Daylight & Night Theme)
- **3-Step Habit Builder:** Walks through `You`, `Phone and study`, and `Rest` while updating a live 24-hour canvas ring.
- **Example Profiles:** Quick-fill options (`Balanced student`, `Exam burnout`, `Screen overload`).
- **Night & Daylight Themes:** Toggleable theme persisted in `localStorage`.

---

### G. Goal Planner & Approval

1. The student picks a target score and the habits to leave alone, in the **Plan** screen or in the Coach chat.
2. Python tries every safe combination of small first-week changes and returns up to three options. Limits are in `core/planner_config.py`.
3. If the goal is out of reach, the app says so and shows the nearest result.
4. The chosen option becomes a draft. The chat pauses with a LangGraph `interrupt()` until the student presses a button.
5. The AI has no tool that can approve a plan. Every active plan has a saved approval.

The **Plan** screen works without Gemini.

**Two models, two jobs.** The main model gives the displayed score. A second model is used only to compare habit changes, because the main one can move the wrong way. Both were tested on the same 20% split:

| | Main model | Simulation model |
|---|---|---|
| R² | 0.860 | 0.793 |
| Mean error (points) | 0.38 | 0.47 |
| One more hour of sleep lowers the score | 26.1% of students | 0% |
| One hour less screen time lowers the score | 26.0% of students | 0% |
| 25 fewer unlocks lowers the score | 33.1% of students | 0% |
| 20 more minutes of movement lowers the score | 46.6% of students | 0% |

The simulation model gives up some accuracy to keep its advice sensible. Its results are patterns in survey data, not causes.

Retrain it with `python train_simulation_model.py --output Simulation_Model.pkl`. See a live run with `python scripts/demo_goal.py`.

---

### H. Daily Check-ins, Reviews & Reminders

- **Daily answers:** Done, Partly or Missed for each task, with a forgotten day open for 7 days. Dates follow the student's own time zone.
- **Three missed days in a row:** the app asks one question, "What got in the way?", and suggests one change that fits the reason. Python chooses the change. Gemini only words it.
- **Weekly review:** runs from `POST /internal/jobs/run-due` with a secret header, or when the student opens the app. Each job is claimed once, so two runs make one review.
- **Every change needs approval.** The running plan stays active until the student accepts a new version.
- **Honest numbers:** days without an answer are shown as "not answered". They are never counted as missed, and paused days are left out.
- **Email is off by default.** At most one a day, outside quiet hours, with no score, habit or plan details.

See a run with `python scripts/demo_followup.py`.

---

### I. Exam Mode, Memory, Calendar & Feedback

- **Exam mode:** from 3 days before an exam, a plan with more than two tasks can shrink to the two that matter most. Afterwards the earlier plan is offered back. Both need approval.
- **What the coach remembers:** only study limits, place, time and dislikes. The coach can suggest a fact, but only the student's button saves it. Health details, names, contacts and scores are refused in code.
- **Calendar file:** steps with a time, plus the next review, as a standard `.ics` file.
- **Was this helpful?:** a yes or no with a fixed reason, never free text. `python scripts/feedback_report.py` prints the totals without personal data.
- **Print or save as PDF:** a plain one-page summary of the plan, the weeks and the estimates.

---

## 🛠️ Tools & Technologies Used

| Tool / Technology | Category | Purpose in Project |
| :--- | :--- | :--- |
| **Python 3.13** | Programming Language | Core development environment |
| **FastAPI** | Backend Framework | High-performance asynchronous REST API gateway |
| **Uvicorn** | ASGI Web Server | Production server running async event loop |
| **Scikit-Learn** | Machine Learning | Random Forest Regressor, preprocessing pipelines |
| **SHAP** | Explainable AI (XAI) | TreeExplainer for Shapley local feature attribution |
| **Google Gemini API** | Generative AI / LLM | Tailored summary & 3-step JSON personalization (`gemini-3.5-flash-lite`, `temp=0.2`) |
| **TF-IDF + Cosine Index** | Local Vector RAG | Chunking, indexing, and SHAP-weighted hybrid protocol retrieval |
| **SQLite3 & SQLAlchemy**| Database & ORM | Relational persistence with B-Tree composite indexing |
| **SlowAPI** | API Security | Rate limiting to prevent API abuse |
| **Pydantic v2** | Data Validation | Boundary enforcement and schema definitions |
| **Pytest** | Automated Testing | Comprehensive unit and integration test suite |
| **HTML5 / CSS3 / JS** | Frontend Interface | 3-step habit builder, 24-hour canvas ring, and Night/Daylight themes |

---

## 📊 Benchmark Performance & Model Metrics

### 1. Model Evaluation Metrics

| Metric | Score | Industry Standard Interpretation |
| :--- | :--- | :--- |
| **Testing $R^2$** | **86.03%** | Explains 86% of score variance across unseen student profiles |
| **5-Fold Cross-Validation** | **85.21% $\pm$ 1.51%** | High stability across all 5 cross-validation folds |
| **Training $R^2$** | **92.51%** | Well-regularized; prevents memorization overfitting |
| **Mean Absolute Error (MAE)** | **0.38 pts** | Average prediction error is under 0.4 points on a 10-point scale |
| **Residual Mean Bias** | **+0.03 pts** | Symmetrical, zero-centered errors (no systematic skew) |

### 2. Database SQL Execution Benchmark (10,000 Records)

| Query Type | Plan Executed | Execution Time | Performance Gain |
| :--- | :--- | :--- | :--- |
| **Unindexed Query** | `SCAN wellness_assessments` | `3.01 ms` | Baseline |
| **Indexed Query** | `SEARCH wellness_assessments USING COVERING INDEX idx_score_stress` | **`0.76 ms`** | **74.57% Faster** |

---

## 🏃 Step-by-Step Installation & Run Guide

### Step 1: Clone Repository
```bash
git clone https://github.com/dhruvkumrawat21/Mental-Health-Score.git
cd Mental-Health-Score
```

### Step 2: Create and Activate Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Required Packages
```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables (Optional)
Create a `.env` file in the root folder:
```env
# Optional: Add your Google Gemini API key for live LLM synthesis
GEMINI_API_KEY=your_gemini_api_key_here
```
> [!NOTE]
> If no Gemini API key is provided, the application runs smoothly using its **Deterministic Grounded RAG Wellness Engine** without any errors.
>
> Safety gate support wording (`SUPPORT_MESSAGE_INDIA` in `services/safety_gate.py`) and safety test cases (`tests/test_safety_gate.py`) **need review by a qualified person** before live student rollout.

### Step 5: Start the FastAPI Server
```bash
python -m uvicorn main:app --reload
```

### Step 6: Open the Dashboard
Open your web browser and navigate to:
👉 **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)**

Choose an example profile (e.g. `Balanced student` or `Exam burnout`) or adjust the sliders and click **"See my estimate"**!

---

## 🧪 Automated Testing with Pytest

The project includes an automated test suite covering API contracts, boundary validation, SHAP integrity, and database security.

Run all tests:
```bash
python -m pytest -v
```

### Test Coverage Summary:
- `test_health_check`: Verifies server status, database connection, and model readiness.
- `test_predict_success`: Validates end-to-end ML prediction, SHAP attribution, and RAG plan.
- `test_predict_validation_error_negative_age`: Confirms Pydantic rejects invalid inputs (e.g. age < 10).
- `test_predict_validation_error_excessive_sleep`: Rejects boundary violations (e.g. sleep > 24 hrs).
- `test_sql_benchmark_unauthorized`: Verifies 401 Unauthorized without API key.
- `test_sql_benchmark_authorized`: Confirms benchmark executes with valid `X-API-KEY`.
- `test_model_inference_bounds`: Ensures scores stay bounded between 1.0 and 10.0.
- `test_shap_explanation_integrity`: Verifies Shapley values and feature rankings.
- `test_rag_guidelines_retrieval`: Validates evidence-based guideline matching and cited source IDs.
- `test_shap_driven_rag_ranking`: Confirms top negative SHAP driver ranks Step #1 in retrieved RAG plan.
- `test_rag_evaluation_pipeline`: Validates automated RAG benchmarks (Hit@3, SHAP alignment, safety, source IDs).

**Result:** `22 passed (100% Passing)` ✅

---

## 📡 API Reference & Endpoints

| Method | Endpoint | Access | Description |
| :--- | :--- | :--- | :--- |
| **GET** | `/` | Public | Serves the web dashboard (`index.html`) |
| **GET** | `/health` | Public | System health check (DB, model, latency) |
| **POST** | `/predict` | Public (Rate-limited) | Runs inference, computes SHAP, returns RAG plan |
| **GET** | `/api/benchmark-sql` | Protected (`X-API-KEY`) | Executes query plan benchmark on SQLite |
| **GET** | `/api/assessments/recent`| Public | Retrieves recently logged assessments |
| **GET** | `/docs` | Public | Interactive Swagger UI API documentation |

---

## 👨‍💻 Author

**Dhruv Kumrawat**  
Master of Computer Applications (MCA), National Institute of Technology, Warangal (NIT Warangal)  
- **GitHub:** [@dhruvkumrawat21](https://github.com/dhruvkumrawat21)  
- **LinkedIn:** [dhruv-kumrawat21](https://www.linkedin.com/in/dhruv-kumrawat21)  

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
