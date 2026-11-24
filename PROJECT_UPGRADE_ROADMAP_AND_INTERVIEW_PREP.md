# Project Upgrade Roadmap & Interview Preparation Guide
**Project:** AI-Driven Student Wellness & Behavioral Risk Intelligence Platform  
**Target Role:** Technology Early Career Entry Program (6 Months) — State Street  
**Candidate:** Dhruv Kumrawat (NIT Warangal, MCA)

---

## 1. The Strategy: Realistic, Honest, and High-Impact

You don't need to fake complex Kubernetes, advanced Cloud Security, or multi-cloud CI/CD pipelines to crack the State Street interview. Interviewers quickly see through buzzwords if you cannot defend them.

Instead, our strategy focuses on **what is practical, highly relevant to their JD, and achievable for you to master and defend**:

| Area | What We Skip (For Now) | What We Implement & Learn Instead | Why This Matches State Street's JD |
| :--- | :--- | :--- | :--- |
| **Data & Databases** | Complex Apache Spark clusters | **SQLAlchemy + SQLite/PostgreSQL with Indexes & `EXPLAIN QUERY PLAN`** | The JD specifically asks for *"SQL performance tuning techniques including query plan understanding and management, SQL tracing, DB stats, indexing techniques"*. |
| **Generative AI** | Multi-agent Swarms, complex LangChain graphs | **Basic, Intuitive RAG with Gemini API + Vector Search / Semantic Retrieval** | The JD asks for *"Basic understanding of Generative AI and Retrieval-Augmented Generation (RAG), including prompting, embeddings, and evaluation techniques"*. |
| **AI / ML** | Black-box `.predict()` | **Explainable AI (SHAP TreeExplainer) + Diagnostic Breakdown** | Explains *why* the score was predicted, transforming a toy project into an actionable medical/behavioral decision-support tool. |
| **Security & SDLC** | Advanced IAM/KMS/Pen-testing | **API Key Header Authentication, Rate Limiting, Input Sanitization, and Pytest Unit Tests** | Demonstrates application security basics, robust error handling, and clean code principles. |

---

## 2. What We Will Add & Update in the Current Project

### Current Project Flow vs. Upgraded Project Flow

```text
CURRENT FLOW (Tutorial Level):
User Form ---> /predict (FastAPI) ---> model.predict() ---> Returns 6.77 (Lost forever)

UPGRADED ENTERPRISE FLOW:
User Form 
   │
   ▼
[ Security Layer: API Key Check & Rate Limiter ]
   │
   ▼
[ FastAPI /predict & /analyze ]
   ├──> 1. ML Model Inference: Predicts Score (e.g., 5.4 / 10)
   ├──> 2. SHAP Explainer: Identifies top risk factors (e.g., Sleep: -1.8, Unlocks: -1.2)
   ├──> 3. Basic RAG & Gemini Advisor:
   │       • Retrieves relevant lifestyle recommendations from Knowledge Base using Embeddings
   │       • Prompts Gemini to generate a personalized, goal-driven wellness action plan
   │
   ▼
[ SQL Database & Persistence Layer ]
   ├──> Saves assessment, risk level, and recommendations to Database
   ├──> Uses Indexed queries for fast longitudinal student analytics
   └──> Provides an `explain_query` utility to prove SQL performance tuning
```

---

### File Structure of the Upgraded Project

```text
Mental-Health-Score-main-dhruv/
│
├── data/
│   ├── Student Social Media And Mental Health Impact.csv  # Training dataset
│   └── wellness_guidelines.json                          # Vetted lifestyle & mental health rules for RAG
│
├── core/
│   ├── config.py             # Settings (API keys, DB paths, CORS)
│   ├── security.py           # API Key authentication & rate limiting
│   └── database.py           # SQLite / SQLAlchemy connection & session manager
│
├── models/
│   ├── db_models.py          # SQLAlchemy Models (Assessment, AuditLog, Student)
│   └── schemas.py            # Pydantic Schemas for validation & serialization
│
├── services/
│   ├── ml_service.py         # Model loading, inference, and SHAP explainability
│   ├── rag_service.py        # Knowledge base embeddings, similarity retrieval & Gemini prompt
│   └── sql_performance.py    # Demonstrates Query Plans (EXPLAIN QUERY PLAN) & index benchmarks
│
├── tests/
│   ├── test_api.py           # Pytest unit tests for endpoints
│   └── test_ml.py            # Pytest unit tests for model predictions & validation limits
│
├── main.py                   # Clean, professional FastAPI app (no tutorial strings!)
├── requirements.txt          # Updated dependencies
├── index.html / script.js    # Updated frontend showing Score + Key Factors + AI Recommendations
└── README.md                 # Professional documentation with architecture diagrams
```

---

## 3. Detailed Features to Implement

### Feature 1: SQL Database & Query Performance Tuning (State Street Favorite)
- **What it does:**
  - Persists every student assessment in an SQLite database (which uses standard SQL).
  - Creates indexes on frequently queried columns: `created_at`, `predicted_score`, `stress_level`.
  - Implements a service that demonstrates **Query Plan Execution**:
    - Query 1 (Without Index): Runs a `SELECT` on 10,000 synthetic records and shows a `SCAN TABLE` (Full Table Scan).
    - Query 2 (With B-Tree Index): Runs the same `SELECT` and shows `SEARCH TABLE USING INDEX`.
  - Displays execution time difference in milliseconds.
- **Why it matters:** In an interview, you can open this endpoint or show terminal output: *"I used SQLite's EXPLAIN QUERY PLAN to verify that our composite index reduced query scan cost from O(N) full table scan to O(log N) index traversal."*

### Feature 2: Basic RAG (Retrieval-Augmented Generation) & Gemini Advisor
- **What it does:**
  - Instead of letting the LLM hallucinate general advice, we create a structured local knowledge base of 15–20 evidence-based habits:
    - *Sleep hygiene:* Guidelines for REM sleep, phone cutoff 1 hour before bed.
    - *Screen fatigue:* Digital unlock boundaries, notification batching.
    - *Study-life balance:* Pomodoro intervals, physical activity impact.
  - When a student's score is low, the system:
    1. Identifies the student's top problem areas (e.g., Sleep < 5 hrs, Unlocks > 80).
    2. Retrieves the exact matching guidelines (using keyword/vector similarity).
    3. Feeds only those verified guidelines into Google Gemini with a prompt: *"Based strictly on these clinical lifestyle guidelines, create a 3-step action plan for this student."*
- **Why it matters:** This is the exact definition of RAG! It shows you know how to anchor GenAI to real ground-truth data.

### Feature 3: Explainable AI (SHAP TreeExplainer)
- **What it does:**
  - Uses the `shap` library to compute feature importance for each individual prediction.
  - Tells the user:
    - *"Your sleep of 4.5 hours lowered your score by -1.8 points."*
    - *"Your daily phone unlocks of 110 lowered your score by -1.1 points."*
    - *"Your study habits (+0.5) provided a positive buffer."*
- **Why it matters:** Black-box ML models are rejected in enterprise healthcare and banking. Explainable AI (XAI) proves your engineering maturity.

### Feature 4: Application Security & Code Professionalization
- **What it does:**
  - Replaces `{"Welcome to Sheryians AI School Guys"}` with an enterprise health check:
    ```json
    {
      "status": "healthy",
      "service": "student-wellness-intelligence-engine",
      "version": "2.0.0",
      "database_connected": true
    }
    ```
  - Adds an `X-API-KEY` header dependency for protected operations.
  - Adds `SlowAPI` rate-limiting (e.g. maximum 15 requests per minute per IP) to prevent denial-of-service abuse.
  - Adds automated unit tests (`pytest`) covering:
    - Normal prediction flow.
    - Boundary rejection (e.g. invalid age -5, sleep > 24 hours).
    - Health check response.

---

## 4. What Knowledge & Topics You MUST Learn (Interview Syllabus)

Here is your exact learning checklist with simple explanations you can study:

### Topic 1: SQL Performance Tuning & Indexing (High Priority for State Street)
1. **What is an Index (B-Tree)?**
   - *Simple Answer:* An index is like the index at the back of a textbook. Without an index, the database must look through every page (Full Table Scan / `SCAN TABLE`) $O(N)$. With an index, it jumps directly to the entry using a balanced tree (B-Tree) in $O(\log N)$ time.
2. **What is `EXPLAIN` or `EXPLAIN QUERY PLAN`?**
   - *Simple Answer:* It is a SQL command that tells you how the database engine intends to execute your query—whether it will scan the entire table or use an index.
3. **When should you NOT index a column?**
   - *Simple Answer:* On columns with very low cardinality (e.g., boolean True/False) or on tables that have massive, frequent `INSERT`/`UPDATE` operations because every insert forces the database to rewrite the index.
4. **What is a Composite Index?**
   - *Simple Answer:* An index on multiple columns together, e.g., `(user_id, created_at)`. Useful when filtering by user and sorting by date simultaneously.

---

### Topic 2: Basic RAG & Generative AI (High Priority for State Street)
1. **What is RAG (Retrieval-Augmented Generation)?**
   - *Simple Answer:* Standard LLMs have frozen knowledge and can hallucinate. RAG solves this in 3 steps:
     1. **Retrieve:** Search your private database/documents for information relevant to the user query.
     2. **Augment:** Inject those retrieved documents into the LLM's prompt as context.
     3. **Generate:** The LLM produces an answer grounded *strictly* in the provided documents.
2. **What is an Embedding?**
   - *Simple Answer:* Converting text into a numerical vector (a list of numbers) that captures semantic meaning. Words or sentences with similar meanings end up close to each other in vector space.
3. **What is Vector Similarity (Cosine Similarity)?**
   - *Simple Answer:* A mathematical formula that measures the angle between two vectors to see how close their meanings are, ranging from 0 (completely different) to 1 (identical).
4. **Why did you use RAG in this project?**
   - *Interview Answer:* *"In mental wellness and healthcare, an LLM must never invent arbitrary medical advice. I used RAG so that Gemini was strictly constrained by vetted, clinical student lifestyle guidelines."*

---

### Topic 3: Machine Learning & Explainable AI (SHAP)
1. **Why Random Forest over Linear Regression?**
   - *Interview Answer:* *"Lifestyle metrics have non-linear relationships. For example, 7 hours of sleep is great, but 2 hours or 16 hours are both harmful. Linear regression assumes a linear slope, whereas Random Forest uses an ensemble of decision trees that easily captures non-linear thresholds and feature interactions, resulting in an 88% $R^2$ score."*
2. **What is $R^2$ Score?**
   - *Simple Answer:* It represents the proportion of variance in the target variable explained by the features. An $R^2$ of 0.88 means our model explains 88% of the variability in student mental health scores.
3. **What is SHAP (SHapley Additive exPlanations)?**
   - *Simple Answer:* Based on cooperative game theory, SHAP calculates the exact marginal contribution of each feature to the final prediction, allowing us to explain why an individual received a specific score.

---

### Topic 4: REST API & Application Security Basics
1. **Why FastAPI over Flask?**
   - *Interview Answer:* *"FastAPI provides asynchronous concurrency (`async/await`), automatic OpenAPI/Swagger documentation, and native Pydantic data validation with strict type hints."*
2. **What security measures did you implement?**
   - *Interview Answer:* *"I restricted CORS, added API key validation to protect internal analytics routes, implemented rate-limiting with SlowAPI to prevent request flooding, and ensured all incoming request data is validated against strict Pydantic schemas."*
3. **Why did you write Unit Tests (`pytest`)?**
   - *Interview Answer:* *"To adhere to SDLC best practices. I wrote automated unit tests to verify that edge cases (like invalid hours or missing fields) fail gracefully with 422 HTTP errors and that model inferences remain consistent."*

---

## 5. Summary: What Your Resume Bullet Points Will Become

Once this code is updated, here is the exact text you can put on your resume:

> **AI-Driven Student Wellness & Behavioral Risk Intelligence System**  
> *Scikit-Learn, FastAPI, SQLite/SQLAlchemy, Google Gemini API, SHAP, Pytest*  
> - **Predictive ML & Explainability**: Engineered an 88% $R^2$ Random Forest regression pipeline on 5,000+ student records; integrated **SHAP TreeExplainer** to provide real-time feature attribution diagnostics.  
> - **Ground-Truth RAG & GenAI**: Built a Retrieval-Augmented Generation (RAG) advisor using **Google Gemini API** and a vetted lifestyle knowledge base to generate clinical remediation plans for at-risk profiles.  
> - **SQL Performance Tuning**: Designed an indexed relational database; utilized `EXPLAIN QUERY PLAN` to optimize query execution from full table scans to $O(\log N)$ B-Tree index lookups.  
> - **Security & SDLC Best Practices**: Implemented API Key security, SlowAPI rate-limiting, and comprehensive **Pytest** test coverage to ensure fault tolerance.
