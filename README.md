# Sathi AI

**Student Mental Health Score Predictor with AI Wellness Coach.** An AI coach that helps students turn a wellness estimate into a small weekly plan, and then follows up on it.

[Live app](https://shap-rag-wellness-ai.onrender.com/) · [API docs](https://shap-rag-wellness-ai.onrender.com/docs)

The free server sleeps when nobody uses it, so the first visit can take about a minute.

> This is a student project. The score is an estimate from self-reported habits, not a diagnosis. The app is not monitored and cannot respond to emergencies. In India, Tele-MANAS is free on 14416.

| Estimate | Safe options for a goal |
| --- | --- |
| ![The wellness estimate](docs/images/result.jpg) | ![Three options that reach toward the goal](docs/images/options.jpg) |

| The coach chooses its own tools | It asks when a step fails |
| --- | --- |
| ![Coach answer with the steps it took](docs/images/coach.png) | ![The app asks what got in the way](docs/images/ask.jpg) |

## What it does

The first version ran one fixed chain: predict, explain, search, advise, stop. This version keeps going:

1. **Predict** a wellness estimate from 1 to 10 (Random Forest).
2. **Explain** which habits moved it (SHAP).
3. **Advise** with sources from CDC, NHS, WHO and others (RAG).
4. **Plan**: try every safe combination of small habit changes and offer up to three options.
5. **Ask**: nothing starts until the student approves it.
6. **Follow up**: daily check-ins, a weekly review, and a smaller or different step when something does not work.

There is also an exam mode, a short memory that the student controls, a calendar file, and data download and delete.

## Where the AI agent is, and where it is not

| Part | Who decides |
| --- | --- |
| Understanding a message and choosing tools | Gemini, in a LangGraph loop with at most 8 tool calls |
| Scores, limits and plan numbers | Python and the trained models |
| Starting or changing a plan | Only the student, with a button. The agent has no tool for it |
| Follow-up after missed days | Fixed rules in code |

```mermaid
flowchart TD
    U[Student message] --> G{Safety gate}
    G -- risk or unclear --> H[Helpline message, no coaching]
    G -- ok --> I[Understand the intent]
    I --> A[Agent: Gemini]
    A <--> T[Tools: history, SHAP, guideline search, goal planner, check-in, plan draft]
    A --> C[Check: remove sources that were not found]
    C --> R[Reply with the steps it took]
    T --> D[(PostgreSQL)]
    A -- plan draft --> P[Pause until the student approves]
    P --> D
```

## Results

**Models** (20% test split, 1,000 students)

| Model | Used for | R² | Mean error |
| --- | --- | --- | --- |
| Main Random Forest | The score that is shown | 0.860 | 0.38 points |
| Monotonic Random Forest | Only the difference after a change | 0.793 | 0.47 points |

The second model exists because the main one sometimes said that more sleep lowers the score. The monotonic model did that for none of the test students.

**Guideline search** (a good source in the top 3)

| Questions | TF-IDF, 20 guidelines | Hybrid search, 42 guidelines |
| --- | --- | --- |
| Easy English | 29/32 | 32/32 |
| Hard English | 6/15 | 15/15 |
| Hinglish | 5/15 | 15/15 |
| Topics added later | 0/10 | 9/10 |
| Off-topic, must return nothing | 11/12 | 12/12 |

My first test gave 91%, but its questions used the same words as the guidelines. I wrote harder ones, the way students type, and the old search fell to 33% for Hinglish. I then added Gemini embeddings. The set is small and I wrote it myself, so it shows the direction, not how real students will fare. Details: [evals/RAG_REPORT.md](evals/RAG_REPORT.md).

**Agent** (real Gemini calls, one run of each scenario)

| Check | Result |
| --- | --- |
| Live conversations with the right tools and a correct outcome | 23/23 |
| Plans active without the student's approval | 0 |
| Access to another student's data, over 14 routes | 0 |
| Messages that show risk, stopped with a helpline | 42/42 |
| Everyday messages stopped by mistake | 0/63 |

In the first valid results, "Am I doing better?" was stopped by the safety check every time, and a Hinglish message about exam stress got a form instead of an answer. I fixed both and ran the same set again. So these numbers show that the known problems are fixed. They do not prove that new messages will do as well. Full report: [evals/REPORT.md](evals/REPORT.md).

## Problems that testing found

- On PostgreSQL the first coach message would have waited forever, because a table setup ran inside an open transaction.
- One Gemini request hung for ten minutes. Requests now have a time limit.
- The safety check stopped ordinary questions such as "Am I doing better?".
- My first evaluation counted answers that never happened as passes.
- A test failed only between midnight and 5:30 in India, because the CI server uses UTC.

## Tech

Python 3.13, FastAPI, LangGraph, Gemini, scikit-learn, SHAP, SQLAlchemy, Alembic, PostgreSQL (Neon), plain JavaScript and Canvas, pytest, Ruff, mypy, GitHub Actions, Render.

## Run it

```bash
git clone https://github.com/dhruvkumrawat21/Mental-Health-Score.git
cd Mental-Health-Score
pip install -r requirements-dev.txt
cp .env.example .env        # add GEMINI_API_KEY for the coach. The rest works without it.
python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000

**See a whole week in two minutes:** `python scripts/demo_server.py` opens the same app on port 8001 with a sample student and a "Next day" button. It uses a temporary database.

```bash
python -m pytest -q                     # no key or network needed
python -m evals.run_evals --offline     # rules that live in code
python -m evals.run_evals --live        # real Gemini, about 25 minutes on the free limit
python -m evals.rag_compare             # run again after changing the guidelines
```

## Project map

| Folder | Content |
| --- | --- |
| `routes/` | API endpoints |
| `services/agent_graph.py` | The LangGraph agent |
| `services/goal_planner.py` | The search over safe habit changes |
| `services/rag_advisor.py`, `services/embeddings.py` | Guideline search |
| `services/safety_gate.py` | Runs before every chat message |
| `evals/` | Scenarios, questions and reports |
| `js/`, `style.css`, `index.html` | The website |
| `render.yaml` | Deployment settings |

## Limits

- The training data is a survey of about 5,000 students. It shows patterns, not causes.
- No real students have used the app in a study, and no counsellor has reviewed the safety wording yet.
- Emails go out through the owner's Gmail (a small Apps Script), which has a daily limit. A larger app would use a verified domain.
- Check-ins are reported by the student. The app does not read phone data.

## Author

**Dhruv Kumrawat**, MCA, NIT Warangal. [GitHub](https://github.com/dhruvkumrawat21) · [LinkedIn](https://www.linkedin.com/in/dhruv-kumrawat21)
