# Guideline search and explanations

## Explanations (SHAP)

`services/shap_explainer.py` uses SHAP TreeExplainer on the main Random Forest. It shows how many points each habit added to or took from one estimate. It explains the current estimate. It does not say what happens after a change, so the goal planner tests each change with the model instead.

## Guideline library

`data/wellness_guidelines.json` holds 42 short entries written in our own words. Each one links to a page from CDC, NHS, NHLBI, NIMH, MedlinePlus or WHO.

## Two ways to search

| | After an estimate | In the Coach |
| --- | --- | --- |
| Query | The student's habits and the SHAP result | The question that the agent writes |
| Method | Rules, SHAP size and TF-IDF words | Gemini embeddings and TF-IDF words, joined by rank |
| When | Every estimate | Only when the agent calls the search tool |
| Nothing relevant | Not possible, habits always match | Returns nothing, and the agent says so |

The guideline vectors are saved in `data/guideline_embeddings.npz`, so only the question is embedded at run time. If Gemini does not answer in 6 seconds, the search uses words only.

After any change to the library, run `python -m evals.rag_compare`. It builds the vectors again and writes [evals/RAG_REPORT.md](evals/RAG_REPORT.md).

## Checks on every answer

- A source id that the search did not return is removed from the reply.
- Steps that contain medical terms, such as a dose or a prescription, are replaced by the original guideline text.
