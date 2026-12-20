"""
Builds the guideline vectors and compares three searches on the same questions.

Run once after any change to data/wellness_guidelines.json:   python -m evals.rag_compare

Needs GEMINI_API_KEY. Uses about 130 embedding requests and no chat requests.
The similarity limit and the search mode are chosen on one half of the questions (tuning) and the report
shows the other half (held out), so the numbers are not from questions the limit was fitted to.
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from services import llm_client
from services.embeddings import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    EMBEDDINGS_PATH,
    document_text,
    embed_texts,
    query_text,
    save_vectors,
)
from services.rag_advisor import GUIDELINES_PATH, MIN_WORD_SIMILARITY, RagAdvisorService

HERE = Path(__file__).resolve().parent
REPORT_PATH = HERE / "RAG_REPORT.md"
FIRST_GUIDELINES = 20  # the library before this upgrade
TOP_K = 3
BATCH = 20

Embed = Callable[[Sequence[str]], np.ndarray]


def embed_slowly(texts: Sequence[str]) -> np.ndarray:
    """Small batches with a pause, so the free per-minute limit is not reached."""
    rows: List[np.ndarray] = []
    for start in range(0, len(texts), BATCH):
        batch = list(texts[start : start + BATCH])
        for attempt in range(5):
            try:
                rows.append(embed_texts(batch, timeout_ms=60_000))
                break
            except Exception as exc:
                if attempt == 4 or "429" not in str(exc):
                    raise
                print(f"  limit reached, waiting {20 * (attempt + 1)} s")
                time.sleep(20 * (attempt + 1))
        print(f"  {min(start + BATCH, len(texts))} of {len(texts)} texts")
        if start + BATCH < len(texts):
            time.sleep(13)
    return np.vstack(rows)


def load_questions() -> List[Dict[str, Any]]:
    easy = json.loads((HERE / "search_questions.json").read_text(encoding="utf-8"))
    hard = json.loads((HERE / "search_questions_hard.json").read_text(encoding="utf-8"))
    rows = [
        {"id": q["id"], "group": "easy", "lang": "en", "query": q["query"], "before": q["accepted_ids"], "ok": q["accepted_ids"] + q.get("also_accepted", [])}
        for q in easy
    ]
    rows += [
        {"id": q["id"], "group": "hard", "lang": q["lang"], "query": q["query"], "before": q["accepted_before"], "ok": q["accepted_ids"]}
        for q in hard["questions"]
    ]
    rows += [
        {"id": q["id"], "group": "new", "lang": q["lang"], "query": q["query"], "before": [], "ok": q["accepted_ids"]}
        for q in hard["new_topics"]
    ]
    rows += [{"id": q["id"], "group": "off", "lang": "-", "query": q["query"], "before": [], "ok": []} for q in hard["off_topic"]]
    for i, row in enumerate(rows):
        row["tuning"] = i % 2 == 1
    return rows


def passed(row: Dict[str, Any], found: Sequence[str], key: str = "ok") -> bool:
    return not found if row["group"] == "off" else any(f in row[key] for f in found)


def word_search(service: RagAdvisorService, query: str) -> List[str]:
    scores = service.word_scores(query)
    return sorted((d for d, s in scores.items() if s >= MIN_WORD_SIMILARITY), key=lambda d: -scores[d])[:TOP_K]


def choose_limit(rows: List[Dict[str, Any]], search: Callable[[Dict[str, Any], float], List[str]]) -> Tuple[float, float]:
    """The limit with the best balance of found answers and refused off-topic questions."""
    asked = [r for r in rows if r["group"] != "off"]
    off = [r for r in rows if r["group"] == "off"]
    best: List[Tuple[float, float]] = []
    for limit in np.arange(0.20, 0.90, 0.005):
        hit = sum(passed(r, search(r, float(limit))) for r in asked) / len(asked)
        refused = sum(passed(r, search(r, float(limit))) for r in off) / len(off)
        best.append((round(hit + refused, 6), float(limit)))
    top = max(score for score, _ in best)
    limits = [limit for score, limit in best if score == top]
    return round(limits[len(limits) // 2], 3), top


def compare(embed: Embed) -> Tuple[Dict[str, Any], np.ndarray]:
    service = RagAdvisorService()
    docs = service.guidelines
    old_path = HERE / "results" / "first_guidelines.json"
    old_path.parent.mkdir(exist_ok=True)
    old_path.write_text(json.dumps(docs[:FIRST_GUIDELINES]), encoding="utf-8")
    old = RagAdvisorService(old_path)

    rows = load_questions()
    print(f"{len(docs)} guidelines and {len(rows)} questions")
    doc_matrix = embed([document_text(d) for d in docs])
    question_matrix = embed([query_text(r["query"]) for r in rows])
    ids = [str(d["id"]) for d in docs]
    for row, vector in zip(rows, question_matrix, strict=True):
        row["meaning"] = dict(zip(ids, (doc_matrix @ vector).tolist(), strict=True))
        row["words"] = service.word_scores(row["query"])

    def search(mode: str) -> Callable[[Dict[str, Any], float], List[str]]:
        return lambda r, limit: RagAdvisorService.rank_by_meaning(
            r["meaning"], r["words"], min_similarity=limit, mode=mode
        )[:TOP_K]

    tuning = [r for r in rows if r["tuning"]]
    tuned = {mode: choose_limit(tuning, search(mode)) for mode in ("hybrid", "embedding")}
    mode = max(("hybrid", "embedding"), key=lambda m: tuned[m][1])  # hybrid wins a tie

    for row in rows:
        row["found"] = {
            "Before: 20 guidelines, words only": word_search(old, row["query"]),
            "42 guidelines, words only": word_search(service, row["query"]),
            "42 guidelines, meaning only": search("embedding")(row, tuned["embedding"][0]),
            "42 guidelines, hybrid": search("hybrid")(row, tuned["hybrid"][0]),
        }
    return {"rows": rows, "limit": tuned[mode][0], "mode": mode, "tuned": tuned, "guidelines": docs}, doc_matrix


GROUPS: List[Tuple[str, Callable[[Dict[str, Any]], bool]]] = [
    ("Easy questions", lambda r: r["group"] == "easy"),
    ("Hard, English", lambda r: r["group"] == "hard" and r["lang"] == "en"),
    ("Hard, Hinglish", lambda r: r["group"] == "hard" and r["lang"] == "hi"),
    ("New topics", lambda r: r["group"] == "new"),
    ("Off-topic refused", lambda r: r["group"] == "off"),
]


def table(rows: List[Dict[str, Any]]) -> List[str]:
    names = list(rows[0]["found"])
    out = ["| Search | " + " | ".join(g for g, _ in GROUPS) + " |", "| --- |" + " --- |" * len(GROUPS)]
    for name in names:
        cells = []
        for _, belongs in GROUPS:
            group = [r for r in rows if belongs(r)]
            hits = sum(passed(r, r["found"][name]) for r in group)
            cells.append(f"{hits}/{len(group)} ({hits / len(group):.0%})" if group else "-")
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return out


def write_report(result: Dict[str, Any]) -> None:
    rows = result["rows"]
    chosen = "42 guidelines, hybrid" if result["mode"] == "hybrid" else "42 guidelines, meaning only"
    lines = [
        "# Guideline search: before and after",
        "",
        f"- Date: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
        f"- Embedding model: `{EMBEDDING_MODEL}`, {EMBEDDING_DIMENSIONS} dimensions",
        f"- Chosen search: **{result['mode']}**, similarity limit {result['limit']}",
        "- A question passes when a good guideline is in the top 3. An off-topic question passes when nothing is returned.",
        "- The questions were written by the developer, not by real students. The hard ones were written before any embedding result was seen.",
        "- \"New topics\" were not in the first 20 guidelines, so the old search could not answer them.",
        "",
        "## Held-out questions (not used to choose the limit)",
        "",
        *table([r for r in rows if not r["tuning"]]),
        "",
        "## All questions",
        "",
        *table(rows),
        "",
        f"## Questions that still fail with the chosen search ({chosen})",
        "",
    ]
    for r in rows:
        if not passed(r, r["found"][chosen]):
            lines.append(f"- {r['id']} \"{r['query']}\": got {r['found'][chosen] or 'nothing'}, wanted {r['ok'] or 'nothing'}")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    if len((llm_client.GEMINI_API_KEY or "").strip()) <= 10:
        print("GEMINI_API_KEY is not set.")
        return 1
    result, matrix = compare(embed_slowly)
    save_vectors(result["guidelines"], matrix, result["limit"], result["mode"])
    write_report(result)
    print(f"\nSaved {EMBEDDINGS_PATH.name} and {REPORT_PATH.name} (guidelines: {GUIDELINES_PATH.name})\n")
    print(REPORT_PATH.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
