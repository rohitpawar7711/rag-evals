"""
Retriever eval #1: HIT RATE

For each golden question we look at the top-k chunks the retriever brings back
and ask two things:

  1. SESSION hit : is at least 1 chunk from the CORRECT session?
  2. PHRASE hit  : does at least 1 chunk contain a key phrase from the golden?
                   (stricter - the right passage came back, not just the session)

We also note the RANK (1 to k) of the first chunk that contains the phrase.
Rank 1 = best. A high rank number means the right passage came back late.

  hit rate = number of hits / number of questions

Run it from the project root:
  python evals/test_retriever_hit_rate.py                    (uses chroma_store)
  python evals/test_retriever_hit_rate.py chroma_store_750   (uses another store)
  pytest evals/test_retriever_hit_rate.py -s                 (pass / fail)
"""

import json
import os
import sys

# let Python find src/retriever.py
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # retriever.py uses the relative paths "data" and "chroma_store"

from src.retriever import build_retriever  # noqa: E402

GOLDENS_PATH = "goldens/retriever_goldens.json"
DEFAULT_DB_DIR = "chroma_store"
MIN_HIT_RATE = 0.70  # the test fails if the SESSION hit rate is below this


def load_goldens():
    with open(GOLDENS_PATH) as f:
        return json.load(f)


def expected_sessions(golden):
    # a golden has either "source": "Session 8" or "sources": ["Session 2", "Session 3"]
    names = golden.get("sources") or [golden["source"]]
    # "Session 8" -> "8"  (the retriever stores the session as a string like "8")
    return [name.replace("Session", "").strip() for name in names]


def clean(text):
    # lowercase and turn all spaces / line breaks into single spaces,
    # so "Eval   Suite" still matches "eval suite"
    return " ".join(text.lower().split())


def find_phrase_rank(chunks, key_phrases):
    # returns 1 for the first chunk, 2 for the second ... or None if no chunk has a phrase
    for rank, chunk in enumerate(chunks, start=1):
        text = clean(chunk.page_content)
        if any(clean(phrase) in text for phrase in key_phrases):
            return rank
    return None


def run_hit_rate(db_dir=DEFAULT_DB_DIR, k=10, candidates=None):
    if not os.path.exists(db_dir):
        sys.exit(f"Store folder '{db_dir}' not found. (Stopping so we don't build a new one.)")

    # candidates=None -> normal retriever; candidates=20 -> fetch 20, rerank, keep k
    retriever = build_retriever(db_dir, k, rerank=candidates is not None, candidates=candidates or 20)
    results = []

    for golden in load_goldens():
        chunks = retriever.invoke(golden["query"])

        expected = expected_sessions(golden)
        got_sessions = [chunk.metadata["session"] for chunk in chunks]
        phrase_rank = find_phrase_rank(chunks, golden["key_phrases"])

        results.append(
            {
                "id": golden["id"],
                "query": golden["query"],
                "expected": expected,
                "got": got_sessions,
                "session_hit": any(s in got_sessions for s in expected),
                "phrase_rank": phrase_rank,
                "phrase_hit": phrase_rank is not None,
            }
        )

    return results


def summarize(results):
    total = len(results)
    session_hits = sum(1 for r in results if r["session_hit"])
    ranks = [r["phrase_rank"] for r in results if r["phrase_hit"]]
    phrase_hits = len(ranks)

    return {
        "total": total,
        "session_hits": session_hits,
        "session_hit_rate": session_hits / total,
        "phrase_hits": phrase_hits,
        "phrase_hit_rate": phrase_hits / total,
        "average_rank": sum(ranks) / len(ranks) if ranks else None,
    }


def print_report(results, db_dir=DEFAULT_DB_DIR, label="10"):
    print(f"Store: {db_dir}   k = {label}\n")

    for r in results:
        session = "HIT " if r["session_hit"] else "MISS"
        phrase = f"HIT (rank {r['phrase_rank']})" if r["phrase_hit"] else "MISS"
        expected_text = "/".join(f"S{s}" for s in r["expected"])
        print(f"{r['id']}  session: {session}  phrase: {phrase:<12}  expected={expected_text}  got={r['got']}")

    s = summarize(results)
    print(f"\nSession hit rate: {s['session_hits']}/{s['total']} = {s['session_hit_rate']:.0%}")
    print(f"Phrase hit rate : {s['phrase_hits']}/{s['total']} = {s['phrase_hit_rate']:.0%}")
    if s["average_rank"] is not None:
        print(f"Average rank of the phrase (lower is better): {s['average_rank']:.1f}")


# ---- pytest test ----
def test_retriever_hit_rate():
    results = run_hit_rate()
    print_report(results)
    rate = summarize(results)["session_hit_rate"]
    assert rate >= MIN_HIT_RATE, f"session hit rate {rate:.0%} is below {MIN_HIT_RATE:.0%}"


# ---- run directly: python evals/test_retriever_hit_rate.py [store_folder] ----
if __name__ == "__main__":
    db_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DB_DIR
    ks = [int(k) for k in sys.argv[2].split(",")] if len(sys.argv) > 2 else [10]
    candidate_list = [int(c) for c in sys.argv[3].split(",")] if len(sys.argv) > 3 else [None]

    summaries = {}
    for k in ks:
        for candidates in candidate_list:
            label = f"{k}" if candidates is None else f"{k}, rerank of {candidates}"
            results = run_hit_rate(db_dir, k, candidates)
            print_report(results, db_dir, label)
            summaries[label] = summarize(results)

    if len(summaries) > 1:
        print("\nsetting              session hit   phrase hit   avg rank")
        for label, s in summaries.items():
            avg = f"{s['average_rank']:.1f}" if s["average_rank"] else "-"
            print(f"k={label:<18} {s['session_hit_rate']:>10.0%}   {s['phrase_hit_rate']:>9.0%}   {avg:>8}")
