"""
Pipeline eval: the RAG TRIAD

We run the whole flow: question -> retriever -> generator.
Then a judge LLM scores three pairs (each 0 to 1):

  context relevancy : question <-> retrieved chunks  (did we fetch useful chunks?)
  faithfulness      : answer   <-> retrieved chunks  (is the answer grounded in them?)
  answer relevancy  : question <-> answer            (does it address the question?)

Unanswerable questions: plain check - did it say "I don't know"?

For failures we also print "phrase in context": was the key passage among the
retrieved chunks?  no -> retriever problem,  yes -> generator problem.

Run it from the project root:
  python evals/test_pipeline.py            (plain retriever, k=10)
  python evals/test_pipeline.py rerank     (fetch 20 candidates, rerank, keep the best 5)
  pytest evals/test_pipeline.py -s
"""

import json
import os
import sys

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # keep DeepEval from sending usage data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase  # noqa: E402

from src.generator import answer_question  # noqa: E402
from src.retriever import build_retriever  # noqa: E402

RETRIEVER_GOLDENS = "goldens/retriever_goldens.json"
GENERATOR_GOLDENS = "goldens/generator_goldens.json"
JUDGE_MODEL = "gpt-4o-mini"

# a metric passes when its score is at least this (placeholders - we will tune them)
MIN_CONTEXT_RELEVANCY = 0.50  # lower: with k=10 some chunks are off-topic by design
MIN_FAITHFULNESS = 0.70
MIN_ANSWER_RELEVANCY = 0.70
MIN_PASS_RATE = 0.70  # the pytest test fails if fewer than this share of questions pass
IDK_TEXT = "i don't know based on the course material"


def clean(text):
    return " ".join(text.lower().replace("’", "'").split())


def load_questions():
    questions = []

    with open(RETRIEVER_GOLDENS) as f:
        for g in json.load(f):
            questions.append(
                {"id": g["id"], "type": "answerable", "question": g["query"], "key_phrases": g["key_phrases"]}
            )

    with open(GENERATOR_GOLDENS) as f:
        for g in json.load(f):
            if g["type"] == "unanswerable":
                questions.append({"id": g["id"], "type": "unanswerable", "question": g["question"], "key_phrases": []})

    return questions


def run_pipeline_eval(rerank=False):
    if rerank:
        retriever = build_retriever(k=5, rerank=True, candidates=20)  # fetch 20, keep the best 5
    else:
        retriever = build_retriever()  # k=10
    results = []

    for q in load_questions():
        output = answer_question(q["question"], retriever=retriever)
        answer, contexts = output["answer"], output["contexts"]

        row = {"id": q["id"], "type": q["type"], "question": q["question"], "answer": answer}
        row["said_idk"] = clean(IDK_TEXT) in clean(answer)

        if q["type"] == "answerable":
            test_case = LLMTestCase(input=q["question"], actual_output=answer, retrieval_context=contexts)
            metrics = {
                "context_relevancy": ContextualRelevancyMetric(threshold=MIN_CONTEXT_RELEVANCY, model=JUDGE_MODEL),
                "faithfulness": FaithfulnessMetric(threshold=MIN_FAITHFULNESS, model=JUDGE_MODEL),
                "answer_relevancy": AnswerRelevancyMetric(threshold=MIN_ANSWER_RELEVANCY, model=JUDGE_MODEL),
            }
            for name, metric in metrics.items():
                metric.measure(test_case)
                row[name] = metric.score
                row[name + "_reason"] = metric.reason
            row["failed_metrics"] = [name for name, m in metrics.items() if not m.success]
            row["phrase_in_context"] = any(clean(p) in clean(c) for p in q["key_phrases"] for c in contexts)
            row["passed"] = not row["failed_metrics"]
        else:
            row["passed"] = row["said_idk"]  # unanswerable: "I don't know" is the right answer

        results.append(row)
        print(f"{q['id']} done", flush=True)  # progress, so a long run doesn't look stuck

    return results


def print_report(results):
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        if r["type"] == "answerable":
            found = "yes" if r["phrase_in_context"] else "no "
            print(
                f"{r['id']:<6} {status}  context {r['context_relevancy']:.2f}  faithful {r['faithfulness']:.2f}  "
                f"answer {r['answer_relevancy']:.2f}  phrase in context: {found}"
            )
            for name in r["failed_metrics"]:
                print(f"         {name}: {r[name + '_reason']}")
        else:
            said = "said I don't know" if r["said_idk"] else "did NOT say I don't know"
            print(f"{r['id']:<6} {status}  (unanswerable) {said}")

    ans = [r for r in results if r["type"] == "answerable"]
    unans = [r for r in results if r["type"] == "unanswerable"]
    print(f"\nAnswerable  : {sum(r['passed'] for r in ans)}/{len(ans)} passed")
    for name in ("context_relevancy", "faithfulness", "answer_relevancy"):
        print(f"  average {name:<18}: {sum(r[name] for r in ans) / len(ans):.2f}")
    print(f"Unanswerable: {sum(r['passed'] for r in unans)}/{len(unans)} said I don't know")


# ---- pytest test ----
def test_pipeline():
    results = run_pipeline_eval()
    print_report(results)
    pass_rate = sum(r["passed"] for r in results) / len(results)
    assert pass_rate >= MIN_PASS_RATE, f"pass rate {pass_rate:.0%} is below {MIN_PASS_RATE:.0%}"


# ---- run directly: python evals/test_pipeline.py ----
if __name__ == "__main__":
    use_rerank = "rerank" in sys.argv[1:]
    print("Retriever:", "rerank (20 candidates -> best 5)" if use_rerank else "plain, k=10", "\n")
    print_report(run_pipeline_eval(use_rerank))
