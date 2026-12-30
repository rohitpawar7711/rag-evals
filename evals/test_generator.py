"""
Generator eval #1: FAITHFULNESS + ANSWER RELEVANCY

We give the generator the correct chunks (from goldens/generator_goldens.json)
so only the generator is tested - no retrieval mistakes mixed in.

  answerable questions   -> a judge LLM scores two things (0 to 1):
       faithfulness       : is the answer grounded in the context (nothing invented)?
       answer relevancy   : does the answer actually address the question?
  unanswerable questions -> plain check: did it say "I don't know"? (no judge needed)

Run it from the project root:
  python evals/test_generator.py
  pytest evals/test_generator.py -s
"""

import json
import os
import sys

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # keep DeepEval from sending usage data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402

from src.generator import answer_question  # noqa: E402

GOLDENS_PATH = "goldens/generator_goldens.json"
JUDGE_MODEL = "gpt-4o-mini"
MIN_SCORE = 0.7       # a metric passes when its score is at least this
MIN_PASS_RATE = 0.80  # the pytest test fails if fewer than this share of questions pass
IDK_TEXT = "i don't know based on the course material"


def load_goldens():
    with open(GOLDENS_PATH) as f:
        return json.load(f)


def said_idk(answer):
    # lowercase, single spaces, straight apostrophes -> easy to compare
    text = " ".join(answer.lower().replace("’", "'").split())
    return IDK_TEXT in text


def run_generator_eval():
    results = []

    for golden in load_goldens():
        output = answer_question(golden["question"], contexts=golden["context"])
        answer = output["answer"]

        row = {
            "id": golden["id"],
            "type": golden["type"],
            "question": golden["question"],
            "answer": answer,
            "said_idk": said_idk(answer),
        }

        if golden["type"] == "answerable":
            test_case = LLMTestCase(
                input=golden["question"],
                actual_output=answer,
                retrieval_context=golden["context"],
            )
            faithfulness = FaithfulnessMetric(threshold=MIN_SCORE, model=JUDGE_MODEL, async_mode=False)
            relevancy = AnswerRelevancyMetric(threshold=MIN_SCORE, model=JUDGE_MODEL, async_mode=False)
            faithfulness.measure(test_case)
            relevancy.measure(test_case)

            row["faithfulness"] = faithfulness.score
            row["faithfulness_reason"] = faithfulness.reason
            row["relevancy"] = relevancy.score
            row["relevancy_reason"] = relevancy.reason
            row["passed"] = faithfulness.success and relevancy.success
        else:
            row["passed"] = row["said_idk"]  # for an unanswerable question, "I don't know" is correct

        results.append(row)

    return results


def print_report(results):
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        if r["type"] == "answerable":
            line = f"faithfulness {r['faithfulness']:.2f}  relevancy {r['relevancy']:.2f}"
            if r["said_idk"]:
                line += "  (said I don't know!)"
        else:
            line = "said I don't know" if r["said_idk"] else "did NOT say I don't know"
        print(f"{r['id']}  {r['type']:<12} {status}  {line}")

        if not r["passed"]:
            print(f"       question: {r['question']}")
            print(f"       answer  : {r['answer'][:200]}")
            if r["type"] == "answerable":
                print(f"       faithfulness reason: {r['faithfulness_reason']}")
                print(f"       relevancy reason   : {r['relevancy_reason']}")

    answerable = [r for r in results if r["type"] == "answerable"]
    unanswerable = [r for r in results if r["type"] == "unanswerable"]
    print(f"\nAnswerable  : {sum(r['passed'] for r in answerable)}/{len(answerable)} passed")
    print(f"  average faithfulness: {sum(r['faithfulness'] for r in answerable) / len(answerable):.2f}")
    print(f"  average relevancy   : {sum(r['relevancy'] for r in answerable) / len(answerable):.2f}")
    print(f"Unanswerable: {sum(r['passed'] for r in unanswerable)}/{len(unanswerable)} said I don't know")


# ---- pytest test ----
def test_generator():
    results = run_generator_eval()
    print_report(results)
    pass_rate = sum(r["passed"] for r in results) / len(results)
    assert pass_rate >= MIN_PASS_RATE, f"pass rate {pass_rate:.0%} is below {MIN_PASS_RATE:.0%}"


# ---- run directly: python evals/test_generator.py ----
if __name__ == "__main__":
    print_report(run_generator_eval())
