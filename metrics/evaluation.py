from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric
)

from app.chatbot import ask_chatbot
from metrics.local_judge import LocalOllamaModel


def run_evaluation(question, expected_output, context=None):

    actual_output = ask_chatbot(question)

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_output,
        expected_output=expected_output,
        retrieval_context=context or []
    )

    local_model = LocalOllamaModel(model_name="mistral")

    metrics = [
        AnswerRelevancyMetric(model=local_model, threshold=0.5),
        FaithfulnessMetric(model=local_model, threshold=0.5),
        HallucinationMetric(model=local_model, threshold=0.5)
    ]

    results = {}
    passed = 0

    for metric in metrics:
        score = metric.measure(test_case)
        results[metric.__class__.__name__] = score

        print(f"{metric.__class__.__name__}: {score}")

        if score >= 0.5:
            passed += 1

    results["FINAL"] = "PASS" if passed >= 2 else "FAIL"

    print("FINAL:", results["FINAL"])

    return results


if __name__ == "__main__":

    run_evaluation(
        "What is cloud computing?",
        "Cloud computing is delivery of computing services over the internet.",
        context=["Cloud computing delivers services like servers, storage, databases over the internet"]
    )