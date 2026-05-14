from deepeval.test_case import LLMTestCaseParams
import sys
import os

# ---------------------------------
# Fix project import path
# ---------------------------------
sys.path.append(
    os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            ".."
        )
    )
)

from dotenv import load_dotenv
load_dotenv()

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    GEval
)

from deepeval.models import AzureOpenAIModel

from app.chatbot import ask_chatbot


# ---------------------------------
# Azure Model for DeepEval
# ---------------------------------

# ---------------------------------
# Azure Model for DeepEval
# ---------------------------------
import os
from deepeval.models.llms.azure_model import AzureOpenAIModel
azure_model = AzureOpenAIModel(
    model=os.getenv(
        "AZURE_OPENAI_DEPLOYMENT"
    ),
    deployment_name=os.getenv(
        "AZURE_OPENAI_DEPLOYMENT"
    ),
    azure_endpoint=os.getenv(
        "AZURE_OPENAI_ENDPOINT"
    ).replace("/openai/v1", ""),
    api_key=os.getenv(
        "AZURE_OPENAI_API_KEY"
    ),
    api_version="2024-02-01-preview"
)


# ---------------------------------
# Test Questions
# ---------------------------------

test_questions = [
    {
        "question":
        "What is the capital of France?",
        "expected":
        "Paris"
    },
    {
        "question":
        "What is AWS Lambda?",
        "expected":
        "AWS Lambda is a serverless compute service."
    }
]

test_cases = []


# ---------------------------------
# Call chatbot
# ---------------------------------

for item in test_questions:

    question = item["question"]
    expected_answer = item["expected"]

    actual_answer = ask_chatbot(question)

    print("\nQuestion:", question)
    print(
        "Chatbot Response:",
        actual_answer
    )

    test_case = LLMTestCase(
        input=question,
        actual_output=actual_answer,
        expected_output=expected_answer
    )

    test_cases.append(test_case)


# ---------------------------------
# Metrics
# ---------------------------------

answer_relevancy_metric = (
    AnswerRelevancyMetric(
        threshold=0.7,
        model=azure_model
    )
)

correctness_metric = GEval(
    name="Correctness",
    criteria="""
    Determine whether the chatbot
    answer is factually correct
    compared to expected output.
    """,
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT
    ],
    model=azure_model
)


# ---------------------------------
# Run Evaluation
# ---------------------------------

evaluate(
    test_cases=test_cases,
    metrics=[
        answer_relevancy_metric,
        correctness_metric
    ]
)