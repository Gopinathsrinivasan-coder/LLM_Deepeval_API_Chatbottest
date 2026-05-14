import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric

from app.chatbot import ask_chatbot
from metrics.local_judge import LocalOllamaModel


def test_chatbot_response():

    question = "What is cloud computing?"

    response = ask_chatbot(question)

    test_case = LLMTestCase(
        input=question,
        actual_output=response,
        expected_output="Cloud computing delivers computing services over the internet."
    )

    local_model = LocalOllamaModel()

    metric = AnswerRelevancyMetric(
        threshold=0.5,
        model=local_model
    )

    assert_test(test_case, [metric])