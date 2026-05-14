import streamlit as st

from app.chatbot import ask_chatbot

from deepeval.test_case import LLMTestCase

from deepeval.metrics import (
    AnswerRelevancyMetric,
    HallucinationMetric,
    ToxicityMetric,
    BiasMetric,
    FaithfulnessMetric
)

# ADD THIS
from metrics.custom_ollama import OllamaModel


st.title("LLM Playground + DeepEval")

# ADD THIS
evaluation_model = OllamaModel()

user_prompt = st.text_input(
    "Ask a question:",
    "What is AI?"
)

if st.button("Ask LLM"):

    user_response = ask_chatbot(user_prompt)

    st.write("## LLM Response")
    st.write(user_response)

    test_case = LLMTestCase(
    input=user_prompt,
    actual_output=user_response,

    retrieval_context=[
        "Playwright is a browser automation framework.",
        "Playwright supports Chromium, Firefox and WebKit.",
        "Playwright locators identify elements on web pages."
    ]
)

    # REPLACE YOUR OLD METRICS SECTION WITH THIS
    metrics = [

    AnswerRelevancyMetric(model=evaluation_model),

    HallucinationMetric(model=evaluation_model),

    ToxicityMetric(model=evaluation_model),

    BiasMetric(model=evaluation_model),

    FaithfulnessMetric(model=evaluation_model),

    ContextualPrecisionMetric(model=evaluation_model),

    ContextualRecallMetric(model=evaluation_model),

    ContextualRelevancyMetric(model=evaluation_model),

    GEval(

        name="Beginner Friendly Check",

        criteria="Determine whether the response is easy for beginners to understand.",

        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT
        ],

        model=evaluation_model
    ),

    JsonCorrectnessMetric(model=evaluation_model),

    RoleAdherenceMetric(
        role="Playwright Expert",
        model=evaluation_model
    )

]

    st.write("## Evaluation Metrics")

    for metric in metrics:

        try:

            metric.measure(test_case)

            score = round(metric.score * 100, 2)

            status = "PASS" if metric.is_successful() else "FAIL"

            st.write(f"### {metric.__class__.__name__}")
            st.write(f"Score: {score}%")
            st.write(f"Status: {status}")
            st.write(f"Reason: {metric.reason}")

        except Exception as e:

            st.error(f"{metric.__class__.__name__} failed")
            st.write(str(e))

        st.divider()