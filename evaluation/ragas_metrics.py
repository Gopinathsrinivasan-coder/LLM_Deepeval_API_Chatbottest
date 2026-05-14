import sys
import os
from dotenv import load_dotenv

load_dotenv()

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from datasets import Dataset
from ragas import evaluate

# ✅ NEW RAGAS IMPORT STYLE (IMPORTANT)
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy
)

from langchain_openai import (
    AzureChatOpenAI,
    AzureOpenAIEmbeddings
)

from app.chatbot import ask_chatbot


# ---------------------------------
# ✅ DO NOT MODIFY ENDPOINT
# ---------------------------------
azure_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")

print("\nEndpoint:", azure_endpoint)
print("Chat Deployment:", os.getenv("AZURE_OPENAI_DEPLOYMENT"))
print("Embedding Deployment:", os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"))


# ---------------------------------
# Azure LLM
# ---------------------------------
azure_llm = AzureChatOpenAI(
    azure_endpoint=azure_endpoint,
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    api_version="2024-02-01-preview",
    temperature=0
)


# ---------------------------------
# Azure Embeddings
# ---------------------------------
azure_embeddings = AzureOpenAIEmbeddings(
    azure_endpoint=azure_endpoint,
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
    api_version="2024-02-01-preview"
)


# ---------------------------------
# Test Data
# ---------------------------------
questions = [
    "What is the capital of France?",
    "What is AWS Lambda?"
]

contexts = [
    ["France capital is Paris"],
    ["AWS Lambda is a serverless compute service"]
]

ground_truths = [
    "Paris",
    "AWS Lambda is a serverless compute service"
]

answers = []


# ---------------------------------
# Run chatbot
# ---------------------------------
for q in questions:
    response = ask_chatbot(q)

    print(f"\nQuestion: {q}")
    print(f"Chatbot Response: {response}")

    answers.append(response)


# ---------------------------------
# Dataset
# ---------------------------------
dataset = Dataset.from_dict({
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truths
})


# ---------------------------------
# Metrics
# ---------------------------------
metrics = [
    Faithfulness(llm=azure_llm),
    AnswerRelevancy(llm=azure_llm)
]


# ---------------------------------
# Run Evaluation
# ---------------------------------
result = evaluate(
    dataset=dataset,
    metrics=metrics,
    embeddings=azure_embeddings
)

print("\n========== RAGAS RESULTS ==========")
print(result)