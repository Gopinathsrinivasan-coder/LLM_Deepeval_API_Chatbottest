import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI

load_dotenv()

print(
    "Endpoint:",
    os.getenv("AZURE_OPENAI_ENDPOINT")
)

print(
    "Deployment:",
    os.getenv("AZURE_OPENAI_DEPLOYMENT")
)

llm = AzureChatOpenAI(
    azure_endpoint=os.getenv(
        "AZURE_OPENAI_ENDPOINT"
    ),
    api_key=os.getenv(
        "AZURE_OPENAI_API_KEY"
    ),
    azure_deployment=os.getenv(
        "AZURE_OPENAI_DEPLOYMENT"
    ),
    api_version="2024-02-01-preview",
    temperature=0
)

response = llm.invoke(
    "What is AWS Lambda?"
)

print("\nSUCCESS")
print(response.content)