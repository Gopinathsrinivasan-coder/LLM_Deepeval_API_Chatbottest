import os
from dotenv import load_dotenv
from langchain_openai import AzureOpenAIEmbeddings

load_dotenv()

print(
    "Endpoint:",
    os.getenv("AZURE_OPENAI_ENDPOINT")
)

print(
    "Embedding deployment:",
    os.getenv(
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
    )
)

embeddings = AzureOpenAIEmbeddings(
    azure_endpoint=os.getenv(
        "AZURE_OPENAI_ENDPOINT"
    ),
    api_key=os.getenv(
        "AZURE_OPENAI_API_KEY"
    ),
    azure_deployment=os.getenv(
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
    ),
    api_version="2024-02-01"
)

result = embeddings.embed_query(
    "What is AWS Lambda?"
)

print("\nSUCCESS")
print("Embedding Length:", len(result))
print(result[:5])