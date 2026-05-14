from deepeval.models import DeepEvalBaseLLM
from langchain_ollama import ChatOllama


class LocalOllamaModel(DeepEvalBaseLLM):

    def __init__(self, model_name="phi3"):
        self.model = ChatOllama(model=model_name)

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        return self.model.invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        return (await self.model.ainvoke(prompt)).content

    def get_model_name(self):
        return "Local-Ollama-Judge"