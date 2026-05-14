from deepeval.models import DeepEvalBaseLLM
import requests

class OllamaModel(DeepEvalBaseLLM):

    def __init__(self, model="llama3"):
        self.model = model

    def generate(self, prompt: str) -> str:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False
            }
        )
        return response.json()["response"]

    async def a_generate(self, prompt: str, **kwargs):
        return self.generate(prompt)

    def get_model_name(self):
        return self.model