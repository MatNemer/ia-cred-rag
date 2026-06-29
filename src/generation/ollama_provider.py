from __future__ import annotations

import json
import httpx

from src.generation.base import BaseLLMProvider


class OllamaProvider(BaseLLMProvider):
    """LLM local via Ollama. Gratuito, sem necessidade de API key."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        max_tokens: int = 1500,
        temperature: float = 0.1,
    ):
        self.base_url = base_url
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.label = f"Ollama ({model})"

    def _check(self) -> None:
        try:
            httpx.get(f"{self.base_url}/api/tags", timeout=3)
        except Exception:
            raise RuntimeError(
                "Ollama nao esta rodando.\n"
                "Instale em: https://ollama.com/download\n"
                "Execute: ollama pull llama3.2"
            )

    def generate(self, prompt: str) -> str:
        self._check()
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        response = httpx.post(f"{self.base_url}/api/generate", json=payload, timeout=120)
        response.raise_for_status()
        return response.json()["response"]

    def generate_stream(self, prompt: str):
        self._check()
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        with httpx.stream("POST", f"{self.base_url}/api/generate", json=payload, timeout=120) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line:
                    data = json.loads(line)
                    token = data.get("response", "")
                    if token:
                        yield token
                    if data.get("done"):
                        break
