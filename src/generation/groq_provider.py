from __future__ import annotations

from src.generation.base import BaseLLMProvider

# Modelos gratuitos disponíveis no Groq (tier free: 30 req/min)
GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "gemma2-9b-it",
    "llama-3.1-70b-versatile",
]


class GroqProvider(BaseLLMProvider):
    """LLM via Groq Cloud. Gratuito com API key (30 req/min no free tier).
    Obtenha sua chave em: https://console.groq.com
    """

    def __init__(
        self,
        api_key: str,
        model: str = "llama3-8b-8192",
        max_tokens: int = 1500,
        temperature: float = 0.1,
    ):
        try:
            from groq import Groq
        except ImportError:
            raise ImportError("Execute: pip install groq")

        if not api_key:
            raise ValueError("Groq API key nao configurada. Obtenha em: https://console.groq.com")

        from groq import Groq
        self.client = Groq(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.label = f"Groq ({model})"

    def generate(self, prompt: str) -> str:
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return completion.choices[0].message.content

    def generate_stream(self, prompt: str):
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            stream=True,
        )
        for chunk in completion:
            token = chunk.choices[0].delta.content
            if token:
                yield token
