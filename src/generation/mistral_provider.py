from __future__ import annotations

from src.generation.base import BaseLLMProvider

# Modelos disponíveis no free tier do Mistral (console.mistral.ai)
MISTRAL_MODELS = [
    "mistral-small-latest",   # recomendado — bom equilíbrio
    "open-mistral-nemo",      # open source, mais rápido
    "open-mistral-7b",        # open source, mais leve
]


class MistralProvider(BaseLLMProvider):
    """LLM via Mistral AI. Gratuito com API key (free tier).
    Obtenha sua chave em: https://console.mistral.ai/api-keys
    """

    def __init__(
        self,
        api_key: str,
        model: str = "mistral-small-latest",
        max_tokens: int = 1500,
        temperature: float = 0.1,
    ):
        try:
            from mistralai.client import Mistral
        except ImportError:
            raise ImportError("Execute: pip install mistralai")

        if not api_key:
            raise ValueError(
                "Mistral API key nao configurada. Obtenha em: https://console.mistral.ai/api-keys"
            )

        from mistralai.client import Mistral
        self._client = Mistral(api_key=api_key)
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature
        self.label = f"Mistral ({model})"

    def generate(self, prompt: str) -> str:
        response = self._client.chat.complete(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        return response.choices[0].message.content

    def generate_stream(self, prompt: str):
        with self._client.chat.stream(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        ) as stream:
            for chunk in stream:
                token = chunk.data.choices[0].delta.content
                if token:
                    yield token
