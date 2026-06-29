from __future__ import annotations

from src.generation.base import BaseLLMProvider

# Modelos gratuitos disponíveis no Google AI Studio (15 RPM / 1M tokens/dia)
GEMINI_MODELS = [
    "gemini-2.0-flash",       # free tier — recomendado
    "gemini-2.0-flash-lite",  # free tier — mais rápido
    "gemini-2.5-flash",       # free tier — mais capaz
]


class GeminiProvider(BaseLLMProvider):
    """LLM via Google Gemini API. Gratuito com API key (15 req/min no free tier).
    Usa o novo SDK google-genai.
    Obtenha sua chave em: https://aistudio.google.com/app/apikey
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-1.5-flash",
        max_tokens: int = 1500,
        temperature: float = 0.1,
    ):
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            raise ImportError("Execute: pip install google-genai")

        if not api_key:
            raise ValueError(
                "Gemini API key nao configurada. Obtenha em: https://aistudio.google.com/app/apikey"
            )

        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._model = model
        self._config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        self.model_name = model
        self.label = f"Gemini ({model})"

    def generate(self, prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=self._config,
        )
        return response.text

    def generate_stream(self, prompt: str):
        for chunk in self._client.models.generate_content_stream(
            model=self._model,
            contents=prompt,
            config=self._config,
        ):
            if chunk.text:
                yield chunk.text
