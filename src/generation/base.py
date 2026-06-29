from __future__ import annotations
from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):
    """Interface comum para todos os provedores LLM."""

    label: str  # Nome de exibição, ex: "Ollama (llama3.2)"

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Geração completa (bloqueante)."""
        ...

    @abstractmethod
    def generate_stream(self, prompt: str):
        """Geração com streaming. Yields tokens de texto."""
        ...
